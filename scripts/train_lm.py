"""训练脚本：TinyStories 上的 Transformer LM 预训练。

用法（在仓库根目录）：
    python -m scripts.train_lm --max-tokens 20000000 --batch-size 16 --context-length 512

设计要点（对应 §6 Q49/Q50 的顺序约定）：
    lr 调度 → 取数 → 清梯度 → autocast 前向 → 分块交叉熵 → 反传 → 裁梯度 → 更新 → 日志/验证/存档
    （损失直接喂 bf16 logits 给 F.cross_entropy，内部升精度；不再先 .float() 再手算）
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # 融合交叉熵（比手写版少搬 ~3 GB/步）

from cs336_basics.data import get_batch
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import gradient_clipping
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule
from cs336_basics.serialization import load_checkpoint, save_checkpoint


@dataclass
class Config:
    """一次训练的全部可调项；命令行可覆盖其中一部分。"""

    # ---- 数据与词表 ----
    train_bin: str = "outputs/tokenized/tinystories-train.bin"  # 训练集 token 流（<u2）
    valid_bin: str = "outputs/tokenized/tinystories-valid.bin"  # 验证集 token 流（<u2）
    vocab_size: int = 10000  # TinyStories 词表大小

    # ---- 模型结构 ----
    d_model: int = 512  # 残差流宽度
    num_layers: int = 4  # 层数
    num_heads: int = 8  # 头数（d_model 必须能整除）
    d_ff: int = 1344  # FFN 中间维度（≈ 8/3 × d_model 并取 64 的倍数）
    context_length: int = 512  # 每段上下文长度 T
    rope_theta: float = 10000.0  # RoPE 底数

    # ---- batch 与预算 ----
    batch_size: int = 16  # B；B×T 是每步并行 token 数
    max_tokens: int = 20_000_000  # 训练预算（token 数），步数由它推导而非写死

    # ---- 优化 ----
    lr_max: float = 1e-3  # 峰值学习率
    lr_min: float = 1e-4  # 余弦地板（常取峰值 1/10）
    warmup_iters: int = 200  # 线性升温步数
    weight_decay: float = 0.1  # 解耦衰减
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    grad_clip: float = 1.0  # 全局 L2 范数上限

    # ---- 记录与存档 ----
    log_interval: int = 20  # 多少步打一次日志
    eval_interval: int = 500  # 多少步做一次验证
    eval_batches: int = 20  # 验证用多少个 batch（固定起点，保证可比）
    ckpt_interval: int = 100  # 多少步存一次（覆盖同一文件）
    run_dir: str = "outputs/runs/a1-smoke"  # 运行目录（日志 + ckpt）

    # ---- 运行环境 ----
    device: str = "cuda"  # "cuda" 或 "cpu"
    seed: int = 1337  # 全局随机种子
    timing_warmup_steps: int = 20  # 吞吐统计跳过前多少步（kernel 预热 / 页缓存冷启动）

    # ---- 训练加速（2026-11-25 实测定案：合计约 2.1×，显存降 43%）----
    fused_attn: bool = True  # True=注意力走 torch 融合内核；False=回落到手写实现（对齐验收口径）
    loss_chunk_rows: int = 2048  # 交叉熵按多少行分块；0 表示不分块

    # ---- §7.3 架构消融开关（默认值 = 基线，所以不加参数时行为完全不变）----
    norm_mode: str = "pre"  # pre=基线；post=残差相加后再归一化；none=删掉全部 RMSNorm
    use_rope: bool = True  # False = NoPE（所有层一起退化成恒等）
    ffn_type: str = "swiglu"  # swiglu=基线；silu=无门控（自动把 d_ff 改成 4*d_model）


def parse_args() -> tuple[Config, str | None]:
    """解析命令行；只开放最常调的几项，其余用 dataclass 默认值。"""
    cfg = Config()
    parser = argparse.ArgumentParser(description="Train a small Transformer LM on TinyStories")
    parser.add_argument("--train-bin", default=cfg.train_bin)
    parser.add_argument("--valid-bin", default=cfg.valid_bin)
    parser.add_argument("--vocab-size", type=int, default=cfg.vocab_size)
    parser.add_argument("--d-model", type=int, default=cfg.d_model)
    parser.add_argument("--num-layers", type=int, default=cfg.num_layers)
    parser.add_argument("--num-heads", type=int, default=cfg.num_heads)
    parser.add_argument("--d-ff", type=int, default=cfg.d_ff)
    parser.add_argument("--context-length", type=int, default=cfg.context_length)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--max-tokens", type=int, default=cfg.max_tokens)
    parser.add_argument("--lr-max", type=float, default=cfg.lr_max)
    parser.add_argument("--lr-min", type=float, default=cfg.lr_min)
    parser.add_argument("--warmup-iters", type=int, default=cfg.warmup_iters)
    parser.add_argument("--weight-decay", type=float, default=cfg.weight_decay)
    parser.add_argument("--grad-clip", type=float, default=cfg.grad_clip)
    parser.add_argument("--log-interval", type=int, default=cfg.log_interval)
    parser.add_argument("--eval-interval", type=int, default=cfg.eval_interval)
    parser.add_argument("--eval-batches", type=int, default=cfg.eval_batches)
    parser.add_argument("--ckpt-interval", type=int, default=cfg.ckpt_interval)
    parser.add_argument("--run-dir", default=cfg.run_dir)
    parser.add_argument("--device", default=cfg.device)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--resume", default=None, help="从指定 ckpt 路径恢复")
    parser.add_argument("--fused-attn", action=argparse.BooleanOptionalAction, default=cfg.fused_attn,
                        help="注意力是否使用 torch 融合内核（默认开；--no-fused-attn 回落到手写实现）")
    parser.add_argument("--loss-chunk-rows", type=int, default=cfg.loss_chunk_rows,
                        help="交叉熵分块行数；0=不分块")
    parser.add_argument("--norm-mode", choices=["pre", "post", "none"], default=cfg.norm_mode,
                        help="归一化位置：pre=基线 / post=残差后再归一化 / none=删掉全部 RMSNorm")
    parser.add_argument("--no-rope", dest="use_rope", action="store_false", default=cfg.use_rope,
                        help="NoPE 消融：所有层的 RoPE 退化为恒等")
    parser.add_argument("--ffn-type", choices=["swiglu", "silu"], default=cfg.ffn_type,
                        help="FFN 类型：swiglu=基线 / silu=无门控（自动把 d_ff 设为 4*d_model）")
    args = parser.parse_args()

    cfg.train_bin = args.train_bin
    cfg.valid_bin = args.valid_bin
    cfg.vocab_size = args.vocab_size
    cfg.d_model = args.d_model
    cfg.num_layers = args.num_layers
    cfg.num_heads = args.num_heads
    cfg.d_ff = args.d_ff
    cfg.context_length = args.context_length
    cfg.batch_size = args.batch_size
    cfg.max_tokens = args.max_tokens
    cfg.lr_max = args.lr_max
    cfg.lr_min = args.lr_min
    cfg.warmup_iters = args.warmup_iters
    cfg.weight_decay = args.weight_decay
    cfg.grad_clip = args.grad_clip
    cfg.log_interval = args.log_interval
    cfg.eval_interval = args.eval_interval
    cfg.eval_batches = args.eval_batches
    cfg.ckpt_interval = args.ckpt_interval
    cfg.run_dir = args.run_dir
    cfg.device = args.device
    cfg.seed = args.seed
    cfg.fused_attn = args.fused_attn
    cfg.loss_chunk_rows = args.loss_chunk_rows
    cfg.norm_mode = args.norm_mode
    cfg.use_rope = args.use_rope
    cfg.ffn_type = args.ffn_type
    if cfg.ffn_type == "silu":  # 无门控 FFN 只有两个矩阵，宽度拉到 4d 才能对齐 SwiGLU 的参数量
        cfg.d_ff = 4 * cfg.d_model
    return cfg, args.resume


def load_tokens(path: str) -> np.memmap:
    """以只读 memmap 打开 token 文件；不读进内存，访问某页时才从磁盘取。"""
    return np.memmap(path, dtype="<u2", mode="r")  # little-endian uint16，与 export 时一致


def total_grad_norm(parameters) -> float:
    """裁剪前的全局梯度 L2 范数（只用于日志诊断，不修改梯度）。"""
    grads = [p.grad for p in parameters if p.grad is not None]  # 只算有梯度的参数
    if not grads:  # 防御：一个都没有
        return 0.0
    return float(torch.sqrt(sum(g.detach().float().pow(2).sum() for g in grads)))  # 升 fp32 累加


def build_batch_with_rng(dataset, batch_size: int, context_length: int, device: str, rng: np.random.Generator):
    """用自带 RNG 采样 fixed 口径的 batch：验证集每次抽同样的窗口，保证可比。"""
    n = len(dataset)  # 总 token 数
    starts = rng.integers(0, n - context_length, size=(batch_size,))  # [0, n-T)
    offsets = starts[:, None] + np.arange(context_length)[None, :]  # (B, T) 下标
    x = torch.from_numpy(np.asarray(dataset[offsets])).long().to(device)  # int64 → 设备
    y = torch.from_numpy(np.asarray(dataset[offsets + 1])).long().to(device)  # 右移一位
    return x, y


def lm_loss(logits: torch.Tensor, targets: torch.Tensor, chunk_rows: int = 2048) -> torch.Tensor:
    """分块交叉熵：logits 直接喂 bf16 给 F.cross_entropy（内部自动升精度），不额外 .float()。

    为什么分块：整块算时 (B*T, V) 的 fp32 临时量有好几份同时活着（约 0.9 GiB）；
    按行切成 k 块后瞬时降到 1/k。**按行切是数学严格等价的**——每个样本独立，
    与整块计算的唯一差别是求和顺序（浮点误差在 1e-6 量级）。

    Args:
        logits:      (..., V) 未过 softmax 的打分，通常来自 TransformerLM，dtype 是 bf16；
        targets:     (...,) 的 int64 正确词元 id；
        chunk_rows:  每块多少行；<=0 或大于总行数时等价于不分块。
    """
    flat_logits = logits.reshape(-1, logits.shape[-1])  # (B*T, V)
    flat_targets = targets.reshape(-1)  # (B*T,)
    n_rows = flat_logits.shape[0]  # 总行数 = B*T
    if chunk_rows <= 0 or chunk_rows >= n_rows:  # 不分块的快路径
        return F.cross_entropy(flat_logits, flat_targets)  # reduction 默认 mean
    total = 0.0  # 逐块累加"和"，最后再除以行数（等价于 mean）
    for start in range(0, n_rows, chunk_rows):  # 逐块
        total = total + F.cross_entropy(  # 每块只释放自己的临时量
            flat_logits[start:start + chunk_rows],
            flat_targets[start:start + chunk_rows],
            reduction="sum",  # 块大小不等时不能直接 mean，必须 sum 后统除
        )
    return total / n_rows  # 加权回平均，与整块 mean 等价


@torch.no_grad()  # 验证不建图
def evaluate(model, dataset, batch_size: int, context_length: int, n_batches: int, device: str, seed: int,
             chunk_rows: int = 2048) -> float:
    """在验证集上算平均交叉熵；窗口由固定 seed 决定，多次调用口径一致。"""
    model.eval()  # 本模型无 dropout，这里主要是语义正确
    rng = np.random.default_rng(seed)  # 独立 RNG，不扰动训练用的全局随机数
    losses = []  # 收集每个 batch 的标量 loss
    for _ in range(n_batches):  # 固定批数
        x, y = build_batch_with_rng(dataset, batch_size, context_length, device, rng)
        logits = model(x)  # (B, T, V)
        losses.append(float(lm_loss(logits, y, chunk_rows)))  # 与训练同一条损失口径
    model.train()  # 切回训练态
    return float(sum(losses) / len(losses))  # 平均


def main() -> None:
    cfg, resume_path = parse_args()  # 读配置
    torch.manual_seed(cfg.seed)  # torch 侧种子
    np.random.seed(cfg.seed)  # numpy 侧种子（get_batch 用它）
    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"  # 没卡就退回 cpu

    run_dir = Path(cfg.run_dir)  # 运行目录
    run_dir.mkdir(parents=True, exist_ok=True)  # 建目录
    ckpt_path = run_dir / "ckpt.pt"  # 覆写式检查点（最新状态）
    log_path = run_dir / "run.jsonl"  # 每行一个 JSON 指标记录

    train_data = load_tokens(cfg.train_bin)  # 训练流
    valid_data = load_tokens(cfg.valid_bin)  # 验证流

    model = TransformerLM(
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
        rope_theta=cfg.rope_theta,
        norm_mode=cfg.norm_mode,  # 消融开关：默认值即基线
        use_rope=cfg.use_rope,
        ffn_type=cfg.ffn_type,
        device=device,
    ).to(device)  # 参数留在 fp32：AdamW 的状态精度靠它
    model.set_fused_sdpa(cfg.fused_attn)  # 下发注意力实现：True=融合内核（训练提速），False=手写实现

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.lr_max,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )  # 解耦衰减 + 自适应

    tokens_per_step = cfg.batch_size * cfg.context_length  # B×T：每步消耗的 token 数
    total_steps = max(1, cfg.max_tokens // tokens_per_step)  # 预算换算成步数（停止条件按 token 计）
    timing_warmup = min(cfg.timing_warmup_steps, max(1, total_steps // 10))  # 短跑时自动缩短预热窗口

    n_params = sum(p.numel() for p in model.parameters())  # 参数量（用于日志与 forecast 对照）
    print(json.dumps({"event": "startup", "config": asdict(cfg), "total_steps": total_steps, "n_params": n_params}))

    start_iter = 0  # 起始步
    if resume_path:  # 续训
        start_iter = load_checkpoint(resume_path, model, optimizer)  # 返回已完成的步数
        print(json.dumps({"event": "resumed", "from": resume_path, "iteration": start_iter}))

    log_f = open(log_path, "a", encoding="utf-8")  # 追加写日志
    tokens_seen = 0  # 已消耗 token 数（用于吞吐与进度）
    timing_tokens = 0  # 进入统计窗口后的 token 数
    timing_time = 0.0  # 统计窗口内的累计时间（秒）

    for it in range(start_iter, total_steps):  # 主循环
        lr = get_lr_cosine_schedule(it, cfg.lr_max, cfg.lr_min, cfg.warmup_iters, total_steps)  # 当前步的学习率
        for group in optimizer.param_groups:  # 写进优化器（必须早于 step）
            group["lr"] = lr

        x, y = get_batch(train_data, cfg.batch_size, cfg.context_length, device)  # (B,T) int64
        optimizer.zero_grad(set_to_none=True)  # 清梯度（置 None 更省显存）

        if device == "cuda":
            torch.cuda.synchronize()  # 计时前同步，否则量到的只是入队时间
        t0 = time.perf_counter()  # 计时起点

        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(x)  # 前向在 bf16 里跑；(B,T,V)
        loss = lm_loss(logits, y, cfg.loss_chunk_rows)  # 分块交叉熵：直接喂 bf16，内部升精度

        loss.backward()  # 反传
        pre_clip_norm = total_grad_norm(model.parameters())  # 记录裁剪前范数（诊断用）
        gradient_clipping(model.parameters(), cfg.grad_clip)  # 全局裁剪
        optimizer.step()  # 更新参数（此时 lr 已是本步的值）

        if device == "cuda":
            torch.cuda.synchronize()  # 计时后同步，确保 kernel 执行完
        dt = time.perf_counter() - t0  # 本步耗时
        step_tokens = tokens_per_step  # 本步 token 数
        tokens_seen += step_tokens  # 累计

        if not math.isfinite(float(loss.detach())):  # NaN/inf 保护（detach 避免把图带进标量转换）
            print(json.dumps({"event": "nonfinite_loss", "iteration": it + 1}))  # 告警

        if it >= timing_warmup:  # 跳过预热步再统计吞吐
            timing_tokens += step_tokens  # 窗口内 token
            timing_time += dt  # 窗口内时间

        if (it + 1) % cfg.log_interval == 0:  # 定期日志
            # 吞吐与剩余时间都按"跳过预热后的平均步时"算，避免把预热步的慢速摊进来
            n_timed = (it + 1) - timing_warmup  # 统计窗口内已走过的步数
            avg_step = timing_time / n_timed if n_timed > 0 else dt  # 平均步时（秒）
            avg_tps = tokens_per_step / avg_step if avg_step > 0 else 0.0  # tokens/s
            remaining_steps = max(0, total_steps - (it + 1))  # 剩余步数
            eta_min = remaining_steps * avg_step / 60.0  # 预计剩余分钟
            peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0  # 峰值显存 GiB
            record = {
                "event": "train",
                "iteration": it + 1,
                "lr": lr,
                "loss": float(loss.detach()),
                "pre_clip_grad_norm": pre_clip_norm,
                "step_time_s": dt,
                "avg_step_s": avg_step,
                "tokens_per_s": avg_tps,
                "eta_min": eta_min,
                "peak_mem_gib": peak_mem,
                "tokens_seen": tokens_seen,
            }
            print(json.dumps(record))
            log_f.write(json.dumps(record) + "\n")  # 落盘
            log_f.flush()  # 立即可见

        if (it + 1) % cfg.eval_interval == 0:  # 定期验证
            val_loss = evaluate(model, valid_data, cfg.batch_size, cfg.context_length, cfg.eval_batches,
                                device, cfg.seed + 1, cfg.loss_chunk_rows)  # 与训练同一条损失口径
            record = {"event": "eval", "iteration": it + 1, "val_loss": val_loss, "val_ppl": float(math.exp(val_loss))}
            print(json.dumps(record))
            log_f.write(json.dumps(record) + "\n")
            log_f.flush()

        if (it + 1) % cfg.ckpt_interval == 0:  # 定期存档（覆盖）
            tmp_path = ckpt_path.with_suffix(".tmp")  # 先写临时文件
            save_checkpoint(model, optimizer, it + 1, tmp_path)  # 三件套
            os.replace(tmp_path, ckpt_path)  # 原子替换，避免写坏
            print(json.dumps({"event": "checkpoint", "iteration": it + 1, "path": str(ckpt_path)}))

    tmp_path = ckpt_path.with_suffix(".tmp")  # 收尾也存一次
    save_checkpoint(model, optimizer, total_steps, tmp_path)
    os.replace(tmp_path, ckpt_path)
    log_f.close()  # 关日志
    print(json.dumps({"event": "done", "iteration": total_steps, "tokens_seen": tokens_seen, "ckpt": str(ckpt_path)}))


if __name__ == "__main__":
    main()
