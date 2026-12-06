"""用训练好的 checkpoint 生成文本（手稿 Problem (generate) 的交付脚本）。

用法（在仓库根目录）：
    python -m scripts.generate                                    # 默认：full-327m + "Once upon a time"
    python -m scripts.generate --temperature 0.7 --top-p 0.95     # 换采样参数
    python -m scripts.generate --prompt-from-valid 20             # prompt 取自验证集真实故事开头

约定：prompt + 生成的总长被卡在模型的 context_length（256）以内，
因为 RoPE 表按这个长度预建，位置索引越界会直接报错。
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from cs336_basics.bpe import ReferenceTokenizer
from cs336_basics.decoder import decode
from cs336_basics.model import TransformerLM


@dataclass
class Config:
    """生成所需的全部参数；模型结构必须与 ckpt 一致。"""

    # ---- 模型（与 full-327m 的正式跑一致）----
    ckpt: str = "outputs/runs/full-327m/ckpt.pt"
    vocab_size: int = 10000
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    context_length: int = 256
    rope_theta: float = 10000.0

    # ---- 分词器（与 tokenized 数据同源，见 outputs/tokenized/manifest.json）----
    vocab_path: str = "outputs/tokenizer/tinystories-10k-indexed-str-parallel4-sweep-vocab.json"
    merges_path: str = "outputs/tokenizer/tinystories-10k-indexed-str-parallel4-sweep-merges.json"

    # ---- 采样 ----
    prompt: str = "Once upon a time"  # 默认前缀：TinyStories 最典型的开头
    prompt_from_valid: int = 0  # >0 时改为从验证集真实故事里取这么多 token 当前缀
    valid_bin: str = "outputs/tokenized/tinystories-valid.bin"
    max_new_tokens: int = 256  # 上限（实际会被 context_length - prompt 长度截断）
    temperature: float = 0.8  # 小模型常用 0.7–0.9
    top_p: float = 0.9
    seed: int = 1234

    # ---- 输出 ----
    out: str = "outputs/samples/generate-full-327m.txt"
    device: str = "cuda"


def parse_args() -> Config:
    """解析命令行，只开放最常调的几项。"""
    cfg = Config()
    parser = argparse.ArgumentParser(description="Generate text from a trained TransformerLM")
    for name in ("ckpt", "vocab-path", "merges-path", "prompt", "valid-bin", "out", "device"):
        parser.add_argument(f"--{name}", default=getattr(cfg, name.replace("-", "_")))
    parser.add_argument("--prompt-from-valid", type=int, default=cfg.prompt_from_valid)
    parser.add_argument("--max-new-tokens", type=int, default=cfg.max_new_tokens)
    parser.add_argument("--temperature", type=float, default=cfg.temperature)
    parser.add_argument("--top-p", type=float, default=cfg.top_p)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--vocab-size", type=int, default=cfg.vocab_size)
    parser.add_argument("--d-model", type=int, default=cfg.d_model)
    parser.add_argument("--num-layers", type=int, default=cfg.num_layers)
    parser.add_argument("--num-heads", type=int, default=cfg.num_heads)
    parser.add_argument("--d-ff", type=int, default=cfg.d_ff)
    parser.add_argument("--context-length", type=int, default=cfg.context_length)
    args = parser.parse_args()

    for name in ("ckpt", "vocab_path", "merges_path", "prompt", "valid_bin", "out", "device"):
        setattr(cfg, name, getattr(args, name))
    cfg.prompt_from_valid = args.prompt_from_valid
    cfg.max_new_tokens = args.max_new_tokens
    cfg.temperature = args.temperature
    cfg.top_p = args.top_p
    cfg.seed = args.seed
    cfg.vocab_size = args.vocab_size
    cfg.d_model = args.d_model
    cfg.num_layers = args.num_layers
    cfg.num_heads = args.num_heads
    cfg.d_ff = args.d_ff
    cfg.context_length = args.context_length
    return cfg


def load_prompt_from_valid(path: str, n_tokens: int, eot_id: int) -> list[int]:
    """从验证集取一段"干净开头"：跳过文件首部的零碎片段，从第一个文档边界之后开始。"""
    ids = np.memmap(path, dtype="<u2", mode="r")  # 只读 memmap，不整读进内存
    head = np.asarray(ids[:4096], dtype=np.int64)  # 前 4096 个 token 足够找到第一个边界
    boundaries = np.flatnonzero(head == eot_id)  # `<|endoftext|>` 的位置即文档边界
    start = int(boundaries[0]) + 1 if boundaries.size else 0  # 从边界后一个 token 开始
    window = np.asarray(ids[start:start + n_tokens], dtype=np.int64)  # 取 n_tokens 个
    return [int(token) for token in window]


def main() -> None:
    cfg = parse_args()  # 读配置
    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"  # 没卡退回 cpu
    torch.manual_seed(cfg.seed)  # 权重初始化无关紧要（随后被 ckpt 覆盖），但保持可复现

    tokenizer = ReferenceTokenizer.from_files(  # 与 tokenized 数据同一个分词器
        cfg.vocab_path, cfg.merges_path, special_tokens=["<|endoftext|>"]
    )
    eot_id = tokenizer.encode("<|endoftext|>")[0]  # 特殊 token 的 id（TinyStories 里是 256）

    model = TransformerLM(  # 结构与训练时完全一致，否则 state_dict 键对不上
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
        rope_theta=cfg.rope_theta,
        device=device,
    ).to(device)
    payload = torch.load(cfg.ckpt, weights_only=False, map_location=device)  # 只取权重，不需要优化器
    model.load_state_dict(payload["model"])  # 逐键覆盖
    model.eval()  # 推理模式
    print(json.dumps({  # 启动信息，和训练脚本的日志风格保持一致
        "event": "startup", "ckpt": cfg.ckpt, "iteration": payload.get("iteration"),
        "config": asdict(cfg),
    }))

    if cfg.prompt_from_valid > 0:  # 用真实故事开头做前缀
        prompt_ids = load_prompt_from_valid(cfg.valid_bin, cfg.prompt_from_valid, eot_id)
    else:  # 用字面前缀
        prompt_ids = tokenizer.encode(cfg.prompt)
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)  # (T_prompt,)

    generator = torch.Generator(device=device).manual_seed(cfg.seed)  # 采样用独立 RNG，可复现
    start = time.perf_counter()  # 计时
    out_ids = decode(  # 生成循环
        model,
        prompt_tensor,
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        end_token_id=eot_id,
        generator=generator,
    )
    if device == "cuda":
        torch.cuda.synchronize()  # 等 kernel 真正跑完再停表
    elapsed = time.perf_counter() - start  # 总耗时

    n_prompt = len(prompt_ids)  # 前缀长度
    n_total = int(out_ids.numel())  # prompt + 生成
    n_new = n_total - n_prompt  # 实际新生成
    hit_eot = int(out_ids[-1]) == eot_id  # 是否自然收尾
    text = tokenizer.decode([int(t) for t in out_ids])  # bytes 拼完再整体 utf-8 解码（BPE 的关键）

    print(json.dumps({  # 指标行
        "event": "generate", "n_prompt": n_prompt, "n_new": n_new, "n_total": n_total,
        "hit_eot": hit_eot, "seconds": round(elapsed, 3),
        "tokens_per_s": round(n_new / elapsed, 1) if elapsed > 0 else None,
        "temperature": cfg.temperature, "top_p": cfg.top_p,
    }))
    print("\n--- prompt ---\n" + tokenizer.decode(prompt_ids))  # 便于人工对照
    print("\n--- full text (prompt + completion) ---\n" + text)  # 交付文本

    out_path = Path(cfg.out)  # 交付文件路径
    out_path.parent.mkdir(parents=True, exist_ok=True)  # 建目录
    header = {  # 文本上方留一段元信息，方便以后回看这份样本是哪次跑的
        "ckpt": cfg.ckpt,
        "iteration": payload.get("iteration"),
        "n_prompt": n_prompt, "n_new": n_new, "n_total": n_total,
        "temperature": cfg.temperature, "top_p": cfg.top_p,
        "prompt_from_valid": cfg.prompt_from_valid,
        "seed": cfg.seed, "hit_eot": hit_eot,
    }
    out_path.write_text(
        "".join([
            "# generation sample\n\n",
            "```json\n" + json.dumps(header, ensure_ascii=False, indent=2) + "\n```\n\n",
            "```text\n" + text + "\n```\n",
        ]),
        encoding="utf-8",
    )
    print(json.dumps({"event": "written", "path": str(out_path)}))


if __name__ == "__main__":
    main()
