"""文本生成（decoding）：温度缩放 → top-p（nucleus）截断 → 自回归采样。

对应手稿 §6 "Generating text"（eq 21–24）与 Problem (decoding)/(generate)。
三个函数是同一套过程级概念的直接落地：

    softmax_with_temperature  → 把最后一个位置的 logits 变成温度缩放后的概率分布
    top_p_filter              → 在该分布上做核截断，并在保留集上重新归一
    decode                    → 反复"整段前向取最后位置 → 采样 → 接回序列"

顺序约定（Q76 的结论）：**先温度、后 top-p**。温度是 logits 的单调变换，排名不变
但累计概率会变，所以截断边界必须建立在温度缩放后的分布上；反过来做会选错保留集。
"""

from __future__ import annotations

import torch

from .model import softmax


def softmax_with_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """带温度的概率分布：p_i ∝ exp(v_i / τ)。

    与手稿 eq 23 一致：τ 在 **logits** 上缩放，而不是在概率上乘方。
    τ → 0 时退化为 one-hot（等价于贪心），这里单独走 argmax 分支，
    避免除以 0 得到 inf/nan。

    Args:
        logits:      (..., V) 未过 softmax 的打分，dtype 任意（内部升 fp32）；
        temperature: ≥ 0 的标量；0 表示贪心。
    Returns:
        (..., V) 的概率，沿最后一维和为 1，dtype 为 float32。
    """
    logits_fp32 = logits.float()  # 统一升到 fp32：bf16 下 exp 的舍入误差会污染采样
    if temperature == 0:  # 贪心分支：argmax → one-hot
        index = logits_fp32.argmax(dim=-1)  # (...,)，同值取第一个出现的位置
        one_hot = torch.zeros_like(logits_fp32)  # 同形状的全零
        one_hot.scatter_(-1, index.unsqueeze(-1), 1.0)  # 在 argmax 处置 1
        return one_hot  # 和为 1，可直接喂给采样
    shifted = logits_fp32 / temperature  # 温度缩放（τ 越小分布越尖）
    return softmax(shifted, dim=-1)  # 复用 model.py 里那份数值稳定的 softmax


def top_p_filter(probs: torch.Tensor, p: float) -> torch.Tensor:
    """核（nucleus）截断：只保留累计概率达到 p 的最小集合，其余置零并重新归一。

    与手稿 eq 24 一致，且分母是**保留集**上的和。实现上用排序 + 前缀和，
    而不是堆：V=10^4 时 log V ≈ 13，"堆 O(V + k log V)" 的理论优势被
    Python 逐次 pop 的常数项吃光，排序还能一次拿到前缀和（Q76 之后确认）。

    判定用"**不含自身的**前缀和 < p"：这样第一个元素（前缀和为 0）一定保留，
    天然满足"至少留一个"；且 p=1 时最后一个元素的前缀和 < 1，也会被保留。

    Args:
        probs: (..., V) 概率分布，沿最后一维和为 1；
        p:     (0, 1] 的浮点阈值（**不是**整数，别写成 int）。
    Returns:
        (..., V) 截断后重新归一化的分布，dtype 与输入一致。
    """
    if not 0.0 < p <= 1.0:  # 参数守卫：阈值必须在 (0, 1]
        raise ValueError(f"top_p 必须在 (0, 1] 区间内，收到 {p}")
    if p == 1.0:  # p=1 等价于不截断，省掉全部排序开销
        return probs

    sorted_probs, sorted_index = torch.sort(probs, dim=-1, descending=True)  # 按概率降序：(..., V)
    cumulative = torch.cumsum(sorted_probs, dim=-1)  # 前缀和，含自身
    keep_mask = (cumulative - sorted_probs) < p  # 不含自身的前缀和 < p → 该 token 保留格式
    kept = sorted_probs * keep_mask  # 排序空间里做掩零（bool 乘数值自动转 0/1）
    filtered = torch.zeros_like(probs).scatter(-1, sorted_index, kept)  # 按原下标散回去
    return filtered / filtered.sum(dim=-1, keepdim=True)  # 在保留集上重新归一（分母即 sum over V(p))


@torch.no_grad()  # 生成不需要梯度；否则每步都在建图，显存随生成长度线性涨
def decode(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    end_token_id: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """自回归生成：每步把整段序列重喂一次模型，取最后位置采样下一个 token。

    为什么整段重喂而不是只喂最后一个 token：本模型的 `forward` 内部用
    `arange(T)` 造位置，**只喂一个 token 会让它永远落在位置 0**，RoPE 全错。
    要"只喂一个"就必须同时缓存每层 K/V 并显式传 `token_positions`，
    那是另一个工程量；T ≤ 256 时无缓存的绝对开销只有几百次 batch1 前向，
    完全不值得（Q77 的结论）。

    RoPE 表按 `context_length` 预建，位置索引越界会直接报错，所以这里把
    "prompt + 生成"的总长硬性卡在 `model.context_length` 以内。

    Args:
        model:       已训练好的 TransformerLM（内部会 `.eval()`）；
        prompt_ids:  (T_prompt,) 或 (1, T_prompt) 的 int64 前缀 token；
        max_new_tokens: 最多新生成多少个 token（会被上下文窗口进一步截断）；
        temperature: 温度，0 表示贪心解码；
        top_p:       核采样阈值，(0, 1]，1 表示不截断；
        end_token_id: 遇到该 id 立即停止（TinyStories 里是 `<|endoftext|>` = 256）；
        generator:   torch.Generator，传入可复现采样。
    Returns:
        (T_prompt + 实际生成数,) 的 int64 序列，含原始 prompt。
    """
    model.eval()  # 本模型无 dropout，这里主要是语义正确
    device = next(model.parameters()).device  # 与权重同设备，避免 CPU/GPU 混算
    ids = prompt_ids.reshape(-1).to(device=device, dtype=torch.long)  # 压成一维 (T,)

    context_length = getattr(model, "context_length", None)  # 模型的 RoPE 表覆盖范围
    if context_length is not None:  # 有上限就把预算卡住
        budget = min(max_new_tokens, context_length - ids.numel())  # 总长不能超过 ctx
        if budget <= 0:  # prompt 已经占满窗口
            raise ValueError(
                f"prompt 长度 {ids.numel()} 已占满上下文 {context_length}，无法再生成；请缩短 prompt"
            )
    else:
        budget = max_new_tokens  # 没有窗口信息时不做软限制

    autocast_dtype = torch.bfloat16 if device.type == "cuda" else None  # GPU 上用 bf16 提速，CPU 保持 fp32

    for _ in range(budget):  # 逐步生成
        window = ids[-context_length:] if context_length is not None else ids  # 只喂最近的一段（防越界）
        if autocast_dtype is not None:  # GPU 路径
            with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                logits = model(window.unsqueeze(0))  # (1, T, V)
        else:  # CPU/mps 路径
            logits = model(window.unsqueeze(0))  # (1, T, V)
        next_logits = logits[0, -1].float()  # 只取最后一个位置 → (V,)；形状对齐是上一版伪代码的硬伤

        probs = softmax_with_temperature(next_logits, temperature)  # 温度缩放（先）
        probs = top_p_filter(probs, top_p)  # 核截断（后）

        next_id = torch.multinomial(probs, num_samples=1, generator=generator)  # 按权重抽一个
        if end_token_id is not None and int(next_id.item()) == end_token_id:  # 命中终止符
            ids = torch.cat([ids, next_id])  # 也把它接回序列（dump 时能看到明确结尾）
            break
        ids = torch.cat([ids, next_id])  # 接回序列，下一步重新整段前向

    return ids


def _self_check() -> None:
    """最小自检：不依赖训练好的模型，验证三个函数的形状与语义。"""
    torch.manual_seed(0)

    # 1) 温度：τ=0 应等于 one-hot(argmax)，τ=1 应与普通 softmax 一致
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    greedy = softmax_with_temperature(logits, 0.0)
    assert greedy.tolist() == [1.0, 0.0, 0.0, 0.0], greedy
    base = softmax_with_temperature(logits, 1.0)
    assert torch.allclose(base, torch.softmax(logits, dim=-1), atol=1e-6)
    hot = softmax_with_temperature(logits, 0.5)  # 温度降低应更尖
    assert hot.max() > base.max()

    # 2) top-p：p=1 不截断；p=0.9 在 τ=1 下保留 3 个（Q76 手算的例子）
    assert torch.equal(top_p_filter(base, 1.0), base)
    kept = top_p_filter(base, 0.9)
    assert int((kept > 0).sum()) == 3, kept
    assert abs(float(kept.sum()) - 1.0) < 1e-6  # 保留集上重新归一
    tiny_p = top_p_filter(base, 0.1)  # p 很小时只留最大那个
    assert int((tiny_p > 0).sum()) == 1, tiny_p

    # 3) decode：用一个只会输出固定分布的假模型，验证长度、终止符与可复现
    class _FakeModel(torch.nn.Module):
        context_length = 8  # 窗口很小，便于测上限

        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))  # 只为提供 parameters()

        def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
            vocab = 4  # 词表 4
            logits = torch.zeros(*token_ids.shape, vocab, device=token_ids.device)
            logits[..., 2] = 1.0  # 位置 2 的分数最高
            return logits

    fake = _FakeModel()
    prompt = torch.tensor([1, 2])  # 2 个 prompt token
    out = decode(fake, prompt, max_new_tokens=10, temperature=0.0)  # 贪心应全是 2
    assert out.shape == (fake.context_length,), out  # 被窗口截断到 8
    assert out[2:].tolist() == [2] * (fake.context_length - 2), out

    gen = torch.Generator().manual_seed(123)
    out_a = decode(fake, prompt, max_new_tokens=4, temperature=1.0, top_p=1.0, generator=gen)
    gen = torch.Generator().manual_seed(123)
    out_b = decode(fake, prompt, max_new_tokens=4, temperature=1.0, top_p=1.0, generator=gen)
    assert torch.equal(out_a, out_b), (out_a, out_b)  # 同种子必须复现

    out_eot = decode(fake, prompt, max_new_tokens=5, temperature=0.0, end_token_id=2)
    assert out_eot.shape == (3,), out_eot  # 第 1 个生成就是 2 → 立即停

    print("decoder self-check passed")


if __name__ == "__main__":  # `python -m cs336_basics.decoder` 即跑自检
    _self_check()
