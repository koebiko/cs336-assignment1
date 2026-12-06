"""训练原语：交叉熵损失、梯度裁剪。"""

from __future__ import annotations

import torch
from torch import Tensor


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """交叉熵损失（log-sum-exp 稳定写法），对除最后一维以外的所有位置取平均。

    Args:
        logits:  (..., vocab_size) 的未归一化分数；
        targets: (...) 的整数类别下标，dtype 为 int64。
    Output: 标量张量（batch 内所有位置的损失均值）。
    """
    logits_fp32 = logits.to(torch.float32)  # 升 fp32：bf16 下求和与对数都丢精度
    max_logits = logits_fp32.max(dim=-1, keepdim=True).values  # (..., 1) 每行最大值，用来平移防溢出
    shifted = logits_fp32 - max_logits  # 最大项变 0，其余为负
    lse_shifted = shifted.exp().sum(dim=-1, keepdim=True).log()  # log Σ exp(z_j - max)，形状 (..., 1)
    lse = lse_shifted + max_logits  # 加回平移量 → 真正的 log Σ exp(z_j)

    target_logits = logits_fp32.gather(-1, targets.unsqueeze(-1))  # 按 id 取出正确类别的分数，形状 (..., 1)
    losses = (lse - target_logits).squeeze(-1)  # -log p_y，形状 (...)，逐位置损失

    return losses.mean()  # 标量：对所有位置取平均（等价于"平均每 token 的负对数似然"）


def gradient_clipping(parameters, max_l2_norm: float) -> None:
    """把一组参数的梯度按"全局 L2 范数"裁剪，原地修改 p.grad。

    Args:
        parameters: 可迭代的 nn.Parameter（通常传 model.parameters()）；
        max_l2_norm: 允许的最大全局范数，超过则整体等比缩小。
    Output: None（原地改梯度；参数本身的值不动）。
    """
    grads = [p.grad for p in parameters if p.grad is not None]  # 只保留真有梯度的：冻结层/未参与的模块是 None
    if not grads:  # 一个都没有就直接返回，避免下面 sum 出 0 再除
        return

    total_norm = torch.sqrt(
        sum(g.detach().float().pow(2).sum() for g in grads)  # 升 fp32 再平方求和：bf16 下平方和会失真
    )  # 标量：所有参数梯度拼成一个总向量的 L2 范数

    if total_norm > max_l2_norm:  # 只有超标才缩放；没超标保持原样
        coef = max_l2_norm / total_norm  # 统一系数：所有梯度乘同一个数，方向不变、只缩短步长
        for g in grads:  # 逐个原地缩放
            g.mul_(coef.item())  # 用 Python 标量相乘，避免 fp32 张量 × bf16 张量的原地类型冲突
