"""训练原语：AdamW 优化器与余弦学习率调度。"""

from __future__ import annotations

import math

import torch


class AdamW(torch.optim.Optimizer):
    """AdamW：一阶动量 + 二阶动量 + 偏差修正 + 解耦权重衰减。

    Args:
        params:     参数（或参数组）；
        lr:         学习率 η；
        betas:      (β1, β2)，缺省 (0.9, 0.999)；
        eps:        分母的地板（放在根号外），缺省 1e-8；
        weight_decay: 解耦衰减系数 λ，缺省 0.01。
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if lr < 0:  # 基本合法性检查
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if eps < 0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)  # 默认超参，供参数组继承
        super().__init__(params, defaults)  # Optimizer 基类负责建 param_groups 与 state 字典

    @torch.no_grad()  # 更新是纯数值操作，不能进计算图（否则原地改叶子张量会报错）
    def step(self, closure=None):
        """执行一步更新：先解耦衰减，再沿信噪比方向走一步。"""
        loss = None
        if closure is not None:  # 兼容基类签名，本作业用不到
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:  # 可能有多组不同超参
            lr = group["lr"]  # 学习率
            beta1, beta2 = group["betas"]  # 两个动量系数
            eps = group["eps"]  # 分母地板
            weight_decay = group["weight_decay"]  # 解耦衰减系数 λ

            for p in group["params"]:  # 逐个参数更新
                if p.grad is None:  # 没有梯度的参数（冻结等）直接跳过
                    continue
                grad = p.grad  # 当前梯度，形状与 p 相同

                state = self.state[p]  # 每个参数一份独立状态（m、v、step 都按参数分开存）
                if len(state) == 0:  # 第一次见到这个参数：惰性初始化
                    state["step"] = 0  # 时间步，从 0 起，step 里先 +1 再用于修正
                    state["exp_avg"] = torch.zeros_like(p)  # 一阶动量 m：与参数同形的全 0
                    state["exp_avg_sq"] = torch.zeros_like(p)  # 二阶动量 v：同上

                state["step"] += 1  # t ← t + 1（保证 t ≥ 1，修正项分母不为 0）
                t = state["step"]  # 当前步数
                m = state["exp_avg"]  # 取出引用，原地更新即可写回 state
                v = state["exp_avg_sq"]

                m.mul_(beta1).add_(grad, alpha=1 - beta1)  # m ← β1 m + (1-β1) g
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)  # v ← β2 v + (1-β2) g²

                m_hat = m / (1 - beta1 ** t)  # 偏差修正：m̂ = m/(1-β1^t)，是临时量，不写回 state
                v_hat = v / (1 - beta2 ** t)  # v̂ = v/(1-β2^t)，同理

                p.mul_(1 - lr * weight_decay)  # 解耦衰减：p ← p - ηλp，单独一步，不经 m/v
                p.addcdiv_(m_hat, v_hat.sqrt().add(eps), value=-lr)  # p ← p - η m̂/(√v̂ + eps)

        return loss  # 没有 closure 时返回 None，符合 torch.optim 的习惯


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """线性 warmup + 余弦退火的学习率调度。

    Args:
        it:                当前迭代步（从 0 起）；
        max_learning_rate: 峰值学习率；
        min_learning_rate: 余弦结束后的地板；
        warmup_iters:      线性升温的步数（it == warmup_iters 时取到峰值）；
        cosine_cycle_iters: 余弦走到地板的总步数。
    Output: 该步应当使用的学习率（float）。
    """
    if it < warmup_iters:  # 阶段一：从 0 线性升到峰值
        return max_learning_rate * it / warmup_iters  # it=0 时为 0，it=warmup 时为峰值
    if it > cosine_cycle_iters:  # 阶段三：余弦结束后停在地板
        return min_learning_rate
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)  # 阶段二：0 → 1 的进度
    cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))  # 1 → 0 平滑下降（两端导数为 0）
    return min_learning_rate + cosine_factor * (max_learning_rate - min_learning_rate)  # 在 [min, max] 之间插值
