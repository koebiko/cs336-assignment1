"""数据加载：从一维 token 流里随机切出训练 batch。"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从一维 token 数组里采样 batch_size 段长度为 context_length 的序列，并给出错一位的标签。

    Args:
        dataset:        1D 的 token id 数组（可以是 memmap，读它只会触发局部页加载）；
        batch_size:     batch 大小 B；
        context_length: 每段的上下文长度 T；
        device:         目标设备字符串，如 "cpu" / "cuda:0"。
    Output: (x, y)，形状都是 (B, T)，dtype 为 int64，且 y = x 右移一位。
    """
    n = len(dataset)  # 总 token 数
    # 起点上限：要同时容纳 x 的 T 个和 y 的 T 个（y 多右移一位），所以起点最远是 n - T - 1
    starts = np.random.randint(0, n - context_length, size=(batch_size,))  # [0, n-T) 的左闭右开，正好覆盖合法起点

    # 用高级索引一次性取出所有窗口，避免 Python 逐个循环
    offsets = starts[:, None] + np.arange(context_length)[None, :]  # (B, T) 每个位置在 dataset 里的下标
    x_np = np.asarray(dataset[offsets])  # (B, T)：输入序列
    y_np = np.asarray(dataset[offsets + 1])  # (B, T)：每个输入的下一个 token

    x = torch.from_numpy(x_np).to(torch.long).to(device)  # embedding 的索引必须是 int64；搬到目标设备
    y = torch.from_numpy(y_np).to(torch.long).to(device)
    return x, y
