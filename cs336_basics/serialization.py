"""序列化：保存与恢复训练 checkpoint。"""

from __future__ import annotations

import os
from typing import IO, BinaryIO

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    """把模型参数、优化器状态、当前迭代步写进一个文件。

    Args:
        model:     被训练的网络；
        optimizer: 优化器（含 m/v/step，恢复后不该重置）；
        iteration: 已完成的步数，恢复时用来继续调度；
        out:       输出路径或可写的二进制流。
    Output: None（写文件）。
    """
    payload = {
        "model": model.state_dict(),  # 全部参数张量（含 buffer）
        "optimizer": optimizer.state_dict(),  # param_groups + 每个参数的 m/v/step
        "iteration": iteration,  # 训练进度
    }
    torch.save(payload, out)  # torch.save 支持路径或文件对象


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """从文件恢复模型与优化器状态，返回当初保存的迭代步。

    Args:
        src:       源文件路径或可读的二进制流；
        model:     形状匹配、等待被灌参数的模型；
        optimizer: 已经用参数建好的优化器（load_state_dict 需要它）。
    Output: 该 checkpoint 对应的 iteration（int）。
    """
    payload = torch.load(src, weights_only=False)  # weights_only=False：允许读入非张量（iteration 是 int）
    model.load_state_dict(payload["model"])  # 逐键覆盖参数
    optimizer.load_state_dict(payload["optimizer"])  # 恢复动量、步数
    return payload["iteration"]  # 交给训练脚本决定从第几步继续
