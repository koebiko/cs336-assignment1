"""Assignment 1 的模型基础层（从零实现）。

约定（对齐官方参考实现，见 tests/adapters.py 的注释）：
- 权重形状与参考模型一致，参考权重可以直接塞进来做快照测试；
- 所有投影层不带 bias（现代 LLM 的惯例，省的参数也不影响表达力）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F  # 训练加速时用 torch 的融合注意力内核（scaled_dot_product_attention）


class Linear(nn.Module):
    """无 bias 的线性层：y = xW^T，权重 W 的形状是 (d_out, d_in)。

    Args:
        in_features:  输入特征维度 d_in；
        out_features: 输出特征维度 d_out；
        device:       权重落在哪块设备（测试里是 CPU）；
        dtype:        权重精度（测试里是 float32，训练时用 bf16）。

    Input:  x，形状 (..., d_in)，前导维随意（batch、序列维都算 "..."）。
    Output: y，形状 (..., d_out)，前导维原样保留。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features    # 记住 d_in：初始化标准差里要用到它
        self.out_features = out_features  # 记住 d_out：同上，σ 依赖 d_in + d_out
        factory_kwargs = {"device": device, "dtype": dtype}  # 打包，建张量时直接解包，免得每处都写

        self.weight = nn.Parameter(  # 注册成可学习参数：会被优化器收集、会进 state_dict
            torch.empty((out_features, in_features), **factory_kwargs)  # 先占位（(d_out, d_in)），值下一步再填
        )
        self.reset_parameters()  # 按课里的初始化口径填值

    def reset_parameters(self) -> None:
        """Xavier 折中初始化：σ = sqrt(2/(d_in+d_out))，在 ±3σ 处截断。"""
        sigma = math.sqrt(2.0 / (self.in_features + self.out_features))  # 前向、反向各让一步的折中标准差
        nn.init.trunc_normal_(  # 截断正态采样：±3σ 之外的样本被夹回边界，极端值不进初始权重
            self.weight,  # 原地写入权重张量
            mean=0.0,  # 均值为 0，Xavier 推导的前提
            std=sigma,  # 标准差就是上面算出的 σ
            a=-3.0 * sigma,  # 下界 -3σ
            b=3.0 * sigma,  # 上界 +3σ
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 的形状是 (..., d_in)，weight 的形状是 (d_out, d_in)
        return x @ self.weight.transpose(-1, -2)  # 沿 d_in 轴收缩：x 的最后一维 × 权重的最后一维 → (..., d_out)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias=False"  # 打印模块时显示配置


class Embedding(nn.Module):
    """查表式嵌入：把整数 token id 映射成 d_model 维向量。

    Args:
        num_embeddings: 词表大小，等于权重行数；
        embedding_dim:  每个 token 的向量维度 d_model，等于权重列数；
        device:         权重所在设备；
        dtype:          权重精度。

    Input:  token_ids，形状 (...,)，整数（int64）。
    Output: x，形状 (..., d_model)。
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings  # 词表大小，决定权重有几行
        self.embedding_dim = embedding_dim  # 向量维度，决定每行多宽
        factory_kwargs = {"device": device, "dtype": dtype}  # 打包设备与精度
        self.weight = nn.Parameter(  # 注册为可学习参数，形状 (vocab_size, d_model)
            torch.empty((num_embeddings, embedding_dim), **factory_kwargs)
        )
        self.reset_parameters()  # 按课里口径填初始化值

    def reset_parameters(self) -> None:
        """嵌入层用 N(0,1) 截断到 ±3，比投影层大一个量级是刻意的。"""
        nn.init.trunc_normal_(  # 截断正态采样
            self.weight,  # 原地写入权重
            mean=0.0,  # 均值 0
            std=1.0,  # 标准差 1（不是 2/(fan_in+fan_out) 那套，嵌入不做方差守恒）
            a=-3.0,  # 下截断
            b=3.0,  # 上截断
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids 形状 (...,)，int64；没有乘加，只有按行取数
        return self.weight[token_ids]  # 高级索引：(...,) → (..., d_model)


class RMSNorm(nn.Module):
    """RMSNorm：按每个 token 的最后一维做均方缩放，不平移、不减均值。

    Args:
        d_model: 被归一化的特征维度（最后一维）；
        eps:     加在均方里的小常数，避免除零（默认 1e-5）；
        device:  gain 所在设备；
        dtype:   gain 的精度。

    Input:  x，形状 (..., d_model)。
    Output: y，形状 (..., d_model)，dtype 与输入一致。
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model  # 记录特征维度，forward 里沿这一维求均方
        self.eps = eps  # 数值稳定项
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))  # γ 初始全 1：原样通过

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状 (..., d_model)
        x_fp32 = x.to(torch.float32)  # 升到 fp32：bf16 下 x^2 求和会丢有效位
        mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)  # 沿最后一维求均方，keepdim 保留形状以便广播
        rstd = torch.rsqrt(mean_square + self.eps)  # 1/sqrt(均方+eps)，eps 在根号里
        y = x_fp32 * rstd * self.weight.to(torch.float32)  # 缩放（γ 同样升 fp32 再乘），没有平移项
        return y.to(x.dtype)  # 降回输入精度，下游张量的 dtype 和显存占用都不变

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, eps={self.eps}"  # 打印模块时显示配置


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU（Swish-1）：逐元素 x * sigmoid(x)，无参数。"""
    return x * torch.sigmoid(x)  # 输入乘上自己的 sigmoid；负区仍有梯度，不像 ReLU 会“死”


class SwiGLU(nn.Module):
    """门控前馈层：y = W2( SiLU(W1 x) ⊙ (W3 x) )。

    Args:
        d_model: 输入与输出维度；
        d_ff:    内层维度（训练时取 8/3 * d_model，测试里由调用方给定）；
        device:  三个投影所在设备；
        dtype:   三个投影的精度。

    Input:  x，形状 (..., d_model)。
    Output: y，形状 (..., d_model)。
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)  # 门控分支：(..., d_model) → (..., d_ff)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)  # 直通分支：同上形状
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)  # 下投影：(..., d_ff) → (..., d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = silu(self.w1(x))  # 先升维到 d_ff，再过 SiLU：这一路输出充当“阀门”
        value = self.w3(x)  # 另一路升维到 d_ff，原样通过
        return self.w2(gate * value)  # 逐元素相乘（Hadamard 积）后下投影回 d_model

    def extra_repr(self) -> str:
        return f"d_model={self.w1.in_features}, d_ff={self.w1.out_features}"  # 打印模块时显示配置


class SiLUFFN(nn.Module):
    """无门控前馈层（§7.3 Ablation 4 的 SiLU 基线）：y = W2 SiLU(W1 x)。

    与 SwiGLU 相比少一个权重矩阵（2 个 vs 3 个），所以内层维度要放大到
    d_ff = 4 * d_model 才能"approximately matched parameter counts"：
        本层    2 * d_model * 4d      = 8 d_model²
        SwiGLU  3 * d_model * (8/3)d  = 8 d_model²
    手稿就是这么设定的（d_model=512 → d_ff=2048，正好仍是 64 的倍数）。

    Args:
        d_model: 输入与输出维度；
        d_ff:    内层维度（做这条消融时应传 4 * d_model）；
        device:  两个投影所在设备；
        dtype:   两个投影的精度。

    Input:  x，形状 (..., d_model)。
    Output: y，形状 (..., d_model)。
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)  # 升维：(..., d_model) → (..., d_ff)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)  # 降维：(..., d_ff) → (..., d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)))  # 只有一路：SiLU 后直接降维，没有 Hadamard 门控

    def extra_repr(self) -> str:
        return f"d_model={self.w1.in_features}, d_ff={self.w1.out_features}"  # 打印模块时显示配置


class RotaryPositionalEmbedding(nn.Module):
    """RoPE：按 token 位置把向量的每一对维度旋转一个角度。

    Args:
        d_k:         被旋转的维度（多头时等于 d_model // num_heads），必须为偶数；
        theta:       频率的底数 Θ（训练用 10000）；
        max_seq_len: 预计算表覆盖的最大位置数；
        device:      cos/sin 表所在设备。

    Input:  x，形状 (..., T, d_k)；
            token_positions，形状 (...)，整数位置（可为 (T,) 或 (B,T)），缺省则用 0..T-1。
    Output: y，形状 (..., T, d_k)，dtype 与输入一致。
    """

    def __init__(
        self,
        d_k: int,
        theta: float,
        max_seq_len: int,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        assert d_k % 2 == 0, "d_k 必须是偶数：两两相邻成对旋转"  # 否则拆不出整数对
        self.d_k = d_k  # 每对的维度总数，forward 里拆分要用
        self.theta = theta  # 频率底数，缓存时算一次
        self.max_seq_len = max_seq_len  # 表覆盖的最大位置

        # 维度对的下标 i = 0, 2, 4, ...（每对取一个），频率 θ_i = Θ^(-2i/d_k)
        exponents = torch.arange(0, d_k, 2, dtype=torch.float32, device=device) / d_k  # (d_k/2,)
        inv_freq = theta ** (-exponents)  # (d_k/2,) 各对的频率，越低频的维度对转得越慢
        positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)  # (max_seq_len,)
        angles = torch.outer(positions, inv_freq)  # 外积：(max_seq_len, d_k/2)，第 m 行是位置 m 的角度谱

        # fp32 存表（角度精度便宜得多），用时再按输入 dtype 转；persistent=False 表示不写进 state_dict
        self.register_buffer("cos_table", torch.cos(angles), persistent=False)  # (max_seq_len, d_k/2)
        self.register_buffer("sin_table", torch.sin(angles), persistent=False)  # 同上

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len = x.shape[-2]  # 序列长度，缺省位置就用 0..T-1
        if token_positions is None:  # 不传位置时按顺序排
            token_positions = torch.arange(seq_len, device=x.device)  # (T,)

        cos = self.cos_table[token_positions]  # 查表：(...) → (..., d_k/2)，行是位置、列是维度对
        sin = self.sin_table[token_positions]  # 同上
        cos = cos.to(x.dtype)  # 统一精度；这里不加新轴，靠“右对齐广播”直接对上 (...,T,d_k/2)
        sin = sin.to(x.dtype)  # 同理

        pairs = x.reshape(*x.shape[:-1], self.d_k // 2, 2)  # 最后一维按相邻两维折成 (d_k/2, 2)
        even = pairs[..., 0]  # (..., T, d_k/2) 每对的偶数维 x_{2i}
        odd = pairs[..., 1]  # (..., T, d_k/2) 每对的奇数维 x_{2i+1}

        rotated_even = even * cos - odd * sin  # x_{2i}cos - x_{2i+1}sin
        rotated_odd = even * sin + odd * cos  # x_{2i}sin + x_{2i+1}cos
        rotated = torch.stack([rotated_even, rotated_odd], dim=-1)  # (..., T, d_k/2, 2) 交错拼回
        return rotated.flatten(-2)  # 合并最后两维 → (..., T, d_k)，顺序与原向量一致

    def extra_repr(self) -> str:
        return f"d_k={self.d_k}, theta={self.theta}, max_seq_len={self.max_seq_len}"  # 打印配置


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """沿 dim 做数值稳定的 softmax：先减该切片的最大值，再取指数、归一化。

    Args:
        x:   任意形状的分数（logits）；
        dim: 归一化所在的维度。
    Output: 同形状，沿 dim 求和为 1。
    """
    x_max = x.max(dim=dim, keepdim=True).values  # 每个切片的最大值，keepdim 保留该维以便原样减回
    shifted = x - x_max  # 最大项变 0，其余为负：exp 不会溢出（exp(100) 在 float32 就是 inf）
    exp = shifted.exp()  # 最大项 exp(0)=1，其余 ∈ (0,1]
    return exp / exp.sum(dim=dim, keepdim=True)  # 归一化；分母同样 keepdim 才能广播回原形状


_MASK_FILL = -1e9  # 屏蔽位置填的有限大负数：exp(-1e9) 在 fp32 下精确下溢为 0


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """缩放点积注意力：softmax(QK^T/√d_k + mask)V。

    Args:
        Q:    (..., n_queries, d_k)
        K:    (..., n_keys,    d_k)
        V:    (..., n_keys,    d_v)
        mask: 布尔张量 (..., n_queries, n_keys)，True 表示保留、False 表示屏蔽；None 表示不屏蔽。
    Output: (..., n_queries, d_v)
    """
    d_k = Q.shape[-1]  # 缩放因子用的特征维度
    scores = Q @ K.transpose(-1, -2) / math.sqrt(d_k)  # (..., n_queries, n_keys)；除以 √d_k 压住点积的方差

    if mask is not None:  # 有 mask 才处理
        scores = scores.masked_fill(~mask, _MASK_FILL)  # `~` 把“保留”取反成“屏蔽”；False 位置填大负数

    attn = softmax(scores, dim=-1)  # 沿 key 维归一化：每条 query 对各个 key 的权重，和为 1
    return attn @ V  # (..., n_queries, n_keys) @ (..., n_keys, d_v) → (..., n_queries, d_v)


def make_causal_mask(n_queries: int, n_keys: int, device=None) -> torch.Tensor:
    """构造因果（下三角）mask：位置 i 的 query 只能看见 key 0..i。

    Args:
        n_queries: query 序列长度 T_q；
        n_keys:    key 序列长度 T_k（自注意力且无缓存时 T_k == T_q）。
    Output: 布尔张量 (T_q, T_k)，True=保留、False=屏蔽；靠广播可直接对上 (B, H, T_q, T_k)。
    """
    # 行号 = query 位置 i，列号 = key 位置 j；j <= i 才允许看（含对角：自己看自己）
    rows = torch.arange(n_queries, device=device)[:, None]  # (T_q, 1)
    cols = torch.arange(n_keys, device=device)[None, :]  # (1, T_k)
    # 位置偏移在 KV 缓存时用到：若 T_q < T_k（前面已有缓存），第 i 行对应绝对位置 i + (T_k - T_q)
    return cols <= rows + (n_keys - n_queries)


class MultiHeadAttention(nn.Module):
    """因果多头自注意力：score 用全部 d_model 一次投影，再按头切开；RoPE 只加在 q/k 上。

    Args:
        d_model:     输入输出维度，必须能被 num_heads 整除；
        num_heads:   头数 H；
        max_seq_len: RoPE 表覆盖的最大位置（不传 theta 时可省略）；
        theta:       RoPE 底数 Θ；与 max_seq_len 同时给出才启用 RoPE；
        device/dtype: 权重落在哪、什么精度。
    内部 state_dict 键：`q_proj.weight`、`k_proj.weight`、`v_proj.weight`、`output_proj.weight`。

    Input:  x，形状 (..., T, d_model)；
            token_positions，形状 (...)，整数位置，缺省用 0..T-1（只在启用 RoPE 时有意义）。
    Output: y，形状 (..., T, d_model)。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int | None = None,
        theta: float | None = None,
        use_rope: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除：每个头分到 d_k = d_model // H"  # 否则切不整
        self.d_model = d_model  # 记录，forward 里合并头要用
        self.num_heads = num_heads  # 头数 H
        self.d_head = d_model // num_heads  # 每个头的维度 d_k

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)  # 全部维度一次性投影：(...,d_model) → (...,d_model)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)  # 同上；不是先拆头再乘小矩阵
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)  # 同上
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)  # 拼接后的稠密层，把混好的信息写回 d_model

        # 训练加速开关。默认 False：验收测试必须跑我们自己手写的 SDPA。
        # 置 True 后 forward 走 torch 的融合内核（分块 + 在线 softmax），整块 (T,T) 分数从不落显存。
        self.use_fused_sdpa = False

        if theta is not None and use_rope:  # 给了 Θ 且没关掉 → 启用 RoPE（B10 那条路径）
            assert max_seq_len is not None, "启用 RoPE 时必须给 max_seq_len：cos/sin 表要预先建好"
            self.rope = RotaryPositionalEmbedding(  # 旋转维度是“头维度”d_k，不是 d_model
                d_k=self.d_head, theta=theta, max_seq_len=max_seq_len, device=device
            )
        else:  # 不启用 RoPE：B9 路径，或 §7.3 的 NoPE 消融（use_rope=False 让旋转退化为恒等）
            self.rope = None

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (..., T, d_model)。允许任意前导维，下面统一摊平成 (B, T, d_model) 处理
        lead_shape = x.shape[:-2]  # 除最后两维以外的所有维（batch、或 batch+其他）
        T = x.shape[-2]  # 序列长度
        x_flat = x.reshape(-1, T, self.d_model)  # (B, T, d_model)，B = 前导维之积
        B = x_flat.shape[0]  # 摊平后的 batch 大小

        q = self.q_proj(x_flat)  # (B, T, d_model)：在完整 d_model 上投影，跨头混合
        k = self.k_proj(x_flat)  # 同上
        v = self.v_proj(x_flat)  # 同上

        # 拆头：最后一维 d_model → (H, d_k)，再把 head 维挪到序列维前面
        q = q.view(B, T, self.num_heads, self.d_head).transpose(1, 2)  # (B, H, T, d_k)
        k = k.view(B, T, self.num_heads, self.d_head).transpose(1, 2)  # (B, H, T, d_k)
        v = v.view(B, T, self.num_heads, self.d_head).transpose(1, 2)  # (B, H, T, d_k)

        if self.rope is not None:  # 只有 q/k 旋转，v 不旋转（v 不参与打分）
            q = self.rope(q, token_positions)  # 位置不同则角度不同，点积只依赖相对距离
            k = self.rope(k, token_positions)  # 与 q 用同一套位置，才能比出相对差

        if self.use_fused_sdpa:  # 训练路径：融合内核，省显存也更快（分块 + 在线 softmax，T² 矩阵不落显存）
            # is_causal=True 等价于我们那张下三角掩码，但省掉每步构造 (T,T) 布尔张量、也省掉 mask 的读写。
            # 前提是 query/key 等长（训练里恒成立）；将来做 KV cache（n_keys > n_queries）必须回落到下面的显式掩码。
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, H, T, d_k)
        else:  # 验收路径：手写实现，逐行对应公式，测试跑的就是这条
            mask = make_causal_mask(T, T, device=x.device)  # (T, T)，True=保留；自动广播到 (B, H, T, T)
            attn_out = scaled_dot_product_attention(q, k, v, mask)  # (B, H, T, d_k)

        attn_out = attn_out.transpose(1, 2)  # (B, T, H, d_k)：head 维挪回 d_k 左边，才能展平
        attn_out = attn_out.reshape(B, T, self.d_model)  # (B, T, d_model)：这一步就是“拼接”

        out = self.output_proj(attn_out)  # (B, T, d_model)：稠密层混合各头的信息
        return out.reshape(*lead_shape, T, self.d_model)  # 还原调用方给的前导维


class TransformerBlock(nn.Module):
    """一个 Transformer 块；归一化位置与 FFN 类型可切换（供 §7.3 的消融使用）。

    Args:
        d_model:     残差流的宽度（输入输出都保持这个宽度）；
        num_heads:   注意力头数；
        d_ff:        FFN 的中间维度（silu 时调用方应传 4*d_model 对齐参数量）；
        max_seq_len: RoPE 表覆盖的最大位置；
        theta:       RoPE 底数；
        norm_mode:   "pre"（默认，先归一化再算子层）/"post"（残差相加后再归一化）/"none"（完全不要归一化）；
        use_rope:    False 时 RoPE 退化为恒等（NoPE 消融）；
        ffn_type:    "swiglu"（默认）/"silu"（无门控基线）；
        device/dtype: 权重所在设备与精度。
    内部 state_dict 键随开关变化：`ln1.*`/`ln2.*`（none 时不存在）、`attn.*`、`ffn.*`。

    Input:  x，形状 (..., T, d_model)；token_positions 可选，透传给注意力里的 RoPE。
    Output: y，同形状。残差流宽度不变，所以块可以层层堆叠。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int | None = None,
        theta: float | None = None,
        norm_mode: str = "pre",
        use_rope: bool = True,
        ffn_type: str = "swiglu",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if norm_mode not in ("pre", "post", "none"):  # 守住取值，避免拼错后静默走错分支
            raise ValueError(f"norm_mode 必须是 pre/post/none，收到 {norm_mode}")
        if ffn_type not in ("swiglu", "silu"):
            raise ValueError(f"ffn_type 必须是 swiglu/silu，收到 {ffn_type}")
        self.norm_mode = norm_mode  # forward 按它选三种残差结构
        self.attn = MultiHeadAttention(  # 因果多头自注意力：mask 与 RoPE 都在它内部
            d_model=d_model,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            theta=theta,
            use_rope=use_rope,  # NoPE 消融在这里下发
            device=device,
            dtype=dtype,
        )
        if norm_mode == "none":  # §7.3 Ablation 1：一个归一化都不留
            self.ln1 = nn.Identity()  # 占位，保持属性名一致、forward 不用分支取模块
            self.ln2 = nn.Identity()
        else:  # pre / post 都要归一化，只是施加位置不同（post 在残差相加之后）
            self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)  # 第一个子层配套的归一化
            self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)  # 第二个子层配套的归一化
        self.ffn = (  # §7.3 Ablation 4：门控 vs 无门控
            SiLUFFN(d_model, d_ff, device=device, dtype=dtype)
            if ffn_type == "silu"
            else SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        )
        self.ffn_type = ffn_type

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.norm_mode == "pre":  # 默认结构：归一化在子层之前，残差连归一化之前的 x
            x = x + self.attn(self.ln1(x), token_positions)  # 子层 1：ln → attn → 加残差
            x = x + self.ffn(self.ln2(x))  # 子层 2：ln → ffn → 加残差
        elif self.norm_mode == "post":  # §7.3 Ablation 2：归一化挪到残差相加之后（eq 27/28）
            x = self.ln1(x + self.attn(x, token_positions))  # z = RMSNorm(x + Attn(x))
            x = self.ln2(x + self.ffn(x))  # y = RMSNorm(z + FFN(z))
        else:  # "none"：§7.3 Ablation 1，连归一化的占位都不参与计算
            x = x + self.attn(x, token_positions)  # 纯残差累加，尺度不受控
            x = x + self.ffn(x)
        return x


class TransformerLM(nn.Module):
    """完整的解码器式语言模型：嵌入 → N 个块 → 末端归一化 → 投到词表。

    Args:
        vocab_size:     词表大小（输出维度）；
        context_length: 支持的最大上下文长度，RoPE 表按它预建；
        d_model:        残差流宽度；
        num_layers:     块的层数 N；
        num_heads:      每层注意力头数；
        d_ff:           FFN 中间维度（ffn_type="silu" 时应传 4*d_model 以对齐参数量）；
        rope_theta:     RoPE 底数 Θ；
        norm_mode:      "pre"（默认）/"post"/"none"，对应 §7.3 的归一化消融；
        use_rope:       False 时退化为 NoPE（§7.3 Ablation 2）；
        ffn_type:       "swiglu"（默认）/"silu"（§7.3 Ablation 4）；
        device/dtype:   权重所在设备与精度。
    内部 state_dict 键：`token_embeddings.weight`、`layers.{i}.*`、`ln_final.weight`、`lm_head.weight`。

    Input:  token_ids，形状 (..., T)，int64；token_positions 可选，形状 (..., T)。
    Output: logits，形状 (..., T, vocab_size)，**未过 softmax**。
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        norm_mode: str = "pre",
        use_rope: bool = True,
        ffn_type: str = "swiglu",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size  # 输出维度
        self.context_length = context_length  # 最大上下文，RoPE 表长度
        self.d_model = d_model  # 残差流宽度
        self.num_layers = num_layers  # 层数
        self.norm_mode = norm_mode  # 记录，便于日志与自检
        self.use_rope = use_rope
        self.ffn_type = ffn_type

        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)  # (vocab, d_model)

        # 用 ModuleList 而不是 Sequential：每层要各自的实例，且 forward 里还要额外传位置
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,  # RoPE 表按最大上下文建一次，各层共用形状
                    theta=rope_theta,
                    norm_mode=norm_mode,  # 消融开关逐层下发
                    use_rope=use_rope,
                    ffn_type=ffn_type,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)  # 每轮新建一个独立实例，参数不共享
            ]
        )

        if norm_mode == "none":  # 全删归一化时，末端那个也一起删（手稿 "all of the RMSNorms"）
            self.ln_final = nn.Identity()
        else:
            self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)  # 末端归一化：把残差流尺度收回正常水平
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)  # 投到词表维，得到每个 token 的打分

    def forward(
        self,
        token_ids: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # token_ids: (..., T)，int64
        T = token_ids.shape[-1]  # 实际序列长度，可能小于 context_length
        if token_positions is None:  # 不传就按顺序 0..T-1（训练时的常规情况）
            token_positions = torch.arange(T, device=token_ids.device)  # (T,)，会广播到各层

        x = self.token_embeddings(token_ids)  # (..., T, d_model)
        for layer in self.layers:  # 逐层串联，每层都拿到同一份位置
            x = layer(x, token_positions)  # 残差流宽度不变，形状始终 (..., T, d_model)
        x = self.ln_final(x)  # (..., T, d_model)
        return self.lm_head(x)  # (..., T, vocab_size)，logits

    def set_fused_sdpa(self, enabled: bool = True) -> None:
        """统一切换所有注意力层的实现路径。

        True  = 走 torch 的融合内核（训练用，省显存且更快）；
        False = 走我们手写的 scaled_dot_product_attention（验收测试用）。
        默认是 False，所以测试不需要任何额外操作就能跑手写实现。
        """
        for block in self.layers:  # 逐层下发，只影响注意力子层
            block.attn.use_fused_sdpa = enabled
