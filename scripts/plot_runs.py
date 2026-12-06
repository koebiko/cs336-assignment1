"""把 outputs/runs/<run>/run.jsonl 画成作业要的曲线图（§7.1 要求 loss vs 步数、以及 vs wall-clock）。

用法（仓库根目录）：
    python -m scripts.plot_runs            # 出到 outputs/figs/
产出四张图：
    fig1_main_loss.png     正式跑的 train/val 曲线（左：vs 步数；右：vs 训练墙钟分钟）
    fig2_lr_sweep.png      lr 扫描：4 档的 val 曲线 + 终值随 lr 的变化（找"临界 lr"）
    fig3_warm_lrmin.png    warmup 与 lr 地板（η_min）的对照
    fig4_ablations.png     §7.3 四个消融：val 曲线 + 终值条形图（含发散的那条）
    fig5_nope_long.png     NoPE 完整预算对照：两条 4 万步曲线 + gap 的收敛与平台
    fig6_batch.png         §7.2 batch 面板：各 batch 的 val 曲线 + 终值 vs batch（两条口径）
    fig7_lr_ladder.png     §7.2(b) 峰值 lr 加到 32× 的阶梯：只退化不发散，真发散来自删 RMSNorm
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无 GUI 后端，直接存文件
import matplotlib.pyplot as plt  # noqa: E402

RUNS = Path("outputs/runs")
FIGS = Path("outputs/figs")
FIGS.mkdir(parents=True, exist_ok=True)


def read_run(name: str) -> dict[str, list[dict]]:
    """读一个 run.jsonl，按事件分组成 train / eval 两条序列。"""
    path = RUNS / name / "run.jsonl"
    train, evals = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)  # 每行一个 JSON
        if rec.get("event") == "train":
            train.append(rec)
        elif rec.get("event") == "eval":
            evals.append(rec)
    return {"train": train, "eval": evals}


def wall_minutes(records: list[dict]) -> list[float]:
    """把"第几步 + 该步时的平均步时"折成训练累计墙钟分钟（不含启动/验证/存档的固定开销）。"""
    return [r["iteration"] * r["avg_step_s"] / 60.0 for r in records]


def align_wall(train: list[dict], evals: list[dict]) -> list[float]:
    """eval 记录本身不含耗时字段，用相邻 train 记录的平均步时线性插值出累计墙钟分钟。"""
    xs = [r["iteration"] for r in train]  # 已知点：步数
    ys = [r["iteration"] * r["avg_step_s"] / 60.0 for r in train]  # 已知点：累计分钟
    out = []
    for e in evals:
        it = e["iteration"]
        i = 0
        while i + 1 < len(xs) and xs[i + 1] < it:  # 定位区间
            i += 1
        if i + 1 >= len(xs) or xs[i] == xs[i + 1]:
            out.append(ys[i])
            continue
        w = (it - xs[i]) / (xs[i + 1] - xs[i])  # 区间内位置
        out.append(ys[i] + w * (ys[i + 1] - ys[i]))
    return out


def fig1_main() -> None:
    """正式跑：loss 随步数与墙钟时间的变化（作业明确要求两个横轴都要有）。"""
    run = read_run("full-327m")
    tr, ev = run["train"], run["eval"]
    steps_tr = [r["iteration"] for r in tr]
    loss_tr = [r["loss"] for r in tr]
    steps_ev = [r["iteration"] for r in ev]
    val_ev = [r["val_loss"] for r in ev]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    wall_ev = align_wall(tr, ev)  # eval 的墙钟位置由 train 记录插值得到
    for ax, x_tr, x_ev, xlabel in (
        (axes[0], steps_tr, steps_ev, "gradient steps"),
        (axes[1], wall_minutes(tr), wall_ev, "wall-clock minutes"),
    ):
        ax.plot(x_tr, loss_tr, lw=1.0, color="#888", label="train loss")
        ax.plot(x_ev, val_ev, "o-", ms=4, color="#c0392b", label="val loss")
        ax.axhline(1.45, ls="--", lw=1.0, color="#2c7", label="handout bar: val <= 1.45")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("cross-entropy loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title("loss vs steps")
    axes[1].set_title("loss vs wall-clock")
    axes[1].annotate(f"final val {val_ev[-1]:.3f}", xy=(wall_ev[-1], val_ev[-1]),
                     xytext=(-95, 22), textcoords="offset points", fontsize=8,
                     arrowprops=dict(arrowstyle="->", lw=0.8))
    fig.suptitle("TinyStories LM (4L/16H/d=512, 327.68M tokens)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_main_loss.png", dpi=150)
    plt.close(fig)


def fig2_lr_sweep() -> None:
    """lr 扫描：左图看曲线形状，右图看终值随 lr 的走势（含退化点）。"""
    names = [("lr-5e4", 5e-4), ("lr-1e3", 1e-3), ("lr-2e3", 2e-3), ("lr-4e3", 4e-3)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    finals = []
    for name, lr in names:
        ev = read_run(name)["eval"]
        steps = [r["iteration"] for r in ev]
        vals = [r["val_loss"] for r in ev]
        color = None
        axes[0].plot(steps, vals, "o-", ms=3, label=f"lr={lr:.0e}")
        finals.append((lr, vals[-1]))
    axes[0].set_xlabel("steps (40.96M tokens)")
    axes[0].set_ylabel("val loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].set_title("val curves at four peak learning rates")

    lrs = [f[0] for f in finals]
    vals = [f[1] for f in finals]
    axes[1].semilogx(lrs, vals, "o-", color="#333")
    best_i = int(min(range(len(vals)), key=lambda i: vals[i]))
    axes[1].annotate("best", xy=(lrs[best_i], vals[best_i]), xytext=(8, 6),
                     textcoords="offset points", fontsize=8)
    axes[1].annotate("degrades\n(edge of stability)", xy=(lrs[-1], vals[-1]), xytext=(-70, -30),
                     textcoords="offset points", fontsize=8,
                     arrowprops=dict(arrowstyle="->", lw=0.8))
    axes[1].set_xlabel("peak learning rate (log scale)")
    axes[1].set_ylabel("final val loss (step 5000)")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].set_title("final loss vs peak lr")
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_lr_sweep.png", dpi=150)
    plt.close(fig)


def fig3_warm_lrmin() -> None:
    """warmup 长度与 η_min 的对照（都以 lr=2e-3 为基准）。"""
    names = [("lr-2e3", "warmup 100, min 10%"), ("warm-50", "warmup 50, min 10%"),
             ("warm-500", "warmup 500, min 10%"), ("lrmin-1pct", "warmup 100, min 1%")]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, label in names:
        ev = read_run(name)["eval"]
        ax.plot([r["iteration"] for r in ev], [r["val_loss"] for r in ev], "o-", ms=3, label=label)
    ax.set_xlabel("steps (40.96M tokens)")
    ax.set_ylabel("val loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("warmup and lr-floor variants (all at peak lr 2e-3)")
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_warm_lrmin.png", dpi=150)
    plt.close(fig)


def fig4_ablations() -> None:
    """§7.3 四个消融：左图看曲线，右图看终值（含发散的那条）。"""
    runs = [
        ("lr-2e3", "baseline: pre-norm + RoPE + SwiGLU", "#333333"),
        ("abl-no-norm-lr2e3", "no RMSNorm @ lr 2e-3", "#e8a0a0"),
        ("abl-no-norm-lr5e4", "no RMSNorm @ lr 5e-4", "#c0392b"),
        ("abl-post-norm", "post-norm", "#2980b9"),
        ("abl-nope", "NoPE", "#8e44ad"),
        ("abl-silu", "SiLU FFN (d_ff=2048)", "#27ae60"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})

    for name, label, color in runs:
        ev = read_run(name)["eval"]
        finite = [(e["iteration"], e["val_loss"]) for e in ev if e["val_loss"] == e["val_loss"]]  # 过掉 NaN
        if not finite:  # 全程 NaN 的那条不画线，只在角落标注
            continue
        steps, vals = zip(*finite)
        if name == "lr-2e3":  # 基线用虚线，避免和消融线抢视线
            axes[0].plot(steps, vals, "--", lw=1.6, color=color, label=label)
        else:
            axes[0].plot(steps, vals, "o-", ms=3, lw=1.2, color=color, label=label)
    axes[0].annotate("no RMSNorm @ lr 2e-3: NaN from step 180 (diverged)",
                     xy=(0.04, 0.06), xycoords="axes fraction", fontsize=8, color="#c0392b")
    axes[0].set_xlabel("steps (40.96M tokens)")
    axes[0].set_ylabel("val loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].set_title("validation curves")

    finals = []  # (label, final val, color)；NaN 记为 None
    for name, label, color in runs:
        v = read_run(name)["eval"][-1]["val_loss"]
        finals.append((label, None if v != v else v, color))
    ok = [f for f in finals if f[1] is not None]
    ok.sort(key=lambda f: f[1])  # 终值从小到大排，越小越好（barh 从下往上画）
    base = next(f[1] for f in finals if f[0].startswith("baseline"))
    axes[1].barh([f[0] for f in ok], [f[1] for f in ok], color=[f[2] for f in ok], height=0.6)
    for i, (_, v, _) in enumerate(ok):
        axes[1].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8)  # 末端标数值
    axes[1].axvline(base, ls="--", lw=1.0, color="#333")  # 基线参考线
    axes[1].set_xlim(min(f[1] for f in ok) - 0.03, max(f[1] for f in ok) + 0.05)
    axes[1].set_xlabel("final val loss (step 5000)")
    axes[1].tick_params(axis="y", labelsize=8)
    axes[1].grid(alpha=0.3, axis="x")
    axes[1].set_title("final loss by variant")
    fig.suptitle("§7.3 ablations: 4 layers / 16 heads / d=512, 5000 steps (peak lr 2e-3 unless noted)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_ablations.png", dpi=150)
    plt.close(fig)


def val_curve(name: str) -> list[tuple[int, float]]:
    """取一条 run 的 (iteration, val_loss)，过掉 NaN/inf（发散的那条只保留有限点）。"""
    ev = read_run(name)["eval"]
    return [(e["iteration"], e["val_loss"]) for e in ev if e["val_loss"] == e["val_loss"]]


def tokens_m(iteration: int) -> float:
    """把步数折成"已见 token 数（百万）"：本实验统一 B=32、T=256 ⇒ 每步 8192 token。"""
    return iteration * 8192 / 1e6


def fig5_nope_long() -> None:
    """NoPE 在完整预算下的对照：左图两条曲线，右图 gap 随 token 的变化（收窄后进入平台）。"""
    base = val_curve("full-327m")
    nope = val_curve("abl-nope-327m")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})

    # ---- 左：两条曲线 ----
    ax = axes[0]
    ax.plot([tokens_m(it) for it, _ in base], [v for _, v in base], "-", marker="o", ms=3,
            lw=1.6, color="#333333", label="baseline: RoPE")
    ax.plot([tokens_m(it) for it, _ in nope], [v for _, v in nope], "--", marker="o", ms=3,
            lw=1.6, color="#8e44ad", label="NoPE: all layers, no position")
    ax.axhline(1.45, ls=":", lw=1.3, color="#2c7", label="handout bar: val <= 1.45")
    v_base, v_nope = base[-1][1], nope[-1][1]
    ax.text(0.035, 0.05,
            f"final: baseline {v_base:.3f}   NoPE {v_nope:.3f}   (+{v_nope - v_base:.3f})",
            transform=ax.transAxes, fontsize=8, va="bottom", color="#444",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbb", alpha=0.92))
    ax.set_ylim(1.27, 2.05)  # 上下各留一点白，避免标注贴边被裁
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("validation cross-entropy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("40k steps / 327.68M tokens, identical config except RoPE", fontsize=9)

    # ---- 右：gap = NoPE - baseline，按同一步数配对 ----
    ax = axes[1]
    base_by_it = dict(base)
    pairs = [(it, v - base_by_it[it]) for it, v in nope if it in base_by_it]
    xs = [tokens_m(it) for it, _ in pairs]
    gaps = [g for _, g in pairs]
    ax.plot(xs, gaps, "o-", ms=3.5, lw=1.5, color="#8e44ad")
    ax.axhline(0, lw=0.9, color="#333")
    ax.axhline(gaps[-1], ls="--", lw=1.0, color="#8e44ad", alpha=0.6)  # 平台参考线
    ax.annotate(f"plateau ≈ {gaps[-1]:.3f}", xy=(xs[-1], gaps[-1]), xytext=(-58, 20),
                textcoords="offset points", fontsize=8, color="#8e44ad",
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#8e44ad"))
    if len(pairs) > 7:  # 第 8 个点 = 8 倍预算（20 000 步 / 163.8 M）
        ax.annotate("first 8x budget: 0.138 -> 0.077", xy=(xs[7], gaps[7]), xytext=(6, 30),
                    textcoords="offset points", fontsize=8,
                    arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("then 2x more budget: only -0.010\n(slope -4.9e-7 / step)", xy=(xs[-2], gaps[-2]),
                xytext=(-120, -34), textcoords="offset points", fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("val loss gap (NoPE $-$ baseline)")
    ax.grid(alpha=0.3)
    ax.set_title("gap narrows, then flattens", fontsize=9)

    fig.suptitle("§7.3 NoPE at full budget: compensable inefficiency with a floor", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIGS / "fig5_nope_long.png", dpi=150)
    plt.close(fig)


def fig6_batch() -> None:
    """§7.2 batch 面板：左图把各 batch 的 val 曲线统一折成"已见 token"，右图看终值随 batch 的走势。

    左图横轴必须用 token 而不是步数——各 batch 每步吃进的 token 数不同（B×256），
    按步数画会把"B=64 只有 620 步"误读成"训练得更短"。
    右图同时画出两条口径：η 固定 2e-3 时终值随 B 呈 U 形（最低在 32），
    而 B=8 把 η 降到 1e-3（温度对齐）后的点落在整条曲线下方。
    """
    # (run 名, batch 大小, 图例, 颜色, 线型)
    runs = [
        ("bs-b1", 1, "B=1 (stopped, 5.0M tokens)", "#999999", "--"),
        ("bs-b8", 8, "B=8, peak lr 2e-3", "#d35400", "-"),
        ("bs-b8-lr1e3", 8, "B=8, peak lr 1e-3", "#e69f00", "-"),
        ("bs-b32", 32, "B=32, peak lr 2e-3", "#333333", "-"),
        ("bs-b64", 64, "B=64, peak lr 2e-3", "#2980b9", "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})

    # ---- 左：val 曲线（横轴 = 已见 token 百万）----
    ax = axes[0]
    for name, batch, label, color, style in runs:
        ev = read_run(name)["eval"]
        pts = [(e["iteration"] * batch * 256 / 1e6, e["val_loss"]) for e in ev
               if e["val_loss"] == e["val_loss"]]  # 过掉 NaN
        if not pts:  # bs-b128 一个 eval 点都没有
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, style, marker="o", ms=3, lw=1.4, color=color, label=label)
    ax.axvline(10.24, ls=":", lw=1.2, color="#555")  # 等 token 预算线
    ax.text(10.12, 2.72, "equal token budget (10.24M)", rotation=90, fontsize=8,
            color="#555", va="center", ha="center")  # 竖排贴线，避免横向溢出画框
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("validation cross-entropy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("batch size panel: all runs to ~10.24M tokens", fontsize=9)

    # ---- 右：终值 vs batch（两条口径）----
    ax = axes[1]
    fixed = [(8, "bs-b8"), (32, "bs-b32"), (64, "bs-b64")]  # η 固定 2e-3
    fx = [b for b, _ in fixed]
    fy = [read_run(n)["eval"][-1]["val_loss"] for _, n in fixed]
    ax.plot(fx, fy, "o-", color="#333333", lw=1.4, ms=6, label="peak lr 2e-3 (fixed $\\eta$)")
    v8_fixed = fy[0]
    v8_align = read_run("bs-b8-lr1e3")["eval"][-1]["val_loss"]
    ax.plot([8, 8], [v8_fixed, v8_align], "--", lw=1.2, color="#e69f00")  # 同一 batch 上把 η 降下来
    ax.plot([8], [v8_align], "o", ms=7, color="#e69f00",
            label="B=8, peak lr 1e-3 (aligned)")
    ax.text(0.30, 0.04,
            f"fixed $\\eta$=2e-3: U-shape, min at B=32\n"
            f"$\\eta$: 1e-3 $\\to$ 2e-3 at B=8 = +{v8_fixed - v8_align:.3f}\n"
            f"aligned B=8 beats that min by {fy[1] - v8_align:.3f}",
            transform=ax.transAxes, fontsize=7.5, va="bottom", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbb", alpha=0.92))
    ax.plot([128], [1.965], "x", ms=8, color="#c0392b")
    ax.text(128, 1.985, "B=128\nno data\n(8 GB overflow)", fontsize=7.5, color="#c0392b",
            ha="center", va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 32, 64, 128])
    ax.set_xticklabels(["8", "32", "64", "128"])
    ax.set_xlim(6, 175)
    ax.set_xlabel("batch size (log scale)")
    ax.set_ylabel("final val loss (~10.24M tokens)")
    ax.set_ylim(1.86, 2.14)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("final loss vs batch size", fontsize=9)

    fig.suptitle("§7.2 batch sizes: two invariants give two different minima", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIGS / "fig6_batch.png", dpi=150)
    plt.close(fig)


def fig7_lr_ladder() -> None:
    """§7.2(b) 峰值 lr 从 2e-3 加到 6.4e-2（32×）：同 500 步预算下的单调退化。

    五条 run 完全同预算、同 warmup 比例、同 eval 口径，只有峰值 lr 不同，
    所以右图那条单调曲线是"lr 加大 → 退化到多差"的直接读数；真正发散的是
    删掉 RMSNorm 的那条（在最优 lr 2e-3 上第 180 步 NaN），作为对照写进图例。
    """
    ladder = [
        (2e-3, "lr-lad-2e3", "#333333"),
        (4e-3, "lr-lad-4e3", "#8c564b"),
        (8e-3, "lr-lad-8e3", "#d35400"),
        (1.6e-2, "lr-lad-16e3", "#c0392b"),
        (6.4e-2, "lr-lad-64e3", "#7b241c"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))

    # ---- 左：五条曲线 ----
    ax = axes[0]
    finals = []
    for lr, name, color in ladder:
        ev = read_run(name)["eval"]
        vals = [e["val_loss"] for e in ev]
        ax.plot([e["iteration"] for e in ev], vals, "o-", ms=3.2, lw=1.4, color=color,
                label=f"peak lr {lr:.0e}")
        finals.append((lr, vals[-1]))
    ax.set_xlabel("gradient steps (500 steps = 4.10M tokens)")
    ax.set_ylabel("validation cross-entropy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("same 500-step budget, lr scaled up to 32x", fontsize=9)

    # ---- 右：终值 vs 峰值 lr ----
    ax = axes[1]
    lrs = [f[0] for f in finals]
    vals = [f[1] for f in finals]
    ax.semilogx(lrs, vals, "o-", color="#333333", lw=1.5, ms=6)
    for lr, v in finals:  # 每个点旁边标数值
        ax.annotate(f"{v:.2f}", xy=(lr, v), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7.5, color="#444")
    ax.plot([], [], "x", color="#c0392b", ms=9, mew=2, label="no RMSNorm @ 2e-3: NaN at step 180")
    ax.legend(fontsize=8, loc="lower right")
    ax.text(0.03, 0.93,
            "monotone degradation, never NaN\n(32x best lr, 500 steps)",
            transform=ax.transAxes, fontsize=8, va="top")
    ax.set_xlabel("peak learning rate (log scale)")
    ax.set_ylabel("final val loss at step 500")
    ax.set_ylim(2.15, 4.45)
    ax.set_xticks(lrs)  # 只保留五个实测点，关掉按 10 的幂排布的次刻度标签
    ax.set_xticklabels(["2e-3", "4e-3", "8e-3", "1.6e-2", "6.4e-2"])
    ax.minorticks_off()
    ax.grid(alpha=0.3)
    ax.set_title("final loss vs peak lr", fontsize=9)

    fig.suptitle("§7.2(b) edge of stability: lr is not the binding constraint, normalization is",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIGS / "fig7_lr_ladder.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig1_main()
    fig2_lr_sweep()
    fig3_warm_lrmin()
    fig4_ablations()
    fig5_nope_long()
    fig6_batch()
    fig7_lr_ladder()
    print("figures ->", FIGS.resolve())
