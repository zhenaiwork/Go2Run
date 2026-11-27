#!/usr/bin/env python3
"""把 TensorBoard 里的 Train/mean_reward 曲线画成 K 线（蜡烛图）样式。

用法:
    python plot_reward_kline.py [日志目录] [--bars N] [--out 输出路径]

每根 K 线由一段连续的 mean_reward 采样聚合而成:
    open  = 该段第一个值
    close = 该段最后一个值
    high  = 该段最大值
    low   = 该段最小值
上涨(close >= open)为红色，下跌为绿色（A 股习惯）。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DEFAULT_LOG = (
    "/home/zhenai/AI/RL/Go2Run/logs/rsl_rl/go2_recovery_flat/2026-11-26_10-46-06"
)
TAG = "Train/mean_reward"

UP_COLOR = "#e74c3c"    # 红：上涨
DOWN_COLOR = "#2ecc71"  # 绿：下跌


def load_scalars(log_dir: str, tag: str) -> tuple[np.ndarray, np.ndarray]:
    ea = EventAccumulator(log_dir, size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags()["scalars"]:
        raise SystemExit(f"日志中没有 tag: {tag}")
    events = ea.Scalars(tag)
    steps = np.array([e.step for e in events], dtype=np.int64)
    values = np.array([e.value for e in events], dtype=np.float64)
    return steps, values


def aggregate_ohlc(
    steps: np.ndarray, values: np.ndarray, n_bars: int
) -> dict[str, np.ndarray]:
    """把序列等分成 n_bars 段，每段聚合成一根 K 线。"""
    n = len(values)
    n_bars = max(1, min(n_bars, n))
    # 用边界索引切分，尽量均匀
    edges = np.linspace(0, n, n_bars + 1).astype(int)

    o, h, l, c, x = [], [], [], [], []
    for i in range(n_bars):
        s, e = edges[i], edges[i + 1]
        if e <= s:
            continue
        seg = values[s:e]
        o.append(seg[0])
        c.append(seg[-1])
        h.append(seg.max())
        l.append(seg.min())
        x.append(steps[s:e].mean())

    return {
        "x": np.array(x),
        "open": np.array(o),
        "high": np.array(h),
        "low": np.array(l),
        "close": np.array(c),
    }


def moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(arr) < window:
        return arr.copy()
    kernel = np.ones(window) / window
    ma = np.convolve(arr, kernel, mode="valid")
    pad = np.full(window - 1, np.nan)
    return np.concatenate([pad, ma])


def plot_kline(
    ohlc: dict[str, np.ndarray],
    raw_steps: np.ndarray,
    raw_values: np.ndarray,
    out_path: str,
    title: str,
    ma_windows: tuple[int, ...] = (5, 20),
) -> None:
    x = ohlc["x"]
    o, h, l, c = ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"]

    fig, ax = plt.subplots(figsize=(16, 8), dpi=130)
    fig.patch.set_facecolor("#0f1115")
    ax.set_facecolor("#0f1115")

    # 蜡烛宽度（按 x 轴间距自适应）
    if len(x) > 1:
        width = (x[-1] - x[0]) / len(x) * 0.65
    else:
        width = 1.0

    for xi, oi, hi, li, ci in zip(x, o, h, l, c):
        color = UP_COLOR if ci >= oi else DOWN_COLOR
        # 影线
        ax.plot([xi, xi], [li, hi], color=color, linewidth=0.9, zorder=2)
        # 实体
        body_low = min(oi, ci)
        body_h = abs(ci - oi)
        if body_h < 1e-9:  # 十字星
            ax.plot([xi - width / 2, xi + width / 2], [ci, ci],
                    color=color, linewidth=1.2, zorder=3)
        else:
            ax.add_patch(
                Rectangle(
                    (xi - width / 2, body_low),
                    width,
                    body_h,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=0.6,
                    zorder=3,
                )
            )

    # 均线
    ma_colors = ["#f1c40f", "#3498db", "#9b59b6", "#e67e22"]
    for i, w in enumerate(ma_windows):
        ma = moving_average(c, w)
        ax.plot(x, ma, color=ma_colors[i % len(ma_colors)],
                linewidth=1.4, label=f"MA{w}", zorder=4)

    # 原始曲线（淡色参考）
    ax.plot(raw_steps, raw_values, color="#7f8c8d", linewidth=0.6,
            alpha=0.35, label="raw mean_reward", zorder=1)

    ax.set_title(title, color="#ecf0f1", fontsize=15, pad=14)
    ax.set_xlabel("iteration (step)", color="#bdc3c7")
    ax.set_ylabel("mean_reward", color="#bdc3c7")
    ax.tick_params(colors="#95a5a6")
    for spine in ax.spines.values():
        spine.set_color("#2c3e50")
    ax.grid(True, color="#2c3e50", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend(facecolor="#1a1d23", edgecolor="#2c3e50", labelcolor="#ecf0f1",
              loc="upper left")

    # 标注最高/最低
    imax, imin = int(np.argmax(h)), int(np.argmin(l))
    ax.annotate(f"high {h[imax]:.1f}", (x[imax], h[imax]),
                textcoords="offset points", xytext=(0, 10),
                ha="center", color=UP_COLOR, fontsize=9)
    ax.annotate(f"low {l[imin]:.1f}", (x[imin], l[imin]),
                textcoords="offset points", xytext=(0, -16),
                ha="center", color=DOWN_COLOR, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"已保存: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="mean_reward K 线图")
    ap.add_argument("log_dir", nargs="?", default=DEFAULT_LOG)
    ap.add_argument("--bars", type=int, default=120, help="K 线根数 (默认 120)")
    ap.add_argument("--out", default=None, help="输出图片路径")
    args = ap.parse_args()

    steps, values = load_scalars(args.log_dir, TAG)
    ohlc = aggregate_ohlc(steps, values, args.bars)

    out = args.out or str(Path(args.log_dir) / "mean_reward_kline.png")
    title = f"{TAG}  K-line  ({Path(args.log_dir).name})"
    plot_kline(ohlc, steps, values, out, title)

    # 打印摘要
    print(f"采样点: {len(values)}  step: {steps[0]} -> {steps[-1]}")
    print(f"K 线根数: {len(ohlc['x'])}")
    print(f"最高: {ohlc['high'].max():.2f}  最低: {ohlc['low'].min():.2f}  "
          f"最终: {values[-1]:.2f}")


if __name__ == "__main__":
    main()
