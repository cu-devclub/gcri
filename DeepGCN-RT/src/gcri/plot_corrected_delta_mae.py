#!/usr/bin/env python
"""Create corrected PAGTN and DeepGCN endpoint-effect forest plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TASK_ORDER = [
    "NP-KV", "SP-KV", "MP-KV", "P-KV",
    "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN",
]
TASK_LABELS = {
    "NP-KV": "NP-K", "SP-KV": "SNP-K", "MP-KV": "MP-K", "P-KV": "P-K",
    "NP-VAN": "NP-VDK", "SP-VAN": "SNP-VDK", "MP-VAN": "MP-VDK", "P-VAN": "P-VDK",
}


def load_intervals(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"task", "delta_mae", "ci95_lower", "ci95_upper"}
    if required - set(frame.columns):
        raise KeyError(f"{path}: missing {sorted(required-set(frame.columns))}")
    frame = frame.loc[frame["task"].isin(TASK_ORDER)].copy()
    if set(frame["task"]) != set(TASK_ORDER) or frame["task"].duplicated().any():
        raise ValueError(f"{path}: incomplete or duplicated endpoint intervals")
    return frame.set_index("task").loc[TASK_ORDER].reset_index()


def draw_panel(frame: pd.DataFrame, output_stem: Path, limits: tuple[float, float]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelsize": 11, "axes.labelweight": "normal",
        "xtick.labelsize": 9, "ytick.labelsize": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(6.7, 4.4))
    y = np.arange(len(TASK_ORDER))[::-1]
    delta = frame["delta_mae"].to_numpy(float)
    lower = frame["ci95_lower"].to_numpy(float)
    upper = frame["ci95_upper"].to_numpy(float)
    for index, (point, lo, hi) in enumerate(zip(delta, lower, upper)):
        positive = point >= 0
        color = "#236A98" if positive else "#C45147"
        marker = "o" if positive else "s"
        ax.errorbar(
            point, y[index], xerr=np.array([[point - lo], [hi - point]]),
            fmt=marker, markersize=6.2, markerfacecolor=color,
            markeredgecolor="white", markeredgewidth=0.7,
            ecolor=color, elinewidth=1.7, capsize=3.2, capthick=1.2, zorder=3,
        )
    ax.axvline(0, color="#999999", linestyle="--", linewidth=1.25, zorder=1)
    ax.set_xlim(*limits)
    ax.set_yticks(y)
    ax.set_yticklabels([TASK_LABELS[task] for task in TASK_ORDER])
    ax.set_xlabel(r"$\Delta$MAE (RI units)", fontweight="normal")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(
        0.985, 0.965, "Positive favors MTL", transform=ax.transAxes,
        ha="right", va="top", fontsize=9,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white",
              "edgecolor": "#B0B0B0", "alpha": 0.95},
    )
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    fig.tight_layout()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-ci", type=Path, required=True)
    parser.add_argument("--deepgcn-ci", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pagtn = load_intervals(args.pagtn_ci)
    deepgcn = load_intervals(args.deepgcn_ci)
    minimum = min(pagtn["ci95_lower"].min(), deepgcn["ci95_lower"].min(), 0)
    maximum = max(pagtn["ci95_upper"].max(), deepgcn["ci95_upper"].max(), 0)
    span = maximum - minimum
    padding = max(3.0, 0.05 * span)
    low = 5.0 * np.floor((minimum - padding) / 5.0)
    high = 5.0 * np.ceil((maximum + padding) / 5.0)
    limits = (float(low), float(high))
    draw_panel(pagtn, args.output_dir / "DeltaMAE_PAGTN_corrected", limits)
    draw_panel(deepgcn, args.output_dir / "DeltaMAE_DeepGCN_RT_corrected", limits)
    summary = pd.concat([
        pagtn.assign(backbone="PAGTN"),
        deepgcn.assign(backbone="DeepGCN-RT"),
    ], ignore_index=True)
    summary.to_csv(args.output_dir / "corrected_deltaMAE_plot_data.csv", index=False)
    print(f"Saved corrected figures with shared x limits {limits}")


if __name__ == "__main__":
    main()
