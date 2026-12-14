"""Regenerate the scaled experiment figures from the released CSV tables."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from paths import ROOT, read

INK = "#152b3c"
BLUE = "#155c9d"
TEAL = "#00796b"
ORANGE = "#c85524"
MUTED = "#536b79"
GRID = "#d9e2e7"


def canvas(title, subtitle, rows=1):
    fig, ax = plt.subplots(
        rows, 2 if rows == 1 else 1, figsize=(11, 5.1 if rows == 1 else 6.4), dpi=155
    )
    fig.subplots_adjust(
        left=0.085,
        right=0.97,
        bottom=0.18 if rows == 1 else 0.14,
        top=0.76 if rows == 1 else 0.82,
        wspace=0.26,
        hspace=0.56,
    )
    fig.text(0.06, 0.91, title, size=17, weight="bold", color=INK)
    fig.text(0.06, 0.85 if rows == 1 else 0.865, subtitle, size=10.5, color=MUTED)
    for a in ax:
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color(GRID)
        a.tick_params(axis="both", length=0, pad=7, labelcolor=MUTED)
        a.grid(axis="y", color=GRID, linewidth=0.75)
        a.set_axisbelow(True)
    return fig, ax


def training(folder):
    series = {}
    for fw in ("torch", "jittor"):
        path = folder / f"{fw}_train_steps.csv"
        if path.exists():
            with path.open(encoding="utf8") as f:
                series[fw] = np.array([float(r["bce"]) for r in csv.DictReader(f)])
    if not series:
        return
    n = min(map(len, series.values()))
    window = min(100, max(1, n // 8))
    fig, (a, b) = canvas(
        "DETRIS-B   /   Continuing from the released checkpoint",
        f"RefCOCO train     ·     FP32     ·     {window}-step trailing means     ·     Lower BCE means less training error",
        2,
    )

    def mean(y):
        return np.convolve(y, np.ones(window) / window, "valid")

    for fw, label, col, ls in [
        ("torch", "PyTorch", ORANGE, "-"),
        ("jittor", "Jittor", BLUE, "--"),
    ]:
        if fw in series:
            y = series[fw]
            a.plot(np.arange(window, len(y) + 1), mean(y), label=label, color=col, ls=ls, lw=1.4)
    a.set_title("Training loss (BCE)", loc="left", color=INK, fontsize=11, weight="bold")
    a.legend(ncol=2, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.26))
    x = np.arange(window, n + 1)
    if len(series) == 2:
        diff = np.abs(series["jittor"][:n] - series["torch"][:n])
        b.plot(x, mean(diff), lw=1.3, color=TEAL)
        b.set_title(
            "Mean absolute difference in BCE on the same batches",
            loc="left",
            color=INK,
            fontsize=11,
            weight="bold",
        )
        b.set_ylim(bottom=0)
    else:
        b.plot(np.arange(1, n + 1), next(iter(series.values())), color=TEAL, lw=0.65)
        b.set_title("Raw batch loss (BCE)", loc="left", color=INK, fontsize=11, weight="bold")
    for axes in [a, b]:
        axes.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axes.margins(x=0.01)
    b.set_xlabel("Optimizer step", labelpad=7, color=MUTED)
    fig.text(
        0.06,
        0.026,
        "Each step sees a different batch. The split between first and remaining objects changes the mix of examples.",
        color=MUTED,
        size=9,
    )
    fig.savefig(folder / "training.png", facecolor="white")
    plt.close(fig)


def validation(folder):
    score = read(folder / "scores.json")
    paired = read(folder / "paired.json")
    with (folder / "val.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    name = "jittor_base"
    values = np.array([int(r[name + "_I"]) / (int(r[name + "_U"]) + 1e-6) for r in rows])
    pair = paired["metrics"][name]
    fig, (a, b) = canvas(
        "DETRIS-B   /   How often does the mask find the right object?",
        f"Jittor   ·   Released weights   ·   RefCOCO validation   ·   {score['images']:,} images   ·   {len(rows):,} expressions",
    )
    counts = np.histogram(values, np.arange(11) / 10)[0]
    a.bar(np.arange(10) * 10 + 5, counts / len(values), width=8.8, color=[MUTED] * 5 + [BLUE] * 5)
    a.set_xticks([0, 20, 40, 60, 80, 100])
    a.set_xlabel("Overlap with the target (IoU, %)", labelpad=7, color=MUTED)
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_title(
        "Share of expressions by overlap", color=INK, weight="bold", size=11, loc="left", pad=12
    )
    n = paired["images"]
    labels = ["Both found", "One found", "Neither"]
    heights = [pair[k] / n for k in ("both_hit", "one_hit", "zero_hit")]
    bars = b.bar(labels, heights, width=0.62, color=[TEAL, "#76a9a7", MUTED])
    b.set_ylim(0, 1)
    b.bar_label(bars, labels=[f"{p:.1%}" for p in heights], padding=4, color=INK, size=10)
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.set_title(
        f"Two targets in each of {n:,} images",
        color=INK,
        weight="bold",
        size=11,
        loc="left",
        pad=12,
    )
    b.set_xlabel("Same category, different descriptions", labelpad=7, color=MUTED)
    fig.text(
        0.06,
        0.024,
        "Found = IoU above 50%. The paired check uses one predetermined pair per eligible image. Both panels use the same model.",
        color=MUTED,
        size=9,
    )
    fig.savefig(folder / "validation.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "results/scale")
    root = p.parse_args().folder
    if (root / "paired.json").exists():
        validation(root)
    training(root)
