"""Evidence plots. Photos are loaded only for the private, locally regenerated gallery."""

import csv
import textwrap

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from paths import ASSETS, WORK

BLUE, RED, DARK, MUTE = "#1464a5", "#c44e33", "#112b42", "#52697c"
TEAL = "#008778"
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": DARK,
        "axes.titlecolor": DARK,
        "axes.labelcolor": DARK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "axes.titleweight": "bold",
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.axisbelow": True,
    }
)


def finish(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def curves(dest, size):
    with (dest / f"{size}_loss.csv").open() as f:
        rows = list(csv.DictReader(f))
    steps = np.arange(1, len(rows) + 1)
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(11, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.16},
    )
    top.set_title(f"RefCOCO training at {size} px", loc="left", pad=15, fontsize=16)
    top.plot(
        steps,
        [float(r["torch"]) for r in rows],
        color=BLUE,
        linewidth=2.8,
        marker="o",
        ms=4,
        label="PyTorch",
    )
    top.plot(
        steps,
        [float(r["jittor"]) for r in rows],
        color=RED,
        linestyle="--",
        marker="x",
        linewidth=1.4,
        ms=5,
        label="Jittor",
    )
    top.set_ylabel("Pixel BCE")
    top.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.16), fontsize=10)
    gap = np.array([float(r["abs_gap"]) for r in rows])
    bottom.bar(steps, gap, color=TEAL, width=0.7)
    bottom.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    bottom.set_ylabel("Absolute gap")
    bottom.set_xlabel("Optimizer step")
    bottom.set_xlim(0.25, len(steps) + 0.75)
    bottom.set_xticks([1] + list(range(4, len(steps) + 1, 4)))
    for ax in (top, bottom):
        ax.grid(axis="y", color="#e3ebf0", linewidth=0.8)
        ax.tick_params(length=0, pad=7)
        for i, r in enumerate(rows[1:], 1):
            if r["epoch"] != rows[i - 1]["epoch"]:
                ax.axvline(i + 0.5, color="#a3b6c5", ls=":", lw=1)
    finish(fig, dest / f"{size}_loss.png")


def paired(dest, rows):
    fig, ax = plt.subplots(figsize=(10, 6.6))
    y = np.arange(len(rows) // 2)
    left, right = [np.array([r["jittor_iou"] for r in rows[i::2]]) for i in (0, 1)]
    ax.hlines(y, left, right, color="#b5c9d3", lw=2)
    ax.scatter(left, y, s=64, color=BLUE, label="Query A", zorder=4, edgecolor="white")
    ax.scatter(
        right, y, s=60, color=RED, marker="D", label="Query B", zorder=5, edgecolor="white"
    )
    ax.axvline(0.5, ls="--", lw=1.4, color=MUTE)
    ax.set(
        yticks=y,
        yticklabels=[str(r["image_id"]) for r in rows[::2]],
        xlim=(-0.02, 1.02),
        xticks=np.arange(0, 1.01, 0.1),
        ylabel="COCO image ID",
        xlabel="IoU with the requested instance",
    )
    ax.invert_yaxis()
    ax.set_title("Paired queries at 448 px", loc="left", pad=15, fontsize=16)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", color="#e3ebf0")
    finish(fig, dest / "pairs.png")


def examples(dest, rows, masks, gts, val):
    # Keep all pairs locally. Public figures show evaluation masks only.
    local = WORK / "gallery"
    local.mkdir(exist_ok=True)
    ranking = np.array(
        [min(x["jittor_iou"] for x in rows[i : i + 2]) for i in range(0, len(rows), 2)]
    )
    high, low = int(ranking.argmax()), int(ranking.argmin())
    colors = ["#f0f4f7", "#f6ac44", RED, TEAL]
    legend = [
        Patch(color=colors[k], label=name)
        for k, name in [(3, "Correct foreground"), (1, "Missed"), (2, "Extra")]
    ]
    for pair in range(len(ranking)):
        selected = rows[2 * pair : 2 * pair + 2]
        for public in [True, False] if pair in (high, low) else [False]:
            n = 3 if public else 4
            fig, axes = plt.subplots(2, n, figsize=(n * 3.3, 5.7))
            image_id = selected[0]["image_id"]
            fig.suptitle(
                f"RefCOCO {image_id}    /    448 px, original checkpoint",
                x=0.09,
                ha="left",
                y=1.04,
                fontsize=15,
                weight="bold",
            )
            for j, r in enumerate(selected):
                k = r["key"]
                gt = gts[k].astype(np.uint8)
                ax = axes[j]
                if not public:
                    ax[0].imshow(plt.imread(ASSETS / "images" / val[2 * pair + j]["image"]))
                    ax[0].set_title("COCO image", fontsize=11)
                ax[-3].imshow(
                    gt,
                    cmap=ListedColormap([colors[0], DARK]),
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                )
                ax[-3].set_title("Annotation", fontsize=11)
                ax[0].set_ylabel(
                    "\n".join(textwrap.wrap(r["expression"], 25)),
                    rotation=0,
                    labelpad=14,
                    ha="right",
                    va="center",
                    fontsize=12,
                )
                for a, fw, title in zip(ax[-2:], ("torch", "jittor"), ("PyTorch", "Jittor")):
                    pred = masks[fw + "_" + k].astype(np.uint8)
                    codes = gt + 2 * pred
                    a.imshow(
                        codes,
                        cmap=ListedColormap(colors),
                        interpolation="nearest",
                        vmin=0,
                        vmax=3,
                    )
                    a.set_title(f"{title}    IoU {r[fw + '_iou']:.3f}", fontsize=11)
                for a in ax:
                    a.set(xticks=[], yticks=[])
            fig.legend(
                handles=legend,
                loc="lower center",
                frameon=False,
                ncol=3,
                bbox_to_anchor=(0.5, -0.05),
            )
            fig.subplots_adjust(
                left=0.09, right=0.99, top=0.9, bottom=0.09, wspace=0.08, hspace=0.24
            )
            if public:
                finish(fig, dest / ("best_pair.png" if pair == high else "hard_pair.png"))
            else:
                finish(fig, local / f"{image_id}.png")


def resolution(dest, base):
    # Descriptive example selected AFTER scoring. Show the largest gain at fixed weights.
    small, large = base[224], base[448]
    gains = [b["jittor_iou"] - a["jittor_iou"] for a, b in zip(small[0], large[0])]
    start = int(np.argmax(gains)) // 2 * 2
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.5))
    pair = large[0][start : start + 2]
    fig.suptitle(
        f"Image {pair[0]['image_id']}    /    Same weights, different input size",
        fontsize=15,
        weight="bold",
        x=0.08,
        y=0.99,
        ha="left",
    )
    for j, record in enumerate(pair):
        k = record["key"]
        axes[j, 0].set_title("Annotation")
        axes[j, 0].set_ylabel(
            "\n".join(textwrap.wrap(record["expression"], 21)),
            rotation=0,
            labelpad=12,
            ha="right",
            va="center",
        )
        for col, (arr, color) in enumerate(
            [
                (large[2][k], DARK),
                (small[1]["jittor_" + k], BLUE),
                (large[1]["jittor_" + k], TEAL),
            ]
        ):
            ax = axes[j, col]
            ax.imshow(
                arr,
                cmap=ListedColormap(["#eff4f7", color]),
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
            ax.set(xticks=[], yticks=[])
            if col:
                size = 224 * col
                iou = base[size][0][start + j]["jittor_iou"]
                ax.set_title(f"{size} px   IoU {iou:.3f}")
    fig.subplots_adjust(left=0.08, top=0.89, bottom=0.02, hspace=0.25, wspace=0.05)
    finish(fig, dest / "resolution.png")
