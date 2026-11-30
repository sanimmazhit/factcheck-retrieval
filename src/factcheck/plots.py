"""Figures for the paper. Each function draws one figure and saves it to results/figures/."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parents[2] / "results" / "figures"

# Colour-blind-safe categorical colours (blue, orange, aqua) and neutral text colours
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax) -> None:
    """Quiet axes: no top/right border, grey ticks, light horizontal grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _save(fig, filename: str) -> None:
    """Save the figure as a high-resolution PNG in results/figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename, dpi=300, bbox_inches="tight")


def plot_error_attribution(errors: pd.DataFrame, filename: str = "error_attribution.png"):
    """Stacked bars: share of claims that are correct, retrieval errors, verification errors."""
    order = ["correct", "retrieval error", "verification error"]
    share = pd.crosstab(errors["condition"], errors["category"], normalize="index") * 100
    share = share.reindex(index=["bm25", "dense"], columns=order, fill_value=0)

    fig, ax = plt.subplots(figsize=(7, 2.2))
    left = np.zeros(len(share))
    label_colors = ["white", TEXT, TEXT]
    for color, label_color, cat in zip(SERIES, label_colors, order):
        values = share[cat].to_numpy()
        ax.barh(["BM25 pipeline", "Dense pipeline"], values, left=left, height=0.55,
                color=color, edgecolor="white", linewidth=2, label=cat.capitalize())
        for y, (start, v) in enumerate(zip(left, values)):
            if v >= 4:
                ax.text(start + v / 2, y, f"{v:.0f}%", ha="center", va="center",
                        color=label_color, fontsize=9, fontweight="bold")
        left += values

    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of claims with evidence (n = 693)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    _style(ax)
    _save(fig, filename)
    return fig


def plot_negation_effect(stress: pd.DataFrame, filename: str = "negation_effect.png"):
    """Dots with 95% CI whiskers: verification accuracy with vs without negation, per condition."""
    conditions = ["gold", "dense", "bm25"]
    names = ["Gold document", "Dense top-1", "BM25 top-1"]
    groups = [("No negation", SERIES[0]), ("With negation", SERIES[1])]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(conditions))
    for i, (group, color) in enumerate(groups):
        d = stress[stress["group"] == group].set_index("condition").loc[conditions]
        low = d["accuracy"] - d["ci_low"]
        high = d["ci_high"] - d["accuracy"]
        ax.errorbar(x + (i - 0.5) * 0.25, d["accuracy"], yerr=[low, high], fmt="o",
                    color=color, elinewidth=2, capsize=4, markersize=8,
                    label=f"{group} (n = {int(d['n'].iloc[0])})")

    ax.set_xticks(x, names)
    ax.set_ylabel("Verification accuracy")
    ax.set_ylim(0.3, 0.8)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    _style(ax)
    _save(fig, filename)
    return fig


def plot_confusion(cm: pd.DataFrame, filename: str = "confusion_gold.png"):
    """Heatmap of true vs predicted labels, with the count in each cell."""
    order = ["SUPPORT", "CONTRADICT", "NEI"]
    cm = cm.reindex(index=order, columns=order, fill_value=0)
    values = cm.to_numpy()

    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    ax.imshow(values, cmap="Blues")
    for i in range(len(order)):
        for j in range(len(order)):
            color = "white" if values[i, j] > values.max() * 0.6 else TEXT
            ax.text(j, i, values[i, j], ha="center", va="center", color=color, fontsize=11)

    ax.set_xticks(range(len(order)), order)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    _save(fig, filename)
    return fig