"""Reusable plotting style and color palette."""
from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

PALETTE = {
    "world_bank_blue": "#0F6CBD",
    "deep_navy": "#12355B",
    "teal": "#1F9D8B",
    "gold": "#D69E2E",
    "coral": "#E76F51",
    "mist": "#F3F6FA",
    "graphite": "#2D3748",
}


def set_project_style() -> None:
    """Apply a consistent visual language across EDA charts."""

    sns.set_theme(style="whitegrid", palette="deep", font_scale=1.0)
    plt.rcParams.update(
        {
            "axes.facecolor": PALETTE["mist"],
            "figure.facecolor": "white",
            "axes.edgecolor": PALETTE["graphite"],
            "axes.labelcolor": PALETTE["graphite"],
            "text.color": PALETTE["graphite"],
            "xtick.color": PALETTE["graphite"],
            "ytick.color": PALETTE["graphite"],
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
        }
    )
