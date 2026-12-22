"""Shared accessible plotting defaults."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#1671a3"
ORANGE = "#c2692d"
TEXT = "#223345"


def configure():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "axes.edgecolor": "#ced5dc",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.hashsalt": "sabr-strategy-v3",
        }
    )


def save(fig, path):
    fig.savefig(
        path.with_suffix(".png"),
        dpi=170,
        bbox_inches="tight",
        metadata={"Software": "sabr-hitter-strategy"},
    )
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
