"""Generate an optional evidence sheet from the compact audit tables."""

from pathlib import Path
import os
import matplotlib
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


def title(x, y, s, sz, **kw):
    fig.text(x, y, s, fontsize=sz, ha="left", va="top", **kw)


def main():
    global \
        aqua, \
        ax, \
        bases, \
        clr, \
        col, \
        ctx, \
        fig, \
        ids, \
        ink, \
        j, \
        lab, \
        labels, \
        limits, \
        line, \
        metrics, \
        muted, \
        name, \
        out, \
        red, \
        t, \
        width, \
        x, \
        y, \
        z
    matplotlib.use("Agg")
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    metrics = pd.read_csv(out / "delta_ledger_2025.csv", index_col=0)
    ids = ["ATH202508260:087", "CIN202509050:080", "NYN202509130:078"]
    t = metrics.loc[ids]
    ink = "#142F43"
    muted = "#4D6374"
    aqua = "#00786D"
    red = "#B9492C"
    line = "#DBE4E7"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig = plt.figure(figsize=(13.2, 8.1), dpi=145, facecolor="white")
    title(
        0.045,
        0.955,
        "SABR     /     HITTER STRATEGY                                  2025     •     CONDITIONAL SCENARIOS",
        10,
        weight="bold",
        color=aqua,
    )
    title(0.045, 0.903, "When does playing for one run help?", 26, weight="bold")
    title(
        0.045,
        0.836,
        "In all three situations, the model gives the hitter a better chance of producing exactly one run.\nFor Pete Alonso, the lost chance of a bigger inning outweighs that gain.",
        13,
        color=muted,
        linespacing=1.5,
    )
    for x, lab in [
        (0.045, "Situation  ·  one out"),
        (0.36, "Chance of exactly one run"),
        (0.7, "Chance of winning"),
    ]:
        title(x, 0.707, lab, 13, weight="bold")
    for y in [0.658, 0.517, 0.376, 0.235]:
        fig.add_artist(
            Line2D([0.045, 0.96], [y, y], transform=fig.transFigure, color=line, lw=0.95, zorder=0)
        )
    labels = [
        ("Lawrence Butler", "Bottom 10, tied 6–6", "Second and third"),
        ("Elly De La Cruz", "Bottom 9, down 5–4", "Bases loaded"),
        ("Pete Alonso", "Bottom 9, down 3–2", "Runner on first"),
    ]
    for y, (name, ctx, bases) in zip([0.626, 0.485, 0.344], labels):
        title(0.045, y, name, 14, weight="bold")
        title(0.045, y - 0.039, ctx + "\n" + bases, 11, color=muted, linespacing=1.3)
    for col, x, width, limits in [
        ("declared_one", 0.36, 0.275, (-0.008, 1.79)),
        ("declared_wp", 0.677, 0.28, (-0.73, 0.73)),
    ]:
        ax = fig.add_axes([x, 0.235, width, 0.423])
        ax.set_facecolor("none")
        ax.axvline(0, color="#93a6aa", lw=1.0)
        for j, z in enumerate(t[col] * 100):
            clr = aqua if z >= 0 else red
            ax.barh(2 - j, z, height=0.245, color=clr)
            ax.text(
                z + (0.03 if z > 0 else -0.03),
                2 - j,
                ("%+.3f" % z).replace("-", "−"),
                va="center",
                ha="left" if z > 0 else "right",
                fontsize=12,
                weight="bold",
                color=clr,
            )
        ax.set_ylim(-0.5, 2.5)
        ax.set_xlim(limits)
        ax.set_axis_off()
    title(
        0.045,
        0.192,
        "Changes are in percentage points. The scoring horizon is the rest of the batting half.",
        11,
        weight="bold",
    )
    title(
        0.045,
        0.139,
        "The modeled change moves 2.0 points of strikeout probability and 0.5 points of home-run probability to the existing\nnon-homer contact mix. The team win estimates use the fitted tree. The three game states are real. The response is hypothetical.",
        10.5,
        color=muted,
        linespacing=1.5,
    )
    title(
        0.045,
        0.05,
        "Source   /   sabr-hitter-strategy  ·  41a6e26      +      contrast audit of all 17,204 starts",
        9,
        color=muted,
    )
    fig.savefig(out / "three_situations.png", dpi=145)
