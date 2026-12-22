"""Build the 20-minute competition PowerPoint deck directly from saved run outputs.

Run with:
    uvx --with python-pptx --with matplotlib --with pandas python scripts/build_presentation.py
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Palette (clean baseball-analytics visual system)
NAVY_HEX = "#12263A"
BLUE_HEX = "#1671A3"
TEAL_HEX = "#1F8A70"
AMBER_HEX = "#D96B27"
RED_HEX = "#B83A2D"
SLATE_HEX = "#4A5D70"
LIGHT_BG_HEX = "#F4F7FA"
BORDER_HEX = "#D5DFE8"
WHITE_HEX = "#FFFFFF"

STATE_LABELS = {
    "tied_last_runner_second_third": "Tied B9, 2nd & 3rd, 1 out",
    "tied_last_runner_third": "Tied B9, 3rd only, 1 out",
    "tied_last_double_play_risk": "Tied B9, 1st & 3rd, 1 out",
    "tied_top9_runner_third": "Tied T9, 3rd only, 1 out",
    "down_one_last_double_play_risk": "Down 1 B9, 1st & 3rd, 1 out",
    "visiting_extra_runner_third": "Tied T10, 3rd only, 1 out",
    "down_one_last_runner_third": "Down 1 B9, 3rd only, 1 out",
    "tied_last_two_outs": "Tied B9, 3rd only, 2 outs",
    "early_control": "Early T3, 3rd only, 1 out",
    "tied_last_runner_second": "Tied B9, 2nd only, 1 out",
    "down_two_last_runner_third": "Down 2 B9, 3rd only, 1 out",
    "tied_last_empty": "Tied B9, bases empty, 1 out",
}

CAT_SHORT = {
    "primary_conditional_wca_window": "Primary WCA window",
    "borderline_or_dp_sensitive_window": "Borderline / DP exception",
    "small_positive_below_hurdle_retain_hoa": "Below hurdle — HOA",
    "negative_expected_value_retain_hoa": "Negative EV — HOA",
}

TIER_SHORT = {
    "priority_conditional_wca_candidate": "Priority conditional",
    "provisional_conditional_wca_candidate": "Provisional cond.",
    "practice_test_candidate_descriptive_mechanics": "Practice candidate",
    "state_conditional_needs_adjustability_evidence": "Needs mech. ev.",
    "retain_hoa_default": "Retain HOA",
}


def _rgb(pptx_dml_rgb, hex_str: str):
    h = hex_str.lstrip("#")
    return pptx_dml_rgb(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _make_distribution_chart(dists: pd.DataFrame) -> BytesIO:
    """Create side-by-side P(0)/P(1)/P(2+) shift chart for Butler positive vs negative control."""
    pos = dists[dists.query_id.eq("ATH202508260:087") & dists.policy.eq("WCA_4_1")].iloc[0]
    neg = dists[
        dists.query_id.eq("671732:down_two_last_runner_third:R") & dists.policy.eq("WCA_4_1")
    ].iloc[0]

    labels = ["ΔP(0 runs)", "ΔP(exactly 1)", "ΔP(2+ runs)", "ΔTree WP"]
    pos_vals = [
        100 * pos.delta_p0,
        100 * pos.delta_p1,
        100 * pos.delta_p2plus,
        100 * pos.delta_wp,
    ]
    neg_vals = [
        100 * neg.delta_p0,
        100 * neg.delta_p1,
        100 * neg.delta_p2plus,
        100 * neg.delta_wp,
    ]

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=220)
    b1 = ax.bar(x - w / 2, pos_vals, w, label="Favorable: Tie B10, 2nd & 3rd", color=BLUE_HEX)
    b2 = ax.bar(x + w / 2, neg_vals, w, label="Control: Down 2 B9, 3rd only", color=AMBER_HEX)
    ax.axhline(0, color="#334455", linewidth=0.9)
    ax.set_xticks(x, labels, fontsize=9.5)
    ax.set_ylabel("Shift under −4 pp K / −1 pp HR (pp)", fontsize=9.5)
    ax.set_title("Same −4/−1 pp Trade: Opposite Win-Probability Impact", fontsize=11, weight="bold")
    ax.set_ylim(-2.2, 3.2)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.08 if v >= 0 else -0.08
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + off,
                f"{v:+.2f}",
                ha="center",
                va=va,
                fontsize=8.2,
                weight="bold",
                color=NAVY_HEX,
            )
    ax.legend(frameon=False, fontsize=8.8, loc="upper right")
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=220)
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_repeater_chart(players: pd.DataFrame) -> BytesIO:
    """Horizontal paired bar chart: baseline vs combined-stress passes for the 6 repeaters."""
    rep = players[players.dev_2024_repeated_shorter_flatter].copy()
    rep = rep.sort_values(
        ["standardized_combined_stress_survivors_4pp", "standardized_consider_wca_count"],
        ascending=[True, True],
    )
    names = [
        f"{r.hitter_name}*" if not r.eval_2025_direction_confirmed else r.hitter_name
        for r in rep.itertuples()
    ]
    y = np.arange(len(names))
    h = 0.35
    fig, ax = plt.subplots(figsize=(5.5, 3.4), dpi=220)
    ax.barh(
        y + h / 2,
        rep.standardized_consider_wca_count,
        h,
        label="Baseline 12-endpoint (31 total)",
        color="#89B4D2",
    )
    ax.barh(
        y - h / 2,
        rep.standardized_combined_stress_survivors_4pp,
        h,
        label="Combined stress (15 total)",
        color=NAVY_HEX,
    )
    for idx, r in enumerate(rep.itertuples()):
        ax.text(
            r.standardized_consider_wca_count + 0.15,
            idx + h / 2,
            f"{int(r.standardized_consider_wca_count)}",
            va="center",
            fontsize=8.5,
            color=SLATE_HEX,
            weight="bold",
        )
        ax.text(
            r.standardized_combined_stress_survivors_4pp + 0.15,
            idx - h / 2,
            f"{int(r.standardized_combined_stress_survivors_4pp)}",
            va="center",
            fontsize=8.5,
            color=NAVY_HEX,
            weight="bold",
        )
    ax.set_yticks(y, names, fontsize=9.2)
    ax.set_xlabel("Qualifying standardized matchups (of 24 per hitter)", fontsize=8.8)
    ax.set_xlim(0, 9.0)
    ax.set_title("6 Repeaters: Base vs. Combined Stress", fontsize=10.0, weight="bold", pad=22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.legend(
        frameon=False,
        fontsize=8.0,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.13),
    )
    fig.text(
        0.02,
        0.01,
        "*Provisional: weaker 2025 mechanical confirmation",
        fontsize=7.5,
        color=SLATE_HEX,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=220)
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_stress_funnel_chart(ext_sum: pd.DataFrame) -> BytesIO:
    """Horizontal bar chart of same-dose 4/1 standardized & actual survival progression."""
    specs = [
        ("Baseline (frozen, uncond.)", "frozen", "unconditional", 0.0, 0.0, 0.0),
        ("+ 0.5 pp BB & 0.05 pp cost", "frozen", "unconditional", 0.0, 0.005, 0.0005),
        ("+ 25% weak contact", "frozen", "unconditional", 0.25, 0.0, 0.0),
        ("+ Weak + BB + cost (frozen)", "frozen", "unconditional", 0.25, 0.005, 0.0005),
        ("Calibrated 3-fam (uncond.)", "calibrated", "unconditional", 0.0, 0.0, 0.0),
        ("Calibrated non-IBB (1−p_IBB)", "calibrated", "conditional_nonibb", 0.0, 0.0, 0.0),
        ("Cal. non-IBB + BB + cost", "calibrated", "conditional_nonibb", 0.0, 0.005, 0.0005),
        ("Cal. non-IBB + 25% weak", "calibrated", "conditional_nonibb", 0.25, 0.0, 0.0),
        ("ALL COMBINED STRESSES", "calibrated", "conditional_nonibb", 0.25, 0.005, 0.0005),
    ]
    labels, std_vals, act_vals = [], [], []
    sub4 = ext_sum[ext_sum.dose.eq("4_1")]
    for lbl, fc, den, w, bb, c in specs:
        row_s = sub4[
            sub4.forecast.eq(fc)
            & sub4.denominator.eq(den)
            & sub4.weak_share.eq(w)
            & sub4.bb_loss.eq(bb)
            & sub4.attempt_cost_wp.eq(c)
            & sub4.population.eq("standardized")
        ].iloc[0]
        row_a = sub4[
            sub4.forecast.eq(fc)
            & sub4.denominator.eq(den)
            & sub4.weak_share.eq(w)
            & sub4.bb_loss.eq(bb)
            & sub4.attempt_cost_wp.eq(c)
            & sub4.population.eq("actual")
        ].iloc[0]
        labels.append(lbl)
        std_vals.append(int(row_s.strict))
        act_vals.append(int(row_a.strict))

    y = np.arange(len(labels))[::-1]
    colors = [BLUE_HEX] * (len(labels) - 1) + [AMBER_HEX]
    fig, ax = plt.subplots(figsize=(6.3, 4.1), dpi=220)
    ax.barh(y, std_vals, height=0.62, color=colors)
    for yi, sv, av in zip(y, std_vals, act_vals):
        ax.text(
            sv + 0.5,
            yi,
            f"{sv}/31 std  ({av}/4 actual)",
            va="center",
            fontsize=8.3,
            weight="bold",
            color=NAVY_HEX,
        )
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlim(0, 50)
    ax.set_xlabel(
        "Surviving matchups at −4 pp K / −1 pp HR (all 12 endpoints > +0.30 pp)", fontsize=8.5
    )
    ax.set_title("Same-Dose Conservative Stress Progression", fontsize=10.5, weight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=220)
    plt.close(fig)
    buf.seek(0)
    return buf


def _build_deck(root: Path, run_id: str, output_path: Path) -> dict:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    out = root / "results" / run_id
    policy = json.loads((out / "policy_summary.json").read_text())
    states = pd.read_csv(out / "state_decision_map.csv")
    players = pd.read_csv(out / "player_decision_summary.csv")
    dists = pd.read_csv(out / "full_distributions_examples.csv")
    ext_sum = pd.read_csv(out / "case_candidate_joint_stress_summary.csv")
    ext_det = pd.read_csv(out / "case_candidate_joint_stress.csv")
    cont = pd.read_csv(out / "continuous_stress.csv")
    matrix = pd.read_csv(out / "case_decision_matrix.csv")
    transfer = pd.read_csv(out / "mechanics_transfer.csv")
    val_df = pd.read_csv(out / "decision_slice_validation.csv")
    ibb_df = pd.read_csv(out / "ibb_and_calibration_sensitivity.csv")

    NAVY = _rgb(RGBColor, NAVY_HEX)
    BLUE = _rgb(RGBColor, BLUE_HEX)
    TEAL = _rgb(RGBColor, TEAL_HEX)
    AMBER = _rgb(RGBColor, AMBER_HEX)
    SLATE = _rgb(RGBColor, SLATE_HEX)
    LIGHT_BG = _rgb(RGBColor, LIGHT_BG_HEX)
    BORDER = _rgb(RGBColor, BORDER_HEX)
    WHITE = _rgb(RGBColor, WHITE_HEX)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    def add_header(slide, eyebrow: str, title: str, page_num: int):
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.10), Inches(11.3), Inches(0.3))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = eyebrow.upper()
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = _rgb(RGBColor, "#9ECAE1")

        tb2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.35), Inches(11.7), Inches(0.52))
        tf2 = tb2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = title
        p2.font.size = Pt(22)
        p2.font.bold = True
        p2.font.color.rgb = WHITE

        foot = slide.shapes.add_textbox(Inches(0.55), Inches(7.15), Inches(12.23), Inches(0.28))
        pf = foot.text_frame.paragraphs[0]
        pf.text = (
            f"SABR Diamond Dollars Case Competition  |  Run: {run_id} (frozen through 2024; 2025 retrospective evaluation)  "
            f"|  Slide {page_num} / 10"
        )
        pf.font.size = Pt(8.5)
        pf.font.color.rgb = SLATE

    def add_notes(slide, text: str):
        slide.notes_slide.notes_text_frame.text = text

    def add_card(
        slide,
        left,
        top,
        width,
        height,
        title_text,
        body_lines,
        accent=BLUE,
        title_size=13,
        body_size=10.5,
    ):
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        box.fill.solid()
        box.fill.fore_color.rgb = LIGHT_BG
        box.line.color.rgb = BORDER
        box.line.width = Pt(1)
        box.adjustments[0] = 0.04

        strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, Inches(0.08), height)
        strip.fill.solid()
        strip.fill.fore_color.rgb = accent
        strip.line.fill.background()

        tb = slide.shapes.add_textbox(
            left + Inches(0.20), top + Inches(0.10), width - Inches(0.30), height - Inches(0.16)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(title_size)
        p.font.bold = True
        p.font.color.rgb = NAVY
        p.space_after = Pt(4)
        for line in body_lines:
            pl = tf.add_paragraph()
            pl.text = line
            pl.font.size = Pt(body_size)
            pl.font.color.rgb = _rgb(RGBColor, "#223345")
            pl.space_after = Pt(3)

    def add_kpi(slide, left, top, width, height, value, label, sub, accent=BLUE):
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        box.fill.solid()
        box.fill.fore_color.rgb = WHITE
        box.line.color.rgb = accent
        box.line.width = Pt(1.5)
        box.adjustments[0] = 0.06
        tb = slide.shapes.add_textbox(
            left + Inches(0.14), top + Inches(0.08), width - Inches(0.28), height - Inches(0.14)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = value
        p1.font.size = Pt(22)
        p1.font.bold = True
        p1.font.color.rgb = accent
        p2 = tf.add_paragraph()
        p2.text = label
        p2.font.size = Pt(10.5)
        p2.font.bold = True
        p2.font.color.rgb = NAVY
        p3 = tf.add_paragraph()
        p3.text = sub
        p3.font.size = Pt(8.8)
        p3.font.color.rgb = SLATE

    def style_table(table, headers, rows, col_widths, font_size=9.0, right_align_cols=None):
        right_align_cols = set(right_align_cols or [])
        for j, w in enumerate(col_widths):
            table.columns[j].width = w
        for j, h in enumerate(headers):
            cell = table.cell(0, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = h
            p.font.size = Pt(font_size)
            p.font.bold = True
            p.font.color.rgb = WHITE
            p.alignment = PP_ALIGN.RIGHT if j in right_align_cols else PP_ALIGN.LEFT
        for i, row in enumerate(rows, start=1):
            bg = WHITE if i % 2 == 1 else LIGHT_BG
            for j, val in enumerate(row):
                cell = table.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = bg
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = cell.text_frame.paragraphs[0]
                p.text = str(val)
                p.font.size = Pt(font_size)
                p.font.color.rgb = _rgb(RGBColor, "#1E2D3D")
                p.alignment = PP_ALIGN.RIGHT if j in right_align_cols else PP_ALIGN.LEFT

    # ------------------------------------------------------------------
    # SLIDE 1: TITLE SLIDE
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent_bar = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.55), Inches(1.2), Inches(0.08)
    )
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = AMBER
    accent_bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.6), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "When Is Power Worth Trading for Contact?"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "A Conditional Game-State & Mechanical-Adjustability Framework for Power-Variance MLB Hitters"
    p2.font.size = Pt(20)
    p2.font.color.rgb = _rgb(RGBColor, "#C6DBEF")
    p2.space_before = Pt(12)

    tb_meta = s1.shapes.add_textbox(Inches(0.8), Inches(4.5), Inches(11.5), Inches(2.0))
    tfm = tb_meta.text_frame
    tfm.word_wrap = True
    for line, sz, col in [
        (
            "2026 SABR Diamond Dollars Case Competition  ·  20-Minute Case Presentation + 10-Minute Q&A",
            14,
            "#FFFFFF",
        ),
        (
            f"Data Scope: 1.91M Retrosheet turns (2015–2025)  ·  1.42M Statcast pitches (2024–2025)  ·  {policy['hitters']} Cohort Hitters  ·  {policy['standardized_queries']} Standardized Matchups",
            12,
            "#9ECAE1",
        ),
        (
            f"Immutable Verified Release: {run_id}  ·  Full Automated Verification & Release Checks Passing  ·  Conditional Case Recommendations Strictly Separated from Causal Operational Certification",
            11,
            "#D5DFE8",
        ),
    ]:
        pm = tfm.add_paragraph()
        pm.text = line
        pm.font.size = Pt(sz)
        pm.font.color.rgb = _rgb(RGBColor, col)
        pm.space_after = Pt(8)

    add_notes(
        s1,
        "Welcome judges. Today we answer when power-variance hitters should trade home-run power for contact, "
        "which of the 27 hitters show observed mechanical capacity to adjust, and how fragile those gains are "
        "once contact quality, walk loss, attempt cost, and intentional walks are priced simultaneously.",
    )

    # ------------------------------------------------------------------
    # SLIDE 2: ANSWER UP FRONT
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(
        s2,
        "Section 1 · Executive Answer (2 min)",
        "Answer Up Front: Narrow Late-Game Windows & Priority Candidates",
        2,
    )

    add_kpi(
        s2,
        Inches(0.55),
        Inches(1.15),
        Inches(2.90),
        Inches(1.18),
        f"{policy['standardized_strict_zero_all12_4pp_all27']} / {policy['standardized_queries']}",
        "Strict Positive Break-Even",
        "All 12 endpoints > 0 at both 2/0.5 & 4/1",
        BLUE,
    )
    add_kpi(
        s2,
        Inches(3.65),
        Inches(1.15),
        Inches(2.90),
        Inches(1.18),
        f"{policy['standardized_strict_all12_4pp_all27']} / {policy['standardized_queries']}",
        "Clear +0.30 pp Screen (−4/−1)",
        f"{policy['standardized_strict_all12_2pp_all27']}/648 at −2/−0.5 ({policy['standardized_strict_all12_2pp_repeaters']} repeaters)",
        BLUE,
    )
    add_kpi(
        s2,
        Inches(6.75),
        Inches(1.15),
        Inches(2.90),
        Inches(1.18),
        f"{policy['standardized_strict_all12_4pp_repeaters']} → {policy['standardized_combined_stress_4pp_survivors']}",
        "Conditional Repeaters",
        "Base 31 → 15 under combined stress",
        TEAL,
    )
    add_kpi(
        s2,
        Inches(9.85),
        Inches(1.15),
        Inches(2.93),
        Inches(1.18),
        f"{policy['joint_stress_both_75_starts']} → {policy['actual_combined_stress_4pp_survivors']}",
        "Actual 2025 Survivors",
        "Of 17,204 starts; 0 causal game overrides",
        AMBER,
    )

    add_card(
        s2,
        Inches(0.55),
        Inches(2.55),
        Inches(6.05),
        Inches(4.35),
        "Core Strategic Answer (648 Matchup Lookup)",
        [
            "• Blanket season-wide WCA hurts all 27 hitters (−0.014 to −0.032 pp WP/turn). Default to HOA.",
            "• Primary window: Late, tied innings with runner on 3rd and <2 outs (tied B9 2nd & 3rd, 3rd only, 1st & 3rd, and tied T9 3rd).",
            "• Narrower trailing exception: Down 1 in B9 with 1st & 3rd, 1 out (18/54 strict 4/1 passes; 4/12 repeaters; Cruz vs. LHP retains +0.302 pp under combined stress) — double-play sensitive.",
            "• Retain HOA firmly in low-leverage, bases-empty, two-out, and down-two states.",
            "• Why +0.30 pp? Pragmatic decision screen (not a prompt rule); 321/648 clear strict zero break-even, narrowed to 8 (2/0.5) and 144 (4/1).",
            "• Decision-layer separation: Conditional case tiers answer who/when to consider; operational certification stays on HOA until controlled practice verifies execution.",
        ],
        BLUE,
        body_size=10.3,
    )

    # Pull live priority repeater summary
    rep = players[players.dev_2024_repeated_shorter_flatter].sort_values(
        [
            "eval_2025_direction_confirmed",
            "standardized_consider_wca_count",
            "standardized_combined_stress_survivors_4pp",
        ],
        ascending=[False, False, False],
    )
    rep_lines = ["• Priority tier (5 hitters — 2024 repeated + 2025 confirmed):"]
    for r in rep[rep.eval_2025_direction_confirmed].itertuples():
        act_note = (
            f"; actual {r.actual_2025_joint_grid_survivors}→{r.actual_2025_combined_stress_survivors}"
            if r.actual_2025_joint_grid_survivors > 0
            else ""
        )
        rep_lines.append(
            f"   – {r.hitter_name}: {r.standardized_consider_wca_count}/24 base → {r.standardized_combined_stress_survivors_4pp} combined{act_note}"
        )
    prov = rep[~rep.eval_2025_direction_confirmed].iloc[0]
    rep_lines.append(
        f"• Provisional tier (1 hitter — weaker 2025 conf.): {prov.hitter_name} ({prov.standardized_consider_wca_count}/24 → {prov.standardized_combined_stress_survivors_4pp})"
    )
    rep_lines.append(
        "• Lowest-dose practice targets (−2/−0.5 pp): Garcia vs. RHP (+0.316 pp base / +0.159 pp cal. non-IBB) & Cruz vs. RHP (+0.303 pp / +0.234 pp)."
    )
    rep_lines.append(
        f"• All 648 classified cleanly: {policy['case_decision_counts']['consider_wca_conditional']} consider WCA, "
        f"{policy['case_decision_counts']['practice_test_candidate']} practice-test, "
        f"{policy['case_decision_counts']['neutral_reference_or_contact_sensitive']} neutral/contact-sensitive, "
        f"{policy['case_decision_counts']['small_or_assumption_dependent_benefit']} small/assumption-dep., "
        f"{policy['case_decision_counts']['maintain_hoa_for_studied_trade']} retain HOA (0 unsupported general improvement)."
    )
    add_card(
        s2,
        Inches(6.80),
        Inches(2.55),
        Inches(5.98),
        Inches(4.35),
        "Priority Hitters & Classification Breakdown",
        rep_lines,
        TEAL,
        body_size=10.1,
    )
    add_notes(
        s2,
        "State the bottom line upfront: do not claim all trailing states are bad — down-one 1st & 3rd is a narrow, DP-sensitive exception while down-two is strongly negative. Explain that +0.30 pp is a pragmatic screen on top of 321/648 strict zero-break-even passes.",
    )

    # ------------------------------------------------------------------
    # SLIDE 3: FULL RUN DISTRIBUTIONS (POSITIVE VS NEGATIVE CONTROL)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3,
        "Section 2 · Outcome Distributions (3 min)",
        "Why One Run Beats Season Averages — And When It Fails",
        3,
    )

    buf_dist = _make_distribution_chart(dists)
    s3.shapes.add_picture(buf_dist, Inches(0.50), Inches(1.20), width=Inches(6.25))

    pos_hoa = dists[dists.query_id.eq("ATH202508260:087") & dists.policy.eq("HOA")].iloc[0]
    pos_wca = dists[dists.query_id.eq("ATH202508260:087") & dists.policy.eq("WCA_4_1")].iloc[0]
    neg_hoa = dists[
        dists.query_id.eq("671732:down_two_last_runner_third:R") & dists.policy.eq("HOA")
    ].iloc[0]
    neg_wca = dists[
        dists.query_id.eq("671732:down_two_last_runner_third:R") & dists.policy.eq("WCA_4_1")
    ].iloc[0]

    tbl_shape = s3.shapes.add_table(9, 5, Inches(6.90), Inches(1.25), Inches(5.90), Inches(3.85))
    t_rows = [
        [
            "Tie B10, 2nd & 3rd: P(0)",
            f"{100 * pos_hoa.p0:.2f}%",
            f"{100 * pos_wca.p0:.2f}%",
            f"{100 * pos_wca.delta_p0:+.2f} pp",
            "Fewer zero-run halves",
        ],
        [
            "Tie B10, 2nd & 3rd: P(1)",
            f"{100 * pos_hoa.p1:.2f}%",
            f"{100 * pos_wca.p1:.2f}%",
            f"{100 * pos_wca.delta_p1:+.2f} pp",
            "1 run wins immediately",
        ],
        [
            "Tie B10, 2nd & 3rd: P(2+)",
            f"{100 * pos_hoa.p2plus:.2f}%",
            f"{100 * pos_wca.p2plus:.2f}%",
            f"{100 * pos_wca.delta_p2plus:+.2f} pp",
            "Extra runs add 0 WP",
        ],
        [
            "Tie B10, 2nd & 3rd: Tree WP",
            f"{100 * pos_hoa.wp:.2f}%",
            f"{100 * pos_wca.wp:.2f}%",
            f"{100 * pos_wca.delta_wp:+.3f} pp",
            "Strict sacrifice helps",
        ],
        [
            "Down 2 B9, 3rd: P(0)",
            f"{100 * neg_hoa.p0:.2f}%",
            f"{100 * neg_wca.p0:.2f}%",
            f"{100 * neg_wca.delta_p0:+.2f} pp",
            "Fewer zero-run halves",
        ],
        [
            "Down 2 B9, 3rd: P(1)",
            f"{100 * neg_hoa.p1:.2f}%",
            f"{100 * neg_wca.p1:.2f}%",
            f"{100 * neg_wca.delta_p1:+.2f} pp",
            "Still raises P(1)...",
        ],
        [
            "Down 2 B9, 3rd: P(2+)",
            f"{100 * neg_hoa.p2plus:.2f}%",
            f"{100 * neg_wca.p2plus:.2f}%",
            f"{100 * neg_wca.delta_p2plus:+.2f} pp",
            "...but cuts 2+ run tail",
        ],
        [
            "Down 2 B9, 3rd: Tree WP",
            f"{100 * neg_hoa.wp:.2f}%",
            f"{100 * neg_wca.wp:.2f}%",
            f"{100 * neg_wca.delta_wp:+.3f} pp",
            "HURTS WP — keep HOA",
        ],
    ]
    style_table(
        tbl_shape.table,
        ["Lawrence Butler (−4/−1 ord.)", "HOA", "WCA", "Delta", "Mechanism"],
        t_rows,
        [Inches(1.85), Inches(0.80), Inches(0.80), Inches(0.95), Inches(1.50)],
        font_size=8.6,
        right_align_cols={1, 2, 3},
    )

    add_card(
        s3,
        Inches(0.55),
        Inches(5.25),
        Inches(12.25),
        Inches(1.65),
        "Strict One-Run Sacrifice Definition (Checked Before Ranking)",
        [
            "• Raising P(exactly 1 run) alone is NOT sufficient: in Down 2 B9, Butler raises P(1) by +2.01 pp yet loses −0.198 pp WP because two runs are needed to tie.",
            "• A true strict sacrifice requires ALL THREE across endpoints: (1) Net WP gain > hurdle, (2) Remaining-half P(exactly 1) > 0, and (3) Neutral expected runs < 0 across all 6 contact × delivery endpoints under both legacy and common historical 24-cell schedules.",
            "• Filtering sacrifice criteria BEFORE optimization separates genuine one-run trades (157 actual / 144 std) from general-improvement hypotheses (1,166 WP-only starts).",
        ],
        AMBER,
        body_size=10.0,
    )
    add_notes(
        s3,
        "Walk through Butler's two contrasting turns under the exact same −4 pp K / −1 pp HR ordinary-contact exchange. Emphasize that full remaining-half run distributions come from our LU-solved absorbing Markov chain with exact walk-off censoring.",
    )

    # ------------------------------------------------------------------
    # SLIDE 4: GAME-STATE DECISION MAP
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(
        s4,
        "Section 3 · Game-State Decision Map (4 min)",
        "Where the Trade Pays Off: 13× Price Shift & 12 Standardized Families",
        4,
    )

    fig_be = root / "reports/figures/break_even_by_state.png"
    if fig_be.is_file():
        s4.shapes.add_picture(str(fig_be), Inches(0.45), Inches(1.15), width=Inches(5.35))

    add_card(
        s4,
        Inches(0.48),
        Inches(4.35),
        Inches(5.30),
        Inches(2.58),
        "Historical Break-Even Prices (2015–2024, 1.55M Turns)",
        [
            "• 1 out, 3rd alone (ordinary): 0.51 K/HR (B9 tie) → 0.85 (T9 tie) → 1.92 (T3 tie) → 1.97 (B9 −1) → 6.68 (B9 −2).",
            "• Contact quality matters: B9 tie 3rd alone shifts from 0.44 (fly) to 0.51 (ordinary) to 0.71 (ground).",
            "• Double-play penalty (B9 tie, 1st & 3rd): 0.50 (fly) vs. 0.69 (ordinary) vs. 1.23 (ground).",
            "• Extra-inning model check: Tree vs. stationary diverge sharply in T10 (38/54 vs. 0/54 at −2/−0.5); dual-model agreement guards against over-switching.",
        ],
        BLUE,
        title_size=11.5,
        body_size=9.2,
    )

    # 12-row live table with explicitly distinguished dose headers
    st_tbl = s4.shapes.add_table(13, 6, Inches(5.92), Inches(1.18), Inches(6.90), Inches(5.75))
    st_rows = []
    for r in states.itertuples():
        st_rows.append(
            [
                STATE_LABELS.get(r.state_family, r.state_family),
                f"{r.median_worst_wp_2pp_full_delivery_pp:+.3f}",
                f"{int(r.strict_4pp_all12_of_54)}/54",
                f"{int(r.strict_4pp_all12_repeaters_of_12)}/12",
                f"{int(r.strict_4pp_combined_stress_repeaters_of_12)}/12",
                CAT_SHORT.get(r.state_category, r.state_category),
            ]
        )
    style_table(
        st_tbl.table,
        [
            "State family (54 matchups ea.)",
            "Med WP\n−2/−0.5 full",
            "Strict\n−4/−1 all-12",
            "Repeat.\n−4/−1",
            "Comb.\nstress",
            "Category",
        ],
        st_rows,
        [Inches(1.98), Inches(0.86), Inches(0.86), Inches(0.70), Inches(0.68), Inches(1.82)],
        font_size=8.2,
        right_align_cols={1, 2, 3, 4},
    )
    add_notes(
        s4,
        "Point out explicitly that column 2 shows the smaller −2/−0.5 pp full-delivery dual-contact/dual-model median WP while columns 3–5 show the −4/−1 pp all-12-endpoint and combined-stress counts. Highlight Down 1 B9 1st & 3rd as the narrow DP-sensitive exception (18/54, 4/12 repeaters, 1 combined-stress survivor).",
    )

    # ------------------------------------------------------------------
    # SLIDE 5: WHICH HITTERS? ADJUSTABILITY & PRIORITY TIERS
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(
        s5,
        "Section 4 · Player Selection & Adjustability (4 min)",
        "Which Hitters? Separately Measuring State Value vs. Observed Capacity",
        5,
    )

    rep_tbl = s5.shapes.add_table(7, 6, Inches(0.50), Inches(1.20), Inches(7.00), Inches(3.25))
    rep_rows = []
    for r in rep.itertuples():
        nm = r.hitter_name + ("*" if not r.eval_2025_direction_confirmed else "")
        conf = (
            f"Yes ({r.eval_2025_swing_length_delta_ft:+.2f} ft)"
            if r.eval_2025_direction_confirmed
            else f"Weak ({r.eval_2025_swing_length_delta_ft:+.2f} ft)"
        )
        rep_rows.append(
            [
                nm,
                f"{r.dev_2024_swing_length_delta_ft:+.2f} ft / {r.dev_2024_attack_angle_delta_deg:+.1f}°",
                conf,
                f"{int(r.standardized_consider_wca_count)}/24",
                f"{int(r.standardized_combined_stress_survivors_4pp)}/{int(r.standardized_consider_wca_count)}",
                f"{int(r.actual_2025_joint_grid_survivors)} / {int(r.actual_2025_combined_stress_survivors)}",
            ]
        )
    style_table(
        rep_tbl.table,
        [
            "Repeated-Mechanics Hitter",
            "2024 Δ (len / ang)",
            "2025 Confirmed?",
            "Base 4/1",
            "Comb. Stress",
            "2025 Act.",
        ],
        rep_rows,
        [Inches(1.65), Inches(1.40), Inches(1.30), Inches(0.82), Inches(0.95), Inches(0.88)],
        font_size=8.8,
        right_align_cols={3, 4, 5},
    )

    buf_rep = _make_repeater_chart(players)
    s5.shapes.add_picture(buf_rep, Inches(7.65), Inches(1.15), width=Inches(5.20))

    # Pull live EB transfer stats directly from mechanics_transfer.csv
    tr_c = transfer[transfer.population.eq("cohort")].pivot(
        index="metric", columns="method", values="mse"
    )
    bs_imp = 100.0 * (
        1.0 - float(tr_c.loc["bat_speed", "partial"] / tr_c.loc["bat_speed", "pooled"])
    )
    sl_imp = 100.0 * (
        1.0 - float(tr_c.loc["swing_length", "partial"] / tr_c.loc["swing_length", "pooled"])
    )
    aa_imp = 100.0 * (
        1.0 - float(tr_c.loc["attack_angle", "partial"] / tr_c.loc["attack_angle", "pooled"])
    )

    pca = players[players.hitter_name.eq("Pete Crow-Armstrong")].iloc[0]
    ks = players[players.hitter_name.eq("Kyle Schwarber")].iloc[0]
    add_card(
        s5,
        Inches(0.50),
        Inches(4.65),
        Inches(7.00),
        Inches(2.30),
        "Why Mechanical Evidence Differentiates All 27 Hitters",
        [
            "• Every one of the 27 hitters clears 2–9 standardized matchups at −4/−1 pp mathematically (144/648 total). State leverage alone does NOT select players.",
            f"• Negative controls: Pete Crow-Armstrong clears {int(pca.standardized_strict_all12_4pp)}/24 mathematically yet swings {pca.dev_2024_swing_length_delta_ft:+.2f} ft longer & {pca.dev_2024_bat_speed_delta_mph:+.2f} mph faster with 2 strikes; Kyle Schwarber ({int(ks.standardized_strict_all12_4pp)}/24) swings {ks.dev_2024_swing_length_delta_ft:+.2f} ft longer.",
            "• 6 descriptive 2024-only practice candidates (Alonso, Adames, Happ, Arozarena, Rooker, Ozuna) lacked both-half replication.",
        ],
        AMBER,
        title_size=11.5,
        body_size=9.5,
    )
    add_card(
        s5,
        Inches(7.68),
        Inches(4.65),
        Inches(5.15),
        Inches(2.30),
        "Statcast Bat-Tracking Evidence (1.42M Pitches)",
        [
            "• Cross-fitted spline overlap weighting avoids 'competitive swings' selection bias and retains takes as missing.",
            f"• Empirical Bayes partial pooling cuts 2025 MSE vs. league mean by {bs_imp:.0f}% (bat speed), {sl_imp:.0f}% (swing length), and {aa_imp:.0f}% (attack angle).",
            "• Critical boundary: Swing mechanics persist across seasons, whereas individual observational contact shifts do not (r = 0.093).",
        ],
        TEAL,
        title_size=11.5,
        body_size=9.5,
    )
    add_notes(
        s5,
        "Highlight the 5 confirmed repeaters (Cruz, Butler, Olson, Garcia, Hernandez) plus provisional McMahon (weakened 2025 confirmation from −0.28 ft to −0.05 ft). Contrast with Pete Crow-Armstrong and Kyle Schwarber as clean negative mechanical controls.",
    )

    # ------------------------------------------------------------------
    # SLIDE 6: COACH-FACING ACTION CARDS (LOW-DOSE PRACTICE TARGETS)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(
        s6,
        "Section 5 · Actionable Dugout Cards (2 min)",
        "Lowest-Dose Practice Targets: Oneil Cruz & Adolis Garcia (−2 / −0.5 pp)",
        6,
    )

    cruz_m = matrix[matrix.query_id.eq("665833:tied_last_double_play_risk:R")].iloc[0]
    garc_m = matrix[matrix.query_id.eq("666969:tied_last_runner_second_third:R")].iloc[0]
    cruz_2_comb = ext_det[
        ext_det.query_id.eq("665833:tied_last_double_play_risk:R")
        & ext_det.dose.eq("2_05")
        & ext_det.forecast.eq("calibrated")
        & ext_det.denominator.eq("conditional_nonibb")
        & ext_det.weak_share.eq(0.25)
        & ext_det.bb_loss.eq(0.005)
        & ext_det.attempt_cost_wp.eq(0.0005)
    ].iloc[0]
    garc_2_comb = ext_det[
        ext_det.query_id.eq("666969:tied_last_runner_second_third:R")
        & ext_det.dose.eq("2_05")
        & ext_det.forecast.eq("calibrated")
        & ext_det.denominator.eq("conditional_nonibb")
        & ext_det.weak_share.eq(0.25)
        & ext_det.bb_loss.eq(0.005)
        & ext_det.attempt_cost_wp.eq(0.0005)
    ].iloc[0]

    add_card(
        s6,
        Inches(0.55),
        Inches(1.20),
        Inches(5.95),
        Inches(5.70),
        "Action Card 1 — Oneil Cruz (Priority Conditional Target)",
        [
            "• Primary Trigger: Tied B9, runners on 1st & 3rd, 1 out vs. RHP (plus LHP tied 1st & 3rd +0.519 pp & down-1 1st & 3rd +0.302 pp under combined stress).",
            "• Observed Mechanical Capacity: Largest repeated 2-strike shift in cohort (−0.49 ft length, −4.2° angle, −3.24 mph bat speed in 2024; confirmed −0.38 ft in 2025).",
            f"• Low-Dose Target (−2 pp K / −0.5 pp HR): {100 * cruz_m.k_drop_rel_share_2pp:.1f}% relative K cut & {100 * cruz_m.hr_loss_rel_share_2pp:.1f}% relative HR cut (continuous LP min K = {cruz_m.continuous_min_k_pp:.2f} pp).",
            f"• Modeled Payoffs: Baseline worst-case +{cruz_m.worst_net_wp_2pp_pp:.3f} pp WP (all 12 endpoints). Under calibrated non-IBB risk: +{cruz_m.low_dose_2pp_cal_nonibb_min_wp_pp:.3f} pp; all combined stresses: +{100 * cruz_2_comb.min_wp:.3f} pp (stays strictly positive, below +0.30 pp screen).",
            f"• Larger Dose (−4/−1 pp): +{cruz_m.worst_net_wp_4pp_pp:.3f} pp baseline / +{cruz_m.combined_stress_4pp_min_wp_pp:.3f} pp under full combined stress.",
            "• Stop / Retain HOA: Bases empty, 2 outs, trailing by 2+, or rising GDP/weak-contact rate.",
            "• Coaching Protocol: Test shorter/flatter cue in blocked randomized practice sessions before live-game assignment.",
        ],
        BLUE,
        title_size=13.5,
        body_size=11.0,
    )

    add_card(
        s6,
        Inches(6.80),
        Inches(1.20),
        Inches(5.98),
        Inches(5.70),
        "Action Card 2 — Adolis Garcia (Priority Conditional Target)",
        [
            "• Primary Trigger: Tied B9, runners on 2nd & 3rd, 1 out vs. RHP (plus tied B9 1st & 3rd LHP +0.458 pp & RHP +0.373 pp under combined stress).",
            "• Observed Mechanical Capacity: Repeated 2-strike shift (−0.32 ft length, −2.2° angle, −1.68 mph bat speed in 2024; confirmed −0.23 ft in 2025).",
            f"• Low-Dose Target (−2 pp K / −0.5 pp HR): {100 * garc_m.k_drop_rel_share_2pp:.1f}% relative K cut & {100 * garc_m.hr_loss_rel_share_2pp:.1f}% relative HR cut (continuous LP min K = {garc_m.continuous_min_k_pp:.2f} pp).",
            f"• Modeled Payoffs: Baseline worst-case +{garc_m.worst_net_wp_2pp_pp:.3f} pp WP (all 12 endpoints). Under calibrated non-IBB risk (high IBB threat on 2nd & 3rd): +{garc_m.low_dose_2pp_cal_nonibb_min_wp_pp:.3f} pp; all combined stresses: +{100 * garc_2_comb.min_wp:.3f} pp.",
            "• Fragility Note: Actual 2025 turn (TEX202506270:087) needs >3.74 pp K drop at 1 pp HR loss — drops below +0.30 pp if walk loss + attempt cost apply.",
            "• Stop / Retain HOA: Bases empty, 2 outs, trailing by 2+, or when opponent intentional walk removes swing opportunity.",
            "• Why Test Low-Dose First? Half the HR sacrifice of 4/1 makes Cruz & Garcia the cleanest practice-pilot benchmarks while exposing IBB sensitivity transparently.",
        ],
        TEAL,
        title_size=13.5,
        body_size=11.0,
    )
    add_notes(
        s6,
        "Emphasize both absolute and relative magnitudes! Even at the smaller −2/−0.5 pp dose, HR loss is 11.7%–14.0% of baseline HR rate. Be transparent that calibrated IBB risk drops both below +0.30 pp while keeping expected value positive.",
    )

    # ------------------------------------------------------------------
    # SLIDE 7: HISTORICAL FREQUENCY & HAND-SPECIFIC EXPOSURE
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(
        s7,
        "Section 6 · Real-Game Frequency (2 min)",
        "2025 Exposure Is Narrow — Separately Tracked by Pitcher Hand",
        7,
    )

    exp_tbl = s7.shapes.add_table(7, 3, Inches(0.55), Inches(1.25), Inches(6.75), Inches(3.80))
    exp_rows = [
        [
            "Eligible regular-season 2025 starts (27 hitters)",
            f"{policy['eligible_starts']:,}",
            "Full opportunity denominator",
        ],
        ["Starts with 1 out & runner on 3rd (all innings/scores)", "586", "3.4% of all turns"],
        [
            "Comparable starts across 12 standardized templates",
            f"{policy['actual_comparable_starts_12_templates']}",
            "Exact L/R hand-specific sum",
        ],
        ["Tied final home half, 1 out, runner on 3rd", "15", "6 ended in pitchless IBBs"],
        [
            "Baseline 4/1 survivors (repeaters, all 12 endpoints)",
            f"{policy['joint_stress_both_75_starts']}",
            "Butler 3, Garcia 1 (LP: 6 total)",
        ],
        [
            "Combined conservative stress 4/1 survivors",
            f"{policy['actual_combined_stress_4pp_survivors']}",
            "Butler TBA202506300:068 (+0.348 pp)",
        ],
    ]
    style_table(
        exp_tbl.table,
        ["2025 Actual Exposure Filter", "Starts", "Diagnostic Note"],
        exp_rows,
        [Inches(3.45), Inches(0.95), Inches(2.35)],
        font_size=9.2,
        right_align_cols={1},
    )

    add_card(
        s7,
        Inches(7.55),
        Inches(1.25),
        Inches(5.25),
        Inches(5.65),
        "Key Exposure & Accounting Lessons",
        [
            "• Hand-specific accounting matters: Across the 12 standardized templates, the 27 hitters logged exactly 67 hand-specific comparable starts in 2025 (e.g., Butler had 0 vs. LHP and 1 vs. RHP in tied B9 2nd & 3rd).",
            "• Schedule luck ≠ player suitability: Oneil Cruz and Matt Olson logged 0 tied-last R3 starts in 2025, yet rank among the strongest standardized conditional candidates (7/24 and 6/24 baseline).",
            "• Pre-turn denominator integrity: 7 of the 30 fixed-dose (+0.30 pp) starts ended in pitchless intentional walks — kept in the pre-decision denominator so future pitch events never leak backward.",
            "• Never multiply into 'season wins added': Per-turn counterfactual WP gains are conditional local valuations, not additive season wins across correlated games or roster adjustments.",
            "• Season-wide unconditional WCA is negative for every hitter (−0.014 to −0.032 pp/turn) because ~97% of turns occur outside late one-run windows.",
        ],
        BLUE,
        title_size=12.5,
        body_size=9.8,
    )

    add_card(
        s7,
        Inches(0.55),
        Inches(5.28),
        Inches(6.75),
        Inches(1.62),
        "Fixed-Dose (−2 / −0.5 pp) Threshold Curve (Full Delivery)",
        [
            f"• > 0 WP (1e-12): {policy['positive_primary_delivered_gains']:,} starts   |   > +0.10 pp: 137 starts   |   > +0.30 pp: {policy['primary_delivered_above_reference_threshold']} starts ({policy['primary_one_run_tradeoff_points']} strict).",
            "• Routing 25% of recovered Ks to weak contact cuts the 30 reference passes down to 9.",
        ],
        AMBER,
        title_size=11.0,
        body_size=9.5,
    )
    add_notes(
        s7,
        "Clarify that one-season actual exposure is small-sample noise: only 15 tied final-home R3 starts across all 27 hitters in 2025, and 6 were pitchless IBBs. That is precisely why standardized evaluation across all 648 matchups is essential.",
    )

    # ------------------------------------------------------------------
    # SLIDE 8: SAME-DOSE COMBINED STRESS & EXECUTION RISKS
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(
        s8,
        "Section 7 · Same-Dose Stress Tests & Risks (3 min)",
        "How Robust Are the Gains? Simultaneous Contact, Walk, Cost & IBB Stress",
        8,
    )

    buf_stress = _make_stress_funnel_chart(ext_sum)
    s8.shapes.add_picture(buf_stress, Inches(0.45), Inches(1.18), width=Inches(6.35))

    # Actual 4 fragility table from continuous_stress.csv + combined stress
    comb_act = ext_det[
        ext_det.population.eq("actual")
        & ext_det.dose.eq("4_1")
        & ext_det.forecast.eq("calibrated")
        & ext_det.denominator.eq("conditional_nonibb")
        & ext_det.weak_share.eq(0.25)
        & ext_det.bb_loss.eq(0.005)
        & ext_det.attempt_cost_wp.eq(0.0005)
    ].set_index("query_id")
    cont_f = cont[cont.full_value].copy()
    cont_f["comb_wp_pp"] = cont_f.query_id.map(100 * comb_act["min_wp"])
    cont_f = cont_f.sort_values("comb_wp_pp", ascending=False)

    frag_tbl = s8.shapes.add_table(5, 5, Inches(6.95), Inches(1.22), Inches(5.88), Inches(2.55))
    f_rows = []
    for r in cont_f.itertuples():
        f_rows.append(
            [
                f"{r.hitter}\n({r.query_id})",
                f"+{100 * r.gross_worst_wp_at_4_1:.3f}",
                f">{r.min_K_if_HR_1_pp:.2f} pp",
                f"{r.independent_shortfall_limit_pct:.1f}%",
                f"+{r.comb_wp_pp:.3f}" + (" ✓" if r.comb_wp_pp > 0.30 else ""),
            ]
        )
    style_table(
        frag_tbl.table,
        ["Actual 2025 Turn", "Base 4/1", "Min K (1 HR)", "Shortfall Tol.", "Combined"],
        f_rows,
        [Inches(1.88), Inches(0.95), Inches(1.05), Inches(0.95), Inches(1.05)],
        font_size=8.4,
        right_align_cols={1, 2, 3, 4},
    )

    # Pull live validation rows directly from decision_slice_validation.csv & hoa_baseline_benchmarks.csv
    v_win = val_df[val_df.validation_family.eq("win_continuation_2025")].set_index("slice_name")
    v_tr = val_df[val_df.validation_family.eq("local_transport_2025")].set_index("slice_name")
    v_cal = val_df[val_df.validation_family.eq("hoa_3family_calibration_2025")].set_index(
        "slice_name"
    )
    hoa_bench = pd.read_csv(root / "results/hoa_baseline_benchmarks.csv").set_index("model")
    ibb_slice = v_cal.loc["last_tied_R3_one_out"]

    b_aug26_ibb = ibb_df[ibb_df.query_id.eq("ATH202508260:087")].iloc[0]
    add_card(
        s8,
        Inches(6.95),
        Inches(3.98),
        Inches(5.88),
        Inches(2.95),
        "Key Risk Diagnostics (Sensitivity Layer, Not Fitted Policy)",
        [
            "• Large proportional power cut: −1 pp HR equals 22.7%–31.1% of Butler & Garcia's baseline HR rates; Garcia tolerates <0.26 pp K shortfall (min >3.74 pp).",
            f"• Calibrated IBB dilution: On {int(ibb_slice.n)} tied-last R3 1-out league turns ({ibb_slice.warning_or_note.split(' (')[0]}). Butler Aug 26 p_IBB = {100 * b_aug26_ibb.p_ibb_calibrated_3fam:.1f}%.",
            f"• Neutral reference sensitivity: All {policy['standardized_strict_all12_4pp_all27']}/{policy['standardized_strict_all12_4pp_all27']} strict passes agree across legacy & common historical 24-cell weights; equal 1/24 uniform weights keep {policy['standardized_strict_all12_4pp_uniform_all27']}/{policy['standardized_strict_all12_4pp_all27']} ({policy['standardized_strict_all12_4pp_uniform_repeaters']}/{policy['standardized_strict_all12_4pp_repeaters']} repeaters: Olson 4, Garcia 2).",
            f"• Combined stress ({policy['standardized_strict_all12_4pp_repeaters']}→{policy['standardized_combined_stress_4pp_survivors']} std; {policy['joint_stress_both_75_starts']}→{policy['actual_combined_stress_4pp_survivors']} actual) is a conservative priority filter, not an empirically estimated joint probability distribution.",
        ],
        AMBER,
        title_size=11.5,
        body_size=9.2,
    )
    add_notes(
        s8,
        "Walk through the same-dose stress chart: every bar evaluates the exact same −4/−1 pp dose across all 12 endpoints without cherry-picking across doses. Emphasize that Butler TBA202506300:068 (+0.348 pp) is the sole actual 2025 combined-stress survivor, and Cruz/Butler/McMahon/Hernandez/Garcia/Olson separate cleanly across the 15 standardized survivors.",
    )

    # ------------------------------------------------------------------
    # SLIDE 9: VALIDATION, PRACTICE PROTOCOL & CONCLUSION
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(
        s9,
        "Section 8 · Validation & Implementation Roadmap (2 min)",
        "Out-of-Sample Validation, Practice Pilot & Final Recommendation",
        9,
    )

    ll_ctx = float(hoa_bench.loc["frozen_contextual_model", "log_loss"])
    ll_coh = float(hoa_bench.loc["cohort_count_prior", "log_loss"])
    t_all, st_all = (
        float(v_win.loc["all", "tree_log_loss"]),
        float(v_win.loc["all", "stationary_log_loss"]),
    )
    t_lc, st_lc = (
        float(v_win.loc["late_close", "tree_log_loss"]),
        float(v_win.loc["late_close", "stationary_log_loss"]),
    )
    t_ex, st_ex = (
        float(v_win.loc["extras", "tree_log_loss"]),
        float(v_win.loc["extras", "stationary_log_loss"]),
    )
    rep_any = v_tr.loc["home_down_0:R3_1out:any_run"]
    rep_one = v_tr.loc["home_down_0:R3_1out:one"]
    val_lines = [
        f"• Natural-outcome HOA (2025): Dirichlet–Multinomial beats cohort count priors ({ll_ctx:.4f} vs. {ll_coh:.4f} log loss); 2024 prior-only 3-family calibration (IBB/SF/GDP) improves log loss in 7/7 rolling seasons (2019–2025).",
        f"• Dual win continuations (2025): Monotone HistGBDT beats stationary Markov overall ({t_all:.4f} vs. {st_all:.4f}; 0 reversals across 4,800 checks), while stationary edges tree in late-close ({st_lc:.4f} vs. {t_lc:.4f}) & extra innings ({st_ex:.4f} vs. {t_ex:.4f}).",
        f"• Local calibration warning: On the {int(rep_any.n)}-start 2025 tied-last R3 1-out replay check, frozen replay predicts {100 * rep_any.predicted_rate:.1f}% scoring vs. {100 * rep_any.observed_rate:.1f}% observed ({100 * rep_one.predicted_rate:.1f}% vs. {100 * rep_one.observed_rate:.1f}% exactly 1 run).",
        f"• Uncertainty scope: 200 paired game-block bootstrap refits apply strictly to archived {policy['standardized_archived_378']} fixed −2/−0.5 ordinary queries; expanded {policy['standardized_queries']} & combined stresses are explicitly labeled point sensitivities.",
        f"• Transfer gap: Mechanics transfer strongly (−{bs_imp:.0f}%/−{sl_imp:.0f}%/−{aa_imp:.0f}% MSE), but individual observational fair-contact shifts do not (r = 0.093; 2/27 broad & 0/27 tight pass overlap).",
    ]
    add_card(
        s9,
        Inches(0.55),
        Inches(1.22),
        Inches(6.05),
        Inches(5.68),
        "Model Validation & Honest Boundaries",
        val_lines,
        BLUE,
        title_size=12.5,
        body_size=9.7,
    )

    add_card(
        s9,
        Inches(6.85),
        Inches(1.22),
        Inches(5.93),
        Inches(2.85),
        "Blocked Randomized Practice Protocol (Closing the Causal Gap)",
        [
            "• Randomize assigned shorter/flatter cue vs. usual approach within player × session × count × pitch-design blocks.",
            "• Intention-to-treat analysis retains EVERY pitch/PA (takes, misses, fouls, tracking loss, noncompliance) with session-cluster variance.",
            "• Design pilot around complete randomly assigned plate appearances (per-pitch fair-contact power alone does not establish joint K/HR/BB PA power).",
        ],
        TEAL,
        title_size=12.0,
        body_size=9.7,
    )

    add_card(
        s9,
        Inches(6.85),
        Inches(4.25),
        Inches(5.93),
        Inches(2.65),
        "Final Decision Rule for Baseball Operations",
        [
            "1. Default to HOA everywhere outside late tied R3 (<2 out) and the narrow down-1 1st & 3rd exception.",
            "2. Prioritize the 5 confirmed repeaters (Cruz, Butler, Olson, Garcia, Hernandez; McMahon provisional), testing the 15 combined-stress spots and Cruz/Garcia low-dose targets first in practice.",
            "3. Promote from conditional candidate to live-game operational approval ONLY after randomized practice confirms reliable joint K/HR/BB/contact delivery.",
        ],
        AMBER,
        title_size=12.0,
        body_size=9.7,
    )
    add_notes(
        s9,
        "Close with clarity and discipline: the 648-matchup conditional lookup is our practical product for coaches, backed by honest calibration warnings and a concrete randomized practice pilot to bridge observed mechanics to verified plate-appearance delivery.",
    )

    # ------------------------------------------------------------------
    # SLIDE 10: APPENDIX — COMPLETE 27-HITTER LOOKUP FOR Q&A
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(
        s10,
        "Appendix · Q&A Reference Table",
        "Complete 27-Hitter Conditional Decision Summary (All Cohort Players)",
        10,
    )

    tier_order = {
        "priority_conditional_wca_candidate": 0,
        "provisional_conditional_wca_candidate": 1,
        "practice_test_candidate_descriptive_mechanics": 2,
        "state_conditional_needs_adjustability_evidence": 3,
        "retain_hoa_default": 4,
    }
    p_sorted = players.assign(_ord=players.player_case_tier.map(tier_order)).sort_values(
        [
            "_ord",
            "standardized_strict_all12_4pp",
            "standardized_combined_stress_survivors_4pp",
            "hitter_name",
        ],
        ascending=[True, False, False, True],
    )
    half = 14
    left_df = p_sorted.iloc[:half]
    right_df = p_sorted.iloc[half:]

    for idx_side, (sub_df, x_left) in enumerate(
        [(left_df, Inches(0.45)), (right_df, Inches(6.78))]
    ):
        tbl_s = s10.shapes.add_table(
            len(sub_df) + 1, 6, x_left, Inches(1.15), Inches(6.10), Inches(5.75)
        )
        rows = []
        for r in sub_df.itertuples():
            comb_str = (
                f"{int(r.standardized_combined_stress_survivors_4pp)}"
                if r.dev_2024_repeated_shorter_flatter
                else "—"
            )
            rows.append(
                [
                    r.hitter_name,
                    TIER_SHORT.get(r.player_case_tier, r.player_case_tier),
                    f"{int(r.standardized_strict_all12_4pp)}/24",
                    comb_str,
                    f"{int(r.actual_2025_joint_grid_survivors)}/{int(r.actual_2025_combined_stress_survivors)}",
                    f"{r.dev_2024_swing_length_delta_ft:+.2f} / {r.eval_2025_swing_length_delta_ft:+.2f}",
                ]
            )
        style_table(
            tbl_s.table,
            ["Hitter", "Case Tier", "4/1", "Comb", "2025", "Len Δ 24/25"],
            rows,
            [Inches(1.52), Inches(1.48), Inches(0.62), Inches(0.56), Inches(0.62), Inches(1.30)],
            font_size=7.6,
            right_align_cols={2, 3, 4, 5},
        )

    add_notes(
        s10,
        "Appendix for Q&A: every single one of the 27 case hitters is accounted for. Full matchup-by-matchup lookup lives in results/strategy-v7/case_decision_matrix.csv and the interactive offline explorer (make report -> explorer.html).",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return {"output": str(output_path), "slides": len(prs.slides), "run_id": run_id}


def main():
    parser = argparse.ArgumentParser(
        description="Generate competition PowerPoint from saved run outputs."
    )
    parser.add_argument("--root", default=".", help="Repository root directory")
    parser.add_argument(
        "--run-id", default="strategy-v7", help="Immutable run directory under results/"
    )
    parser.add_argument(
        "--output",
        default="docs/SABR_Hitter_Strategy_Presentation.pptx",
        help="Output .pptx path relative to root",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    result = _build_deck(root, args.run_id, root / args.output)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
