"""Pure rendering: scientific tables are read and never amended here."""

from pathlib import Path
import html
import json
import shutil
import numpy as np
import pandas as pd
from .style import configure, save, plt, BLUE, ORANGE
from ..data import sha256_file, atomic_json
from ..artifacts import verify_run, presentation_sources


def render(root, run_id):
    root = Path(root)
    out = root / "results" / run_id
    verify_run(root, run_id)
    before = {p.name: sha256_file(p) for p in out.iterdir() if p.is_file()}
    # Local renders must leave the published release inventory intact.
    report = root / "work" / "reports" / run_id
    figdir = report / "figures"
    tables = report / "tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    configure()
    artifacts = []

    def emit(fig, name, data, caption):
        save(fig, figdir / name)
        data.to_csv(tables / (name + ".csv"), index=False)
        artifacts.append(
            {
                "name": name,
                "caption": caption,
                "plot_data": "tables/" + name + ".csv",
                "plot_data_sha256": sha256_file(tables / (name + ".csv")),
            }
        )

    f = pd.read_csv(root / "results/case/state_frontiers.csv")
    focus = f.query("era=='full' and outs==1 and bases==4").copy()
    labels = {
        "home_down_0": "Home ninth, tied",
        "home_down_1": "Home ninth, down one",
        "home_down_2": "Home ninth, down two",
        "away_tied_top_3": "Away third, tied",
        "away_tied_top_9": "Away ninth, tied",
    }
    pivot = focus.pivot(index="state", columns="replacement", values="win_break_even").reindex(
        index=["home_down_0", "away_tied_top_9", "away_tied_top_3", "home_down_1", "home_down_2"],
        columns=["ordinary", "ground_for_both", "fly_for_both"],
    )
    fig, ax = plt.subplots(figsize=(8, 3.5))
    im = ax.imshow(pivot.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0, vmax=8)
    ax.set_xticks(range(len(pivot.columns)), ["Ordinary contact", "Ground contact", "Fly contact"])
    ax.set_yticks(range(len(pivot)), [labels.get(x, x) for x in pivot.index])
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):
            v = pivot.iloc[i, j]
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    color="white" if v > 3.5 else "#223345",
                )
    ax.set_title("Strikeouts to eliminate per home run sacrificed")
    fig.colorbar(im, ax=ax, label="K / HR")
    emit(
        fig,
        "break_even_by_state",
        focus,
        "Historical 2015–2024 prices; one out and third base occupied alone. The named contact mix replaces both K and HR. Point prices hold future win curves fixed; intervals and all six recipes are in the source tables.",
    )
    prices = pd.read_parquet(out / "event_prices.parquet")
    row = (
        prices[
            prices.population.eq("standardized")
            & prices.replacement.eq("ordinary")
            & prices.state_family.eq("tied_last_runner_third")
            & prices.throws.eq("R")
        ]
        .sort_values("hitter_name")
        .iloc[0]
    )
    kk, hh = np.meshgrid(
        np.linspace(0, min(0.08, row.p_k), 100), np.linspace(0, min(0.025, row.p_hr), 100)
    )
    value = kk * row.k_benefit_wp - hh * row.hr_cost_wp
    fig, ax = plt.subplots(figsize=(7, 4))
    c = ax.contour(
        kk * 100,
        hh * 100,
        value * 100,
        levels=[0, 0.3, 0.6, 1.2],
        colors=[ORANGE, BLUE, BLUE, BLUE],
    )
    ax.clabel(c, fmt="%.1f pp WP")
    ax.set(
        xlabel="Strikeout probability removed (percentage points)",
        ylabel="Home-run probability removed (percentage points)",
        title=f"{row.hitter_name}: contact–power frontier",
    )
    emit(
        fig,
        "contact_power_frontiers",
        pd.DataFrame({"k_drop": kk.ravel(), "hr_loss": hh.ravel(), "gain_wp": value.ravel()}),
        "Alphabetically first cohort hitter; standardized tied final-home, R3, one out, right-handed pitcher. Ordinary replacement. Hypothetical joint mass transfers, not an estimated instruction effect.",
    )
    g = 0.02 * row.k_benefit_wp - 0.005 * row.hr_cost_wp
    a = -0.005 * row.hr_cost_wp
    p0, pa = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
    ev = (1 - p0 - pa) * g + pa * a
    ev[p0 + pa > 1] = np.nan
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.pcolormesh(
        p0, pa, ev * 100, cmap="RdBu", vmin=-0.5, vmax=0.5, shading="auto", rasterized=True
    )
    cs = ax.contour(p0, pa, ev * 100, levels=[0, 0.3], colors=["#223345", ORANGE])
    ax.clabel(cs, fmt="%.1f pp WP")
    ax.set(
        xlabel="Null response probability",
        ylabel="Adverse response probability",
        title="How reliably must the adjustment be delivered?",
    )
    fig.colorbar(im, ax=ax, label="Expected WP change (percentage points)")
    emit(
        fig,
        "delivery_sensitivity",
        pd.DataFrame(
            {
                "null_probability": p0.ravel(),
                "adverse_probability": pa.ravel(),
                "expected_gain_wp": ev.ravel(),
            }
        ),
        "Same focal query; K −2 pp and HR −0.5 pp if delivered. Adverse: HR loss without K recovery. Cost zero. Probabilities are sensitivity inputs, not estimated delivery rates.",
    )
    est = pd.read_csv(out / "mechanics_estimates.csv")
    mech = est[
        est.cohort
        & est.method.eq("overlap")
        & est.target.eq("own_target")
        & est.window.eq("full_year")
        & est.year.eq(2024)
    ].copy()
    names = {
        v: k for k, v in json.loads((root / "configs/analysis.json").read_text())["cohort"].items()
    }
    mech["hitter_name"] = mech.batter.map(names)
    fig, axes = plt.subplots(1, 3, figsize=(12, 9), sharey=True)
    for ax, metric, unit in zip(
        axes, ["bat_speed", "swing_length", "attack_angle"], ["mph", "feet", "degrees"]
    ):
        part = mech[mech.metric.eq(metric)].sort_values("hitter_name")
        y = np.arange(len(part))
        ax.errorbar(
            part.delta,
            y,
            xerr=[part.delta - part.lower, part.upper - part.delta],
            fmt="o",
            color=BLUE,
            markersize=3,
            linewidth=1,
        )
        ax.axvline(0, color="#9aa7b4", linestyle="--")
        ax.set(
            xlabel=f"Two-strike minus early ({unit})", title=metric.replace("_", " ").capitalize()
        )
        ax.set_yticks(y, part.hitter_name)
    axes[0].invert_yaxis()
    fig.suptitle("Observed mechanics after league overlap adjustment", y=1.01)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    emit(
        fig,
        "mechanical_profiles",
        mech,
        "2024 descriptive contrasts; 90% game-cluster linearization intervals conditional on fitted weights. Angles and lengths are observed measurements, not voluntary treatment assignments.",
    )
    support = (
        est[est.cohort & est.target.eq("own_target") & est.window.eq("full_year")]
        .groupby(["method", "year", "batter"])
        .descriptive_support.all()
        .groupby(["method", "year"])
        .sum()
        .unstack()
    )
    fig, ax = plt.subplots(figsize=(6, 3))
    im = ax.imshow(support, aspect="auto", cmap="Blues", vmin=0, vmax=27)
    ax.set_xticks(range(len(support.columns)), support.columns)
    ax.set_yticks(range(len(support)), support.index)
    ax.set_title("Players meeting descriptive support checks")
    for i in range(len(support)):
        for j in range(len(support.columns)):
            ax.text(
                j,
                i,
                f"{support.iloc[i, j]:g} / 27",
                ha="center",
                va="center",
                color="white" if support.iloc[i, j] > 15 else "#223345",
            )
    emit(
        fig,
        "support_and_selection",
        support.reset_index(),
        "Support checks concern ESS, tracked coverage, balance and independent games; this matrix is not an intervention-certification count. Methods have different target populations; shared-target results are provided separately.",
    )
    rolling = pd.read_csv(root / "results/case/rolling_scores.csv")
    bench = rolling[rolling.variant.eq(3) & rolling.group.eq("league")]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.errorbar(
        bench.test_year,
        bench.log_delta,
        yerr=[bench.log_delta - bench.log_lo, bench.log_hi - bench.log_delta],
        fmt="o-",
        color=BLUE,
    )
    ax.axhline(0, color=ORANGE, linestyle="--")
    ax.set(
        xlabel="Evaluation season",
        ylabel="Candidate minus baseline log loss",
        title="Three-family calibration: later-season forecast scores",
    )
    emit(
        fig,
        "temporal_calibration",
        bench,
        "2019–2025 historical forecast evaluations; prior-year calibration, league population. Paired game 95% scoring intervals condition on fitted forecasts. Lower is better; seasons have been examined during research.",
    )
    shutil.copy2(root / "figures/three_situations.png", figdir / "three_situations.png")
    trio = (
        pd.read_csv(root / "results/case/delta_ledger_2025.csv", index_col=0)
        .loc[["ATH202508260:087", "CIN202509050:080", "NYN202509130:078"]]
        .reset_index()
    )
    trio.to_csv(tables / "three_situations.csv", index=False)
    artifacts.append(
        {
            "name": "three_situations",
            "caption": "Three actual 2025 starts under the fixed K −2 pp / HR −0.5 pp ordinary-contact response. These are conditional points, not measured coaching effects.",
            "plot_data": "tables/three_situations.csv",
            "plot_data_sha256": sha256_file(tables / "three_situations.csv"),
            "source_image_sha256": sha256_file(root / "figures/three_situations.png"),
        }
    )
    for artifact in artifacts:
        artifact["image_hashes"] = {
            suffix: sha256_file(figdir / (artifact["name"] + suffix))
            for suffix in [".png", ".svg"]
            if (figdir / (artifact["name"] + suffix)).exists()
        }
    for filename in [
        "player_opportunities.csv",
        "threshold_sensitivity.csv",
        "mechanics_transfer.csv",
        "fixed_response_intervals.csv",
        "practice_power.csv",
        "practice_candidates.csv",
        "objective_comparison.csv",
        "joint_stress_summary.csv",
        "continuous_stress.csv",
        "continuous_cost_sensitivity.csv",
        "case_decision_matrix.csv",
        "player_decision_summary.csv",
        "state_decision_map.csv",
        "player_adjustability.csv",
        "full_distributions_examples.csv",
        "neutral_reference_comparison.csv",
        "neutral_endpoints.csv",
        "case_candidate_joint_stress.csv",
        "case_candidate_joint_stress_summary.csv",
        "decision_slice_validation.csv",
    ]:
        if (out / filename).is_file():
            shutil.copy2(out / filename, tables / filename)
    policy = json.loads((out / "policy_summary.json").read_text())
    mechanics = json.loads((out / "mechanics_summary.json").read_text())
    summary = {
        "run_id": run_id,
        "policy": policy,
        "mechanics": mechanics,
        "scientific_manifest_sha256": sha256_file(out / "manifest.json"),
    }
    atomic_json(report / "results_summary.json", summary)
    from .explorer import build_explorer

    build_explorer(prices, report / "explorer.html", out)
    sections = "".join(
        "<section><h2>"
        + html.escape(a["name"].replace("_", " ").capitalize())
        + '</h2><img src="figures/'
        + a["name"]
        + '.png" alt="'
        + html.escape(a["caption"], quote=True)
        + '"><p>'
        + html.escape(a["caption"])
        + '</p><a href="'
        + a["plot_data"]
        + '">Plot data</a></section>'
        for a in artifacts
    )
    page = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Contact–power tradeoffs | SABR hitter strategy</title><style>body{font:17px/1.6 system-ui;color:#223345;max-width:1050px;margin:40px auto;padding:0 24px}a{color:#1671a3}img{max-width:100%;height:auto}h1{font-size:2.3rem;line-height:1.15}section{margin:65px 0}p{max-width:80ch}.eyebrow{font-size:13px;letter-spacing:.12em;text-transform:uppercase}</style><p class="eyebrow">SABR hitter strategy · """
        + html.escape(run_id)
        + """</p><h1>When is power worth trading for contact?</h1><p>Historical prices describe the exchange. Player mechanics describe observed adjustability. Delivery sensitivity and the 27-player conditional decision matrix show which explicit assumptions make an adjustment worth considering.</p><p><a href="explorer.html">Open the offline explorer</a> · <a href="../../../docs/presentation.md">20-minute presentation</a> · <a href="../../../docs/methods.md">Methods</a> · <a href="../../../docs/findings.md">Detailed results</a></p><p>All 17,204 actual starts and 648 standardized matchups across all 27 hitters are retained. The primary delivered-response scenario clears 0.3 percentage points of WP on """
        + str(policy["primary_delivered_above_reference_threshold"])
        + """ starts. Delivery probabilities remain unknown; these conditional comparisons do not establish coaching effects or season wins added.</p>"""
        + sections
        + """<p>Source: Retrosheet, MLB Baseball Savant and the Chadwick Register. Code is MIT licensed; source data retain their own terms. Figures and tables are generated from the identified scientific run.</p></html>"""
    )
    (report / "results.html").write_text(page)
    (report / "index.html").write_text(page)
    atomic_json(
        figdir / "figure_manifest.json",
        {
            "run_id": run_id,
            "scientific_manifest_sha256": sha256_file(out / "manifest.json"),
            "figures": artifacts,
            "renderer_source_hashes": presentation_sources(root),
        },
    )
    after = {p.name: sha256_file(p) for p in out.iterdir() if p.is_file()}
    if before != after:
        raise AssertionError("Rendering changed scientific results")
    return {
        "report": (report / "results.html").relative_to(root).as_posix(),
        "figures": len(artifacts),
        "scientific_inputs_unchanged": True,
    }
