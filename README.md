# SABR Hitter Strategy

**When should a hitter give up home-run power to put more balls in play?**

In a tied bottom of the ninth, a fly ball caught deep enough to score the runner from third can win the game. Down two, that same run can leave the team an out closer to losing.

[Start with Lawrence Butler's two situations](docs/COMPLETE_EXPLAINER.md#one-hitter-two-scores). With one out, a runner on third alone and a right-handed pitcher, the same hypothetical change increases his team's estimated win chance by **0.820 percentage points in a tie** and decreases it by **0.198 points down two**. Neither example qualifies as a strict sacrifice under all the project's assumptions.

For the [2026 SABR Diamond Dollars case](docs/project_prompt.pdf), we compared 27 hitters in 12 situations against pitchers of both hands. **The most promising practice setting is a tie in the bottom of the ninth with one out and runners on first and third.** It accounts for 11 of the 15 matchups that qualified under the combined stress test. We would keep the usual approach in games until a controlled test measures how hitters actually respond to the instruction.

[Plain-language guide](docs/COMPLETE_EXPLAINER.md) · [Results by player and situation](docs/findings.md) · [Methods](docs/methods.md) · [Data sources](docs/data_dictionary.md)

![Contact–power break-even points](reports/figures/break_even_by_state.png)

## Modeling Pipeline

The Python analysis covers **11 MLB seasons (2015–2025)**—**1.91 million batting turns across 25,188 regular-season games** from Retrosheet—and **1.42 million regular-season Statcast pitches (679,286 swings across 786 players in 2024–2025)**:

- **Hitter outcome model:** A **Dirichlet–Multinomial hierarchical model** (fitted via `L-BFGS-B`) estimating each hitter's distribution over detailed `outcome × contact_type` classes given batter/pitcher handedness, strictly past-only pitcher quality, outs, and base occupancy—paired with a 2024 prior-only 3-family (`IBB`/`SF`/`GDP`) calibration sensitivity tested across 7 rolling seasons.
- **Joint play-transition & win-probability models:** An empirical-Bayes joint destination model (keeping runs, outs, and base advancement linked rather than independent) paired with **monotone-constrained Histogram Gradient Boosting and L2 logistic win-probability models** compared on 182,903 turns in 2024, with the selected tree evaluated on 183,385 turns in 2025 alongside an independent stationary Markov win continuation.
- **Absorbing Markov chains & linear programming:** LU-solved absorbing Markov chains for full remaining-half run distributions (`P(0)`, `P(1)`, `P(2+)`, `P(3+)`, `P(≥1)`, tie/win tails, and `E[runs]` with exact walk-off censoring and extra-inning automatic runners), a 12-count absorbing pitch solver for two-strike foul loops, common 24-cell neutral run-value schedules, and **SciPy HiGHS linear programming** with explicitly typed constraints, single-charged cost sweeps, and full `bb_loss` configuration consistency.
- **Bat-tracking adjustability analysis:** Exact matching, coarse matching, and **cross-fitted spline propensity overlap weighting** combined with **Empirical Bayes partial pooling** on Statcast `bat_speed`, `swing_length`, and `attack_angle`, reported separately from matched-swing contact outcomes.
- **Uncertainty, same-dose stress & experimental design:** **200 paired full-pipeline game-block bootstrap refits** (378,000 scenario rows on the archived 378 standardized queries), 1,000–3,000 game-weighted price bootstraps, a 648-matchup conditional decision matrix (`case_decision_matrix.parquet/.csv`), same-dose joint stress testing across contact quality, walk loss, attempt cost, and calibrated non-IBB opportunity scaling (`case_candidate_joint_stress.csv`), and a **blocked randomized practice-trial power simulator**, with automated checks for the saved analysis and guide.

## Key Findings (`strategy-v7`)

1. **Game state shifts the break-even "price" by more than 13×—defining a primary tied-late R3 window plus a narrower down-one exception.** With one out and a runner on third alone, eliminating **0.51 strikeouts** offsets sacrificing **1 home run** in a tied bottom of the ninth (ordinary non-HR contact). In the top of the ninth tied, that hurdle rises to **0.85**. Down one in the bottom of the ninth with third alone it reaches **1.97**, while down one with **first and third and one out** creates a narrower, double-play-sensitive exception (**18/54** strict passes overall, **4/12** repeaters; Oneil Cruz vs. LHP retains **+0.302 pp** under combined stress). Down two with third alone climbs to **6.68**—where moving mass into `P(exactly 1)` *lowers* win probability because multi-run upside dominates (for example, Lawrence Butler down two in the bottom 9th raises `P(1)` by +2.01 pp but drops `P(2+)` by −0.49 pp and loses **−0.198 pp WP**).
2. **Standardized evaluation across all 27 hitters separates suitability from one-season schedule luck.** Across **648 standardized matchups** (`27 hitters × LHP/RHP × 12 state families`), **321/648** clear strict positive break-even (`> 1e-12`) across all 12 baseline endpoints at both proportional doses (`−2/−0.5` and `−4/−1` pp). Applying the pragmatic **+0.30 pp WP** decision screen leaves **8/648** at `−2/−0.5 pp` (**2** among the six repeated-mechanics hitters: **Adolis Garcia** vs. RHP tied B9 2nd & 3rd `+0.316 pp` and **Oneil Cruz** vs. RHP tied B9 1st & 3rd `+0.303 pp`) and **144/648** at `−4/−1 pp` (**31** among the six repeaters: **Oneil Cruz** 7, **Lawrence Butler** 6, **Matt Olson** 6, **Ryan McMahon** 6 [provisional—weaker 2025 confirmation], **Adolis Garcia** 4, **Teoscar Hernandez** 2). All 144 strict passes agree across both legacy event weights and the common historical 24-cell schedule (**52/144** and **6/31** survive equal `1/24` uniform weighting).
3. **Same-dose combined stress differentiates priority practice targets.** Repricing the **31** baseline conditional candidates and **4** actual 2025 survivors at the exact same `−4/−1 pp` dose under simultaneous conservative stresses (**25% weak-contact substitution**, **0.5 pp walk loss**, **0.05 pp attempt cost**, and **2024 prior-only 3-family calibrated non-IBB opportunity scaling**) narrows standardized survivors from **31 → 15** (**Cruz** 3/7, **Butler** 3/6, **Olson** 1/6, **Garcia** 2/4, **Hernandez** 2/2, **McMahon** 4/6 [provisional]) and actual 2025 survivors from **4 → 1** (Lawrence Butler `TBA202506300:068`, worst net WP **+0.348 pp**). Under calibrated non-IBB risk, both low-dose (`−2/−0.5 pp`) practice targets stay strictly positive (**+0.234 pp** Cruz, **+0.159 pp** Garcia) but dip below the +0.30 pp screen—making them good low-dose practice designs with explicitly quantified IBB/contact sensitivity.
4. **Swing mechanics persist across seasons, while observational contact gains do not.** Empirical Bayes partial pooling reduces 2025 MSE relative to a pooled league mean by **60% on bat speed**, **52% on swing length**, and **26% on attack angle**, and 5 of the 6 2024 repeaters confirm their shorter/flatter pattern in 2025 (Ryan McMahon's shift weakens). However, individual fair-contact shifts transfer poorly (`r = 0.093`) and matched one-strike passes repeat at chance (2/27 broad, 0/27 tight). Conditional case recommendations are therefore paired with an operational certification that stays on **HOA** until controlled practice assignment verifies delivery.

## How sensitive is the shortlist?

The [2025 replay](results/strategy-v7/objective_comparison.csv) starts with 17,204 real batting turns. Under full delivery, 157 clear the strict screen for **at least one of 54 changes**, including 38 for hitters with repeated swing evidence. Requiring the same four-strikeouts-for-one-home-run change to pass all 12 checks leaves four historical starts.

The [standardized comparison](results/strategy-v7/case_decision_matrix.csv) gives each player the same 24 opportunities. The larger change passes all 12 checks in 144 of 648 matchups. Of these, 31 have repeated swing evidence. Both sets below are repriced at the **same larger change**. Each row starts from the original four and 31.

| Assumptions | Historical starts out of 4 | Standardized matchups out of 31 |
| --- | ---: | ---: |
| Baseline | 4 | 31 |
| Weaker contact on 25% of avoided strikeouts | 3 | 24 |
| 0.5 points fewer walks and 0.05 points cost per attempt | 3 | 25 |
| Weaker contact plus walk loss and cost | 3 | 22 |
| Recalibration and adjustment for intentional walks | 3 | 27 |
| **All changes together** | **1** | **15** |

The single historical pass is Lawrence Butler on June 30, 2025 (minimum modeled gain of 0.348 percentage points). The [stress scenarios](results/strategy-v7/case_candidate_joint_stress_summary.csv) measure sensitivity to assumptions. They cannot establish what a coach's instruction would have caused.

## Deliverables & Documentation

- [Guide for new readers](docs/COMPLETE_EXPLAINER.md) — a worked comparison, results for every player, limitations, equations and verification steps.
- [Competition PowerPoint Deck](docs/SABR_Hitter_Strategy_Presentation.pptx) — 20-minute competition deck generated programmatically from `results/strategy-v7/` tables and charts (`scripts/build_presentation.py`).
- [20-Minute Presentation Notes](docs/presentation.md) — timed outline and practice examples for the competition deck.
- [Findings](docs/findings.md) — complete results, full run-distribution comparisons, 12-family state map, 27-player decision table, hand-specific 2025 exposure (`67` comparable starts), neutral-reference comparison, same-dose combined stress, local calibration warnings, and limitations.
- [Methods](docs/methods.md) — full model specifications (Dirichlet–Multinomial prior, monotone win models, Markov chains, common neutral schedules, HiGHS LP, overlap weighting, paired bootstraps, and practice-trial design).
- [Data Dictionary](docs/data_dictionary.md) — Retrosheet, Statcast, and Chadwick provenance, cleaning/reconciliation rules, and complete table inventory.
- [Original Case Prompt](docs/project_prompt.pdf) — Vince Gennaro's 2026 Diamond Dollars case description.

## Repository Structure & Usage

- `src/sabr_strategy/` — core modeling, valuation (`prices.py`, `neutral.py`), policy (`continuous.py`, `queries.py`, `stress.py`, `case_matrix.py`, `pipeline.py`), mechanics, bootstrap, and reporting package.
- `scripts/` — data acquisition, preprocessing, training, objective comparison (`compare_objectives.py`), config-driven dual-model stress testing (`stress_test.py`), continuous LP stress search (`continuous_stress.py`), and presentation deck builder (`build_presentation.py`).
- `configs/` & `config.json` — settings for the 27-player cohort, dose grids, delivery mixtures, and practice-trial simulations.
- `data/` — cleaned turn histories, pitch snapshots, and provenance receipts.
- `results/` — saved frozen models, predictions, 200-draw bootstrap refits, historical case benchmarks (`results/case/`), the archived prior release preserved as a reproducibility fixture (`results/strategy-v6/`), and the current immutable conditional release (`results/strategy-v7/`).
- `reports/` & `figures/` — published charts and supporting CSV tables synced to `strategy-v7`.
- `tests/` — Unit and contract tests verifying baseball legality rules, zero-threshold LP behavior, single-charged cost sweeps, `bb_loss` configuration coherence, neutral-classification quantifiers, hand-specific exposure, same-dose joint stress counts, infeasible-null handling, independent decision reconstruction, preserved `strategy-v6` integrity, PowerPoint sync, and local-render isolation.
- `baselines/` & `models/manifest.json` — archived hashes and source identifying the frozen forecast model.

Run `python scripts/check_explainer.py` to compare the guide with the saved results. After reviewing an intentional change to the data, `python scripts/check_explainer.py --write` refreshes the marked tables only. Check the surrounding text and headline assertions separately.

Dependencies are pinned in `pyproject.toml` and `requirements.lock`. Main commands are defined in `Makefile` and `src/sabr_strategy/cli.py`: use `make test` and `make check` to verify the saved release, `make results RUN_ID=local-01` for a new immutable build, and `make report RUN_ID=local-01` to render it. To browse the saved analysis locally, run `make report` and open `work/reports/strategy-v7/index.html`; local renders stay isolated under `work/reports/` so the published files in `reports/` remain untouched.

---

*Data attribution:* Retrosheet play-by-play and game logs are obtained free of charge from and copyrighted by [Retrosheet](https://www.retrosheet.org/). Pitch- and bat-tracking data come from MLB Baseball Savant, player identifiers come from the Chadwick Bureau Register, and the original case prompt is by Vince Gennaro.
