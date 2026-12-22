# SABR Hitter Strategy

**When does sacrificing home-run power for contact actually help a baseball team win?**

I built this project around the 2026 [SABR Diamond Dollars Case Competition prompt](docs/project_prompt.pdf), examining 27 high-strikeout, high-power MLB hitters (the "power-variance" archetype). Over a full season, swinging for power generally maximizes expected runs—what the case calls a **Hitter-Optimized Approach (HOA)**. Games, however, are not played in season averages. In a tied bottom of the ninth with a runner on third and one out, one run wins immediately and a second run adds no extra win probability. This project evaluates when shifting to a contact-focused **Win-Creation Approach (WCA)** improves team win odds, which hitters show repeatable evidence of adjusting their swing mechanics, and where observational data stop short of proving a coaching effect.

![Contact–power break-even points](reports/figures/break_even_by_state.png)

## Modeling Pipeline

To evaluate the tradeoff systematically rather than relying on heuristics, I built an end-to-end Python pipeline across **11 MLB seasons (2015–2025)**—**1.91 million batting turns across 25,188 regular-season games** from Retrosheet—and **1.42 million regular-season Statcast pitches (679,286 swings across 786 players in 2024–2025)**:

- **Hitter outcome model:** A **Dirichlet–Multinomial hierarchical model** (fitted via `L-BFGS-B`) estimating each hitter's distribution over detailed `outcome × contact_type` classes given batter/pitcher handedness, strictly past-only pitcher quality, outs, and base occupancy—benchmarked with 3-family (IBB/SF/GDP) calibration across 7 rolling seasons.
- **Joint play-transition & win-probability models:** An empirical-Bayes joint destination model (keeping runs, outs, and base advancement linked rather than independent) paired with **monotone-constrained Histogram Gradient Boosting and L2 logistic win-probability models** compared on 182,903 turns in 2024, with the selected tree evaluated on 183,385 turns in 2025.
- **Absorbing Markov chains & linear programming:** LU-solved absorbing Markov chains for exact half-inning run distributions (including walk-off censoring and extra-inning automatic runners), a 12-count absorbing pitch solver for two-strike foul loops, and **SciPy HiGHS linear programming** both for response envelopes and continuous absolute-dose stress optimization.
- **Bat-tracking adjustability analysis:** Exact matching, coarse matching, and **cross-fitted spline propensity overlap weighting** combined with **Empirical Bayes partial pooling** on Statcast `bat_speed`, `swing_length`, and `attack_angle`.
- **Uncertainty & experimental design:** **200 paired full-pipeline game-block bootstrap refits** (378,000 scenario rows from 200 shared draws), 1,000–3,000 game-weighted price bootstraps, a conditional delivery-mixture decision model, dual-model stress tests, and a **blocked randomized practice-trial power simulator**, covered by automated tests.

## Key Findings

1. **Game state shifts the break-even "price" by more than 13×.** With one out and a runner on third alone, eliminating **0.51 strikeouts** offsets sacrificing **1 home run** in a tied bottom of the ninth (assuming replacement contact follows the historical non-HR distribution). In the top of the ninth tied, that hurdle rises to **0.85**. Down one in the bottom of the ninth it reaches **1.97**, and down two it climbs to **6.68**—because trailing by two requires multi-run upside, so the reference 4-to-1 trade lowers team win probability.
2. **Replacement contact quality can reverse the decision.** With runners on first and third and one out in a tied bottom of the ninth, ordinary non-HR contact requires **0.69 K per HR**. Replacing those swings with non-HR fly balls lowers the hurdle to **0.50**, while ground-ball replacement raises it to **1.23** due to double-play risk.
3. **Few fixed scenarios clear the win-probability threshold, and delivery risk narrows them sharply.** Across all **17,204 actual 2025 batting turns** for the 27 hitters, a hypothetical 2-percentage-point strikeout drop paired with a 0.5-point home-run loss clears a +0.3-percentage-point win-probability hurdle on **30 starts** under 100% delivery (23 meeting all strict sacrifice criteria). At 75% delivery (with 25% no change), that drops to **3 starts**; adding a 10% chance of an adverse response (losing power without reducing strikeouts) leaves **2 starts**.
4. **Swing mechanics are predictable across seasons, while observational contact gains are noisy.** For the 27 case hitters, Empirical Bayes partial pooling reduces 2025 mean squared error relative to a pooled league forecast on player-level two-strike mechanical shifts by **60% on bat speed**, **52% on swing length**, and **26% on attack angle** (and by **17% / 21% / 11%** relative to carrying forward each hitter's own 2024 contrast). Six cohort hitters repeated a shorter, flatter two-strike pattern across both halves of 2024 (Adolis Garcia, Lawrence Butler, Matt Olson, Oneil Cruz, Ryan McMahon, and Teoscar Hernandez). However, projecting individual year-to-year *fair-contact* changes forward performs worse than pooling (`r = 0.093`). Because observational two-strike splits cannot prove how reliably a coaching cue changes K/HR outcomes in games, all recommendations remain conditional and are paired with a randomized practice-trial design.

## Objective Separation & Progressive Stress Test

Maximizing win probability alone across the 54-dose scenario grid clears +0.3 pp WP on **1,166** of 17,204 starts under full delivery—but almost all of those winners rely on optimistic air-contact assumptions or extreme grid corners, and only **2** qualify as strict sacrifices (raising `P(exactly 1 run)` while reducing neutral run value). Applying the strict sacrifice criteria **before** ranking—and progressively adding mechanical, contact-mix, win-model, and execution robustness checks—narrows the field sharply:

| Progressive requirement | Qualifying 2025 starts |
| --- | ---: |
| Any modeled adjustment clearing +0.3 pp WP (full delivery) | 1,166 |
| Must also raise `P(exactly 1 run)` and lower neutral run value (filtered first) | 157 |
| Must involve a hitter with repeated 2024 mechanical evidence | 38 |
| Same K/HR dose must work under both ordinary and ground-ball contact mixes | 16 |
| Must also clear the hurdle under both tree and stationary Markov win models | 12 |
| Must additionally survive both 75% delivery scenarios (25% null; 10% adverse) | **4** |

Those **4** surviving opportunities involve two hitters—**Lawrence Butler** (3 starts) and **Adolis Garcia** (1 start)—each requiring **−4 pp K / −1 pp HR** within the discrete grid. A companion **continuous HiGHS linear optimization** across the 1–4 pp K × 0.25–1 pp HR rectangle finds **6** feasible strict contrasts (only those same 4 have fully supported baseline values) and shows how fragile the margin is—for example, Garcia's start falls below the +0.3 pp hurdle if K reduction reaches 3.6 pp instead of 4.0 pp while the 1 pp HR loss persists, and adding a 0.10 pp attempt cost leaves only 2 grid survivors (Butler's Aug 26 and Sep 10 turns). These are concrete retrospective targets for controlled practice testing rather than proven coaching effects. See [Findings](docs/findings.md) for the full breakdown.

## Documentation

- [Findings](docs/findings.md) — complete results, game-state tables, objective separation, stress tests, hitter-level diagnostics, validation checks, and limitations.
- [Methods](docs/methods.md) — full model specifications (Dirichlet–Multinomial prior, monotone win models, Markov chains, overlap weighting, paired bootstraps, and practice-trial design).
- [Data Dictionary](docs/data_dictionary.md) — Retrosheet, Statcast, and Chadwick provenance, cleaning/reconciliation rules, and complete table inventory.
- [Original Case Prompt](docs/project_prompt.pdf) — Vince Gennaro's 2026 Diamond Dollars case description.

## Repository Structure & Usage

- `src/sabr_strategy/` — core modeling, valuation, mechanics, bootstrap, and reporting package (~17,500 lines of Python 3.14).
- `scripts/` — data acquisition, preprocessing, training, objective comparison (`compare_objectives.py`), dual-model stress testing (`stress_test.py`), and continuous LP stress search (`continuous_stress.py`).
- `configs/` & `config.json` — settings for the 27-player cohort, dose grids, delivery mixtures, and practice-trial simulations.
- `data/` — cleaned turn histories, pitch snapshots, and provenance receipts.
- `results/` — saved models, predictions, bootstrap draws, historical case benchmarks (`results/case/`), and the current immutable conditional analysis (`results/strategy-v5/`).
- `reports/` & `figures/` — published charts and supporting CSV tables.
- `tests/` — 116 unit and contract tests verifying baseball legality rules, leakage guards, tolerance-aware ranking, independent decision reconstruction, practice randomization, continuous LP bounds, and exact arithmetic.
- `baselines/` & `models/manifest.json` — archived hashes and source identifying the frozen forecast model.

Dependencies are pinned in `pyproject.toml` and `requirements.lock`. Main commands are defined in `Makefile` and `src/sabr_strategy/cli.py`: use `make test` and `make check` to verify the saved release, `make results RUN_ID=local-01` for a new immutable build, and `make report RUN_ID=local-01` to render it (choose a fresh run ID on each rebuild). To browse the saved analysis locally, run `make report` and open `work/reports/strategy-v5/index.html`; local renders stay isolated under `work/reports/` so the published files in `reports/` remain untouched.

---

*Data attribution:* Retrosheet play-by-play and game logs are obtained free of charge from and copyrighted by [Retrosheet](https://www.retrosheet.org/). Pitch- and bat-tracking data come from MLB Baseball Savant, player identifiers come from the Chadwick Bureau Register, and the original case prompt is by Vince Gennaro.
