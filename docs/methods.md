# Methods

This document outlines the modeling architecture, statistical methods, and validation design behind the project (`strategy-v7`), along with key assumptions and edge cases.

To answer when sacrificing power for contact improves team win odds, the pipeline separates the problem into five linked stages:

1. **Legal game engine:** Exact baseball state transitions (`inning`, `outs`, `bases`, `score`, walk-offs, and automatic extra-inning runners).
2. **Probability models:** A **Dirichlet–Multinomial hierarchical outcome model**, a **joint play-destination model**, and **monotone-constrained win-probability models** trained on strict chronological splits.
3. **Absorbing Markov chains & pricing:** Exact half-inning run distributions, full-game extra-inning continuations, a 12-count absorbing pitch solver, contact–power break-even prices, common 24-cell neutral schedules, and **SciPy HiGHS linear programming** response bounds.
4. **Conditional delivery policy & same-dose stress tests:** Separating win-probability maximization from strict sacrifice, evaluating delivered/null/adverse execution mixtures under consistent `1e-12` numerical tolerances and full `bb_loss` configuration coherence, checking agreement across both contact mixes and both win models, and repricing priority candidates under simultaneous weak-contact, walk-loss, attempt-cost, and calibrated non-IBB opportunity scaling.
5. **Bat-tracking adjustability & experimental design:** Comparing exact matching, coarse matching, and **cross-fitted spline overlap weighting** with **Empirical Bayes partial pooling** across 1.42M Statcast pitches—paired with a **blocked randomized practice-trial power simulator** to establish how a team could measure causal delivery directly.

---

## 1. Unit of Analysis, Time Splits & Leakage Controls

Every calculation starts at the **beginning of a regular-season batting turn** rather than restricting only to completed plate appearances. A turn can include intervening events such as stolen bases or wild pitches, or end on a runner-only third out or walk-off error before the plate appearance finishes—all of those remain explicit observations. Three distinct quantities are tracked separately: **team win probability (WP)**, **probability of scoring exactly one run in the remainder of the half-inning**, and **expected remaining-half runs**.

- **Target cohort:** The 27 power-variance hitters and MLBAM IDs defined in `config.json`. League reference models fit on *all* accepted regular-season turns, including players outside the cohort and turns without Statcast pitch links.
- **Strict chronological partitions (`pipeline.fit`):**
  - **2015–2023:** Initial training (`2021–2023` for the 3-year hitter outcome model; full history for transitions and win probability).
  - **2024:** Temporal model-selection validation on strictly disjoint games (182,903 turns).
  - **2025:** Final held-out confirmation after refitting the selected frozen models through **2024** (`2022–2024` for the hitter outcome model; 183,385 turns).
- **Timing safeguards:** Training labels use the later of `game_date` and `completion_date` so suspended games never leak future final scores onto earlier dates. Post-turn scores, realized outcomes, swing tracking, and future pitcher histories are strictly excluded from pre-decision predictors. Because both 2024 and 2025 were examined during project development, new comparisons in `strategy-v7` are labelled retrospective research reuse rather than a prospective live trial.

### Fixed Run Settings

| Component | Configuration |
| --- | --- |
| Histogram GBDT win model | `random_state=42`, `learning_rate=0.06`, `max_iter=120`, `max_leaf_nodes=15`, `min_samples_leaf=500`, `l2_regularization=1`, no early stopping |
| Dirichlet–Multinomial prior optimizer | Deterministic start, analytic gradient, `L-BFGS-B` (`maxiter=1000`, `ftol=1e-10`, `gtol=1e-6`) |
| Full-pipeline game bootstrap | 200 calendar-year stratified draws (`SeedSequence(20261217)`), 2 numeric threads per worker |
| Descriptive mechanics bootstrap | 300 matched-game draws, seed `42`, 90% percentile intervals |
| Reference practical hurdle & tolerance | `0.003` WP (+0.3 percentage points per turn; pragmatic screen), numerical tolerance `EPS = 1e-12`; display curve at `0, 0.001, 0.003, 0.005, 0.01` |
| Default explicit attempt cost & walk loss | `attempt_cost_wp = 0.0`, `bb_loss = 0.0` (with explicit sensitivity sweeps at `0.0005` / `0.001` WP cost and `0.0025`–`0.01` BB loss, plus full end-to-end config coherence) |

---

## 2. Legal Baseball State Engine (`engine.py`)

Rather than approximating baseball rules, every game state and play transition enforces exact physical legality. An immutable `State` stores `(inning, bottom, d, outs, bases, scheduled, auto, home_bats_first)`, where `d = home - away`, `bases` is a 0–7 bitmask (`1B=1, 2B=2, 3B=4`), `scheduled` supports both 9- and 7-inning games, and `auto` tracks whether the extra-inning automatic runner begins on second (`mask=2`). Innings and score margins are never artificially clipped.

Each possible turn outcome is represented as a `Branch(p, runs, outs_after, bases_after, completes_pa, outcome, contact_type, third_out_force, batter_out_before_first, last_play_runs, prior_components)` validated for:
- Total probability within `1e-10` of 1 (invalid probabilities fail explicitly rather than being clipped or renormalized).
- Runner conservation: available runners equal occupied bases plus 1 if the plate appearance completes; credited runs + newly recorded outs + remaining runners must conserve supply on ordinary live plays.
- Force / batter-before-first third-out rules: a force third out or batter retired before first on the final component disallows a run on that component while preserving legally credited runs from earlier components in the turn.
- Exact walk-off and terminal rules in `advance(state, branch)`: a winning run in the final half terminates immediately (`WP = 1.0` or `0.0`, bypassing the ML win model), non-HR walk-offs cap credited runs at the winning run, and walk-off home runs credit all runners plus the batter.

---

## 3. Natural Hitter Outcome Model (`ConditionalHOAModel`)

Each hitter's natural approach (HOA) is modeled over exclusive **`primary_outcome|contact_type`** targets (19 primary outcomes × 8 contact categories, with non-contact events—`strikeout`, `walk`, `intentional_walk`, `hit_by_pitch`, `interference`, `strikeout_safe`, and `non_pa`—normalized to `unknown` contact). Multi-out plays preserve their exclusive primary label (for example, a strikeout-throw-out remains `strikeout`, while the joint destination carries the extra out).

### Dirichlet–Multinomial Count Prior (`models/core.py`)
To stabilize small player samples, `fit_count_prior` estimates a shared **Dirichlet–Multinomial** prior vector $\alpha = (\alpha_1, \dots, \alpha_K)$ across all MLB hitters by maximizing the exact count marginal log-likelihood:

$$\ell(\alpha) = \sum_i \left[\log\Gamma(A) - \log\Gamma(A + N_i) + \sum_k \big(\log\Gamma(\alpha_k + n_{ik}) - \log\Gamma(\alpha_k)\big)\right]$$

where $A = \sum_k \alpha_k$, using the exact analytic digamma gradient $\frac{\partial \ell}{\partial \alpha_k} = \sum_i [\psi(A) - \psi(A+N_i) + \psi(\alpha_k + n_{ik}) - \psi(\alpha_k)]$ optimized in log-space via `L-BFGS-B` (`1e-6 <= alpha_k <= 1e6`).

### Past-Only Pitcher Quality & Hierarchical Context Pooling (`models/outcomes.py`)
Pre-decision opponent pitcher quality is defined as `K_rate - BB_rate - 2 * HR_rate`, shrunk toward a 200-turn prior `(0.225, 0.085, 0.032)` (prior quality `0.076`) using **strictly prior calendar days** (`allow_exact_matches=False`, excluding same-day games). Quality is discretized into 5 bins at `[0, 0.05, 0.10, 0.15]`.

Switch hitters (`B`) resolve opposite the pitcher's hand. In the full contextual model, each cell is `(resolved_batter_hand, pitcher_hand, quality_bin, outs, bases)`. Letting $g_k = \alpha_k / A$, hitter baseline $b_{ik} = (n_{ik} + \alpha_k)/(N_i + A)$, and league context rate $c_{ck} = (n_{ck} + \alpha_k)/(N_c + A)$, the model combines player baseline and context multiplicatively and shrinks toward the player's own same-context counts with pooling strength $\lambda$:

$$t_{ick} = \frac{b_{ik} c_{ck} / g_k}{\sum_h b_{ih} c_{ch} / g_h}, \qquad \widetilde{p}_{ick} = \frac{n_{ick} + \lambda t_{ick}}{N_{ic} + \lambda}$$

An explicit structural mask then removes physically impossible classes (such as GIDP with 2 outs or an empty first base, or a sac fly with 2 outs or empty bases) and renormalizes over legal support. On 2024 validation, four candidates (simple platoon $\lambda=100$ vs. contextual $\lambda \in \{30, 100, 300\}$) are compared; added complexity is adopted only if log loss improves by more than `0.0005` without worsening Brier score.

---

## 4. Joint Destination Model (`JointTransitionModel`)

Rather than modeling runs independently of outs and base advancement, `JointTransitionModel` estimates the **complete joint destination distribution** `P(runs, outs_after, bases_after, completes_pa, third_out_force, batter_out_before_first, last_play_runs, prior_components | outs, bases, primary, contact)`.

Exact cells `(outs, bases, primary|contact)` shrink toward parent cells `(outs, bases, primary)` with a fixed pseudo-count strength of 20:

$$P(j \mid s, k) = \frac{n_j + 20\, m_j / \sum_h m_h}{\sum_h n_h + 20}$$

Incompatible destinations (such as a walk-off-censored play that does not conserve runners in an ordinary live inning) are filtered out per query rather than silently included. When a rare cell lacks empirical parent support, only three deterministic baseball-rule fallbacks are permitted (ordinary K, HR scoring all runners plus batter, and forced walk/IBB/HBP/interference advancement); all other unsupported cells raise `UnsupportedTransition`. Called-game terminal records are excluded from destination estimation so shortened games do not distort play-transition probabilities.

---

## 5. Score-Monotone Win Probability Models (`MonotoneWinModel`)

Known terminal states (walk-offs, skipped final halves, and game-ending outs) receive exact `0` or `1` values before any learned model is called. For live states, the model uses **19 standardized pre-decision features** in fixed order:

| Indices | Features | Formula / Meaning |
| --- | --- | --- |
| 0–2 | `score_diff`, `score_per_time`, `signed_log_score` | $D$, $D/\sqrt{R+1}$, $\text{sign}(D)\log(1+\lvert D\rvert)$ — **monotone nondecreasing in home lead** |
| 3–4 | `bottom`, `batting_home` | Half indicator $B$ and home-batting indicator |
| 5–6 | `outs`, `batting_outs` | Live outs $O$ and signed $H \cdot O$ ($H=+1$ home batting, $-1$ away) |
| 7–12 | `first`..`third`, `batting_first`..`batting_third` | Base indicators $F, T, U$ and signed $H\cdot F, H\cdot T, H\cdot U$ |
| 13–14 | `regulation_halves_remaining`, `extra_depth` | $R = \max(0, 2(S-I)+2-B)$ and $\log(1+\max(0, I-S))$ |
| 15–18 | `scheduled`, `automatic_runner`, `home_bats_first`, `modern_rules` | Rule flags (`modern_rules` = year $\ge 2020$) |

Two score-monotone candidate families are evaluated strictly on 2024 validation:
1. **Monotone L2 Logistic Regression:** Custom `L-BFGS-B` with nonnegative constraints on the first three score coefficients (`l2=1`).
2. **Monotone Histogram Gradient Boosting (`HistGradientBoostingClassifier`):** `+1` monotonicity constraints on the first three score features and `0` on the remaining columns.

The tree model replaces logistic only if 2024 log loss improves by more than `0.0005` without worsening Brier score (it won selection). Score monotonicity is verified across a **4,800-pair grid** (margins −20 to +20 across innings 1, 8, 9, 10, 15, both halves, all outs, and key base masks) with **0 reversals**.

---

## 6. Absorbing Markov Chains: Half-Inning Runs, Extra Innings & 12-Count Foul Loops

Both HOA and every candidate adjustment share the same future continuation after the current turn—changing one batter's approach alters only that turn, not the rest of the lineup.

### Half-Inning Run PMFs (`HalfInningContinuation`)
Fitted on complete, non-walk-off historical halves (so walk-off stopping is not conflated with ordinary three-out halves), let $Q_r[i,j]$ be the probability of emitting $r$ runs and moving to live state $j$, and $a_r[i]$ the probability of emitting $r$ runs and ending the half/game. With $Q = \sum_r Q_r$ and immediate expected runs $g_i$:

$$(I - Q)m = g, \qquad (I - Q_0)f_k = a_k + \sum_{r=1}^{\min(k, r_{\max})} Q_r f_{k-r}$$

A single LU factorization of $I - Q_0$ computes exact probabilities `f_0..f_20` together with the exact unresolved tail probability (`>=21` runs) and exact tail first moment $m - \sum_{k=0}^{20} k f_k$ (never approximating the tail with a bucket midpoint). For walk-off-censored final halves, the remaining score deficit is embedded in the state so the winning run absorbs immediately. Combining turn runs with future half distributions gives exact `P(exactly 1 run)`, `P(at least 1 run)`, and expected half runs—preserving the distinct downstream value of walks, strikeouts, sacrifice flies, and singles.

### Transparent Stationary Full-Game Reference (`LeagueWinContinuation`)
As an independent baseline alongside the learned win model, `LeagueWinContinuation` convolves uncensored half-inning run PMFs across all remaining regulation innings (and extra innings beginning with `mask=2` under automatic-runner rules). If one complete extra inning yields home-win probability $p$, tie probability $t$, and unresolved tail mass $u$, the infinite extra-inning cycle has exact analytical bounds $\big[\frac{p}{1-t}, \frac{p+u}{1-t}\big]$ (required width $\le 10^{-6}$).

### 12-Count Absorbing Pitch Solver (`policy/counts.py`)
In this six-event model, an ordinary two-strike foul leaves the count unchanged, so a plate appearance has no fixed maximum length. The foul event does not model the special rules for a foul bunt or a caught foul tip separately. `policy.counts.absorb` constructs the exact $12 \times 12$ continuing transition matrix $Q$ and $12 \times 4$ terminal matrix $R$ (`strikeout`, `walk`, `hbp`, `fair_contact`) from any 6-event pitch simplex (`ball`, `called_strike`, `miss`, `foul`, `hbp`, `fair`) and solves $(I - Q)^{-1}R$ directly, resolving all foul loops cleanly.

---

## 7. Contact–Power Pricing, Neutral Quantifiers & Same-Dose Stress

### Break-Even Prices, Full Run Distributions & Configurable `bb_loss` (`valuation/prices.py`, `valuation/neutral.py`, `policy/actions.py`)
For a turn removing $dK$ of ordinary strikeout probability, $dH$ of home-run probability, and $dB$ of walk probability and reallocating all mass to a conditional replacement mix (ordinary non-HR contact, air contact including popups, or ground contact):

$$\Delta_{\text{gross}} = dK \cdot (V_{CK} - V_K) - dH \cdot (V_{HR} - V_{CH}) - dB \cdot (V_{BB} - V_{CB}), \qquad r^* = \frac{V_{HR} - V_{CH}}{V_{CK} - V_K} \;\;(\text{when } V_{CK} > V_K)$$

Under proportional shifts ($dK = \alpha p_K$, $dH = \beta p_{HR}$), the relative break-even hurdle becomes $\alpha/\beta > r^* (p_{HR}/p_K)$. Every priced query exports full remaining-half run distributions (`P(0)`, `P(1)`, `P(2+)`, `P(3+)`, `P(≥1)`, tie/win tail probabilities, and `E[runs]`), pre-turn `p_ibb`, supported branch mass, explicit weak-contact and legally supported GDP recipient values, and both absolute and relative donor shares (`relative_k_share`, `relative_hr_share`). Mechanical hypotheses (`shorten_preserve_plane`, `shorten_flatten_plane`) are exported separately from replacement contact laws (`ordinary`, `air_including_popups`, `ground`).

`configs/actions.json` defines **54 hypothetical dose candidates** (3 contact pathways × 9 absolute doses `[1, 2, 4] pp K × [0.25, 0.5, 1.0] pp HR` and 9 proportional doses `[5%, 10%, 20%]` of baseline K and HR). In `strategy-v7`, any configured `bb_loss` flows coherently through every WP, run-distribution, state-map, neutral-schedule, and selected-`Action` dose-ID calculation (`Action.dose_id`), while the archived fixture equivalence check independently verifies `k=0.02, hr=0.005, bb=0` against the original joint-branch engine (`1.1e-16` WP).

Separately, `valuation/neutral.py` evaluates each hitter's contextual HOA distribution across all 24 uncensored base/out cells under both a historically frequency-weighted common schedule (`common_historical_24`) and a uniform stress (`common_uniform_24`), respecting structural zeros (illegal GIDP/sac-fly states) and tracking exact covered weight without renormalization. `neutral_endpoints.csv` exports all **6 endpoints** (`{ordinary, ground} × {100%, 75/25, 75/10}`) across all three references so every neutral quantifier is audited directly:
- For the standardized shortlist, a strict sacrifice requires `max_neutral < -EPS` across all 6 endpoints under both `legacy` and `common_hist` (with full 24-cell support).
- A `general_offensive_improvement_hypothesis` classification strictly requires `min_neutral >= -EPS` across all 6 endpoints under *both* `legacy` and `common_hist` (with finite support). Any positive-WP matchup with mixed neutral signs across endpoints or reference disagreement maps explicitly to `neutral_reference_or_contact_sensitive`.

### Expanded 648-Query Roster, Hand-Specific Exposure & Same-Dose Joint Stress (`policy/queries.py`, `policy/stress.py`, `policy/case_matrix.py`)
Without editing frozen `results/queries.parquet` (378 queries), `policy/queries.py` adds 5 additional state families to form **648 standardized matchups** (`27 hitters × 2 hands × 12 state families`, `54` per family). Comparable 2025 exposure is joined strictly on **`(hitter_name, state_family, throws)`** from pre-turn `decisions_2025.parquet` (recording hand-specific and combined-hand counts unambiguously, asserting `"L"`/`"R"` inside all 12 comparable families and `"L"`/`"R"`/`"U"` globally).

`policy/stress.py` evaluates individual sensitivities (`contact_quality_stress.csv`, `walk_loss_stress.csv`, `ibb_and_calibration_sensitivity.csv`) **and** runs `run_same_dose_joint_sensitivity(...)` (`case_candidate_joint_stress.csv`, `case_candidate_joint_stress_summary.csv`), repricing the baseline conditional candidates and actual survivors directly under both frozen and 2024 prior-only 3-family calibrated HOA models (`calibrated_hoa_wrapper`), both tree and stationary continuations, both ordinary and ground contact mixes, all three high-delivery mixtures (`100%`, `75/25`, `75/10`), both `unconditional` (`opp=1`) and `conditional_nonibb` (`opp=1 - p_ibb`) denominators, and simultaneous `(weak_share, bb_loss, attempt_cost)` stresses at both `2_05` (`0.02/0.005`) and `4_1` (`0.04/0.01`) doses:

$$\Delta_{\text{gross}, M} = \text{opp}\cdot\Big[d\cdot k\big((1-w)K_M + w\,K^{\text{weak}}_M\big) - (d+a)\cdot h\,H_M - d\cdot b\,B_M\Big]$$

with `net_WP = gross_WP - cost` charged once (preserving exact zero non-WP change in null response). Combined stress is attached as a transparent priority layer on `case_decision_matrix.parquet/.csv` and `player_decision_summary.csv` without overwriting the baseline `31` conditional candidates or claiming empirical joint delivery probabilities.

The baseline standardized shortlist combines the strict endpoint checks with both neutral reference tests. The subsequent combined stress recalculates the event-based neutral change using the formula above. It does not recalculate both 24-cell schedules under every shock. A pass in this exercise therefore does not establish robustness to every combination of neutral reference and stress.

### Conditional Delivery Mixtures, Tolerance-Aware Ranking & Continuous HiGHS LP (`policy/delivery.py`, `policy/pipeline.py`, `policy/continuous.py`)
Because real-game delivery probabilities are unobserved, `policy.delivery` evaluates explicit delivery mixtures where `p_delivered + p_null + p_adverse = 1`:

$$\mathbb{E}[\Delta W_{\text{net}}] = p_{\text{delivered}}\,g + p_{\text{adverse}}\,a - c_{\text{attempt}}, \qquad p^*_{\text{adverse}} = \frac{(1 - p_{\text{null}})g - c_{\text{attempt}} - \tau}{g - a}$$

All threshold comparisons and sign checks apply **`EPS = 1e-12`** via one shared `expected_net_gain` helper across `policy/pipeline.py`, `evaluation/release.py`, and `scripts/stress_test.py`. `policy/pipeline.py` outputs both `conditional_policy.parquet` (WP-maximizing) and `strict_sacrifice_policy.parquet` (strict-sacrifice-first), while `policy/continuous.py` uses **SciPy HiGHS (`linprog`)** with explicitly typed constraint rows (`tree_wp`, `stationary_wp`, `p1`, `negative_neutral`—never inferred from numerical right-hand sides, so `threshold = 0` works cleanly), computing gross structural optima once before applying single-charged attempt-cost sweeps.

`evaluation/release.py` independently reconstructs every WP and strict-sacrifice decision directly from `candidate_responses.parquet`, every neutral endpoint min/max and all 648 `_classify_case_row` classifications from `neutral_endpoints.csv`, every hand-specific exposure count directly from `results/decisions_2025.parquet`, and every same-dose joint stress aggregation from `case_candidate_joint_stress.csv`. Local HTML/figure renders (`visualization/report.py`) write strictly to `work/reports/<run_id>/` so running `make report` never overwrites the hash-verified files in `reports/`.

---

## 8. Bat-Tracking Adjustability & Empirical Bayes Pooling (`mechanics/estimate.py`)

Across all **1,424,426 regular-season pitch opportunities in 2024–2025** (`679,286` context-valid swings across 786 players), I compared early-count (0–1 strikes) vs. two-strike `bat_speed` (mph), `swing_length` (feet), and `attack_angle` (degrees). Takes retain structurally missing mechanics (never imputed as zero), and MLB's "competitive swings" filter is deliberately avoided because it selects a hitter's fastest swings and would introduce selection bias when studying intentional deceleration. Tracking missingness is audited separately across misses, fair contact, and fouls.

Pitch locations are mirrored by batter handedness (`relative_x`) and vertically normalized by each hitter's strike zone `(plate_z - sz_bot) / (sz_top - sz_bot)`. Three descriptive context-adjustment estimators are compared:
1. **Exact stratification:** Matches on `(balls, pitch_family, x_bin, z_bin, release_speed_bin, pfx_x_bin, pfx_z_bin, stand, p_throws)` using development-only median speed/movement edges (requiring $\ge 2$ tracked swings per group per bin).
2. **Coarse matching:** Matches on `(balls, pitch_family, x_bin, z_bin, stand, p_throws)`.
3. **Cross-fitted Overlap Weighting:** Fits an L2-regularized logistic propensity model $e(X) = P(\text{two-strike} \mid X)$ with **degree-2 splines (4 knots)** plus categorical context and player effects (3 game-grouped folds in 2024; 2024-only fit applied to 2025), weighting two-strike swings by $1 - e(X)$ and early swings by $e(X)$. Convergence is enforced inside **every cross-fit fold** as well as the full fit, and solver parameters, fold iterations, platform, and thread settings are saved in `mechanics_summary.json`.

Support requires ESS $\ge 30$ per group, $\ge 30\%$ coverage, $\ge 10$ independent games, and residual standardized covariate differences $\le 0.25$. Uncertainty uses joint game-cluster linearization conditional on fixed weights. Finally, a **Normal–Normal Empirical Bayes** model estimates the league mean and nonnegative between-player variance from 2024 contrasts, shrinks each hitter's 2024 contrast toward the precision-weighted mean, and evaluates pooled, unpooled (own-2024), and partially pooled forecasts on 2025 MSE and 90% predictive interval coverage across the league, all 27 cohort hitters, and the 23 cohort hitters passing support in both years (`cohort_supported_both_years`).

---

## 9. Paired Game-Block Bootstrap (`bootstrap.py`, `uncertainty.py`)

To quantify sampling uncertainty without selection bias, the paired bootstrap freezes all hyperparameters, model families, target vocabularies, and query definitions, then resamples whole games with replacement within calendar-year strata (**200 draws**, `SeedSequence(20261217)`, 0 failed draws). In every draw, the exact same game multiplicities jointly refit all modeled stages:
- Dirichlet–Multinomial count prior and hitter/context counts
- Strictly past-only pitcher quality history
- Joint destination counts and common-reference half-inning counts
- Feature standardization and the selected monotone GBDT win model (expanding integer multiplicities into repeated observations so histogram binning and minimum-leaf rules match the actual resampled dataset)

No maximization or model re-selection occurs inside a draw, and signed negative contrasts remain negative. Separate uncertainty scopes—1,000–3,000 Poisson game-weighted historical-price draws, 1,000 matched-swing draws, and fixed-weight mechanics linearization—are kept strictly separate.

---

## 10. Measuring Causal Delivery: Randomized Practice-Trial Design (`evaluation/practice.py`)

Observational two-strike splits reveal how hitters adjust mechanically, but they cannot establish what happens when a coach assigns a voluntary instruction in a game (timing, pitch recognition, swing selection, and fatigue all shift with count). To bridge that gap, `evaluation/practice.py` defines a controlled practice-trial protocol targeting the shorter, flatter swing pathway (the only pathway with repeated 2024 half-window support, 6/27 hitters):

- **Blocked randomization (`assign`):** Randomizes assigned instructions vs. usual approach within `player × session × count × pitch-design` blocks using positional indexing (safe under arbitrary DataFrame indices), rejects empty frames and singleton blocks (`n < 2`), and randomly allocates any odd slot fairly between treatment and control.
- **Intention-to-Treat analysis (`analyze`):** Validates complete non-null block identifiers and requires both treatment arms inside every recorded block. Retains every assigned pitch—including takes, misses, fouls, tracking failures, and noncompliance—estimating a block-adjusted ITT contrast with session-cluster variance (returning `unresolved_missing_outcomes` instead of silently dropping missing records).
- **Power simulation & scope (`simulate_power`):** Runs illustrative Monte Carlo trials over baseline per-pitch fair-contact rate, delivered effect size, adherence, and session variation (`configs/practice.json`, saved in [practice_power.csv](../results/strategy-v7/practice_power.csv))—showing, for example, that at 200 replicates, detecting a 4 pp delivered fair-contact effect at 75% adherence across 6 players requires roughly 32 sessions per player (7,680 pitches) for ~80.5% power (MC SE 0.028; 27.5% power for a 2 pp effect). That 80.5% figure measures **per-pitch fair contact only** and does not establish statistical power for joint turn-level K, HR, and walk responses. Before finalizing a live sample size, teams should run at least 2,000 replicates near the boundary (including null-effect, fatigue, carryover, and missing-tracking checks) and design the pilot around **complete, randomly assigned plate appearances**.

---

## Code Layout

| Module | Responsibility |
| --- | --- |
| `models/` (`core`, `outcomes`, `transitions`, `win_probability`, `bundle`, `refit`, `training`, `evaluation`) | Dirichlet–Multinomial outcome model, joint destinations, monotone GBDT/logistic win models, and frozen refitting |
| `engine.py`, `frontiers.py`, `contrasts.py` | Legal baseball state advancement, LU-solved absorbing run PMFs, stationary extra innings, and HiGHS LP envelopes |
| `valuation/` (`prices`, `neutral`) | Frozen conditional contact–power prices, full remaining-half run distributions, break-even targets, and common 24-cell neutral schedules |
| `policy/` (`actions`, `delivery`, `counts`, `continuous`, `queries`, `stress`, `case_matrix`, `pipeline`, `certification`) | 54-dose scenario grid, expanded 648 standardized queries, typed continuous HiGHS LP with single-charged cost sweeps, same-dose joint stress suite, 27-player conditional case decision matrix, and 12-count foul-loop solver |
| `mechanics/` (`data`, `estimate`) | League Statcast tracking derivative, exact/coarse/overlap weighting, per-fold convergence checks, game-cluster intervals, and Empirical Bayes transfer |
| `bootstrap.py`, `uncertainty.py`, `capacity.py` | 200-draw paired full-pipeline bootstrap and conservative reference certification gate |
| `evaluation/` (`policy`, `practice`, `reference`, `release`) | Transformed fixed-response intervals, blocked practice-trial ITT/power simulator, and full decision/exposure/neutral/stress reconstruction release validation |
| `scripts/compare_objectives.py`, `scripts/stress_test.py`, `scripts/continuous_stress.py`, `scripts/build_presentation.py` | Standalone independent verification of objective separation, config-driven dual-model stress tests, continuous HiGHS LP bounds, and live `.pptx` deck generation |
| `studies/`, `artifacts.py`, `visualization/` | Historical benchmark studies, SHA-256 immutable run manifests, and local isolated report rendering (`work/reports/<run_id>/`) |

The unit and contract tests in `tests/` execute directly against the production modules to verify walk-off/termination rules, runner conservation, force third outs, extra-inning automatic runners, foul-loop absorption, suspended-game temporal separation, score monotonicity, zero-threshold LP feasibility, single-charged monotone cost sweeps, `bb_loss` configuration coherence, neutral-classification quantifiers, hand-specific exposure, same-dose joint stress counts, infeasible-null handling, preserved `strategy-v6` integrity, PowerPoint deck sync, tolerance-aware objective separation, tamper detection in release checks, local-render isolation, practice block randomization, and bootstrap refit equivalence.
