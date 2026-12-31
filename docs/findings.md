# Findings

This report summarizes the empirical findings of `strategy-v7`—covering historical game-state pricing, full remaining-half run distributions, the expanded 648-matchup standardized roster across all 27 hitters, hand-specific actual 2025 exposure, neutral-reference quantification across all 6 endpoints, same-dose joint stress testing (weak contact, walk loss, attempt cost, and calibrated non-IBB opportunity scaling), Statcast bat-tracking adjustability, and local model validation. The prior `results/strategy-v6/` build is retained untouched as a reproducibility fixture.

Two explicit guardrails apply throughout:

1. **Conditional case recommendation vs. operational certification:** The case prompt asks when each of the 27 hitters should reasonably *consider* trading power for contact given game state and observed evidence of adjustability. That conditional answer is published in [case_decision_matrix.csv](../results/strategy-v7/case_decision_matrix.csv) and [player_decision_summary.csv](../results/strategy-v7/player_decision_summary.csv). Separately, **operational certification stays on HOA (usual approach)** across all 17,204 starts because observational MLB data do not record assigned coaching cues or prove causal plate-appearance delivery.
2. **Retrospective evaluation scope:** Frozen models fit on data through 2024 and are evaluated on 2025. Because both 2024 and 2025 were examined during project iteration, `strategy-v7` comparisons are labelled retrospective research reuse rather than a clean prospective trial.

---

## 1. How Game State Changes the Value of Contact

Across **1,547,527 historical batting turns** in complete pre-final halves (2015–2024; 382,087 adjacent half-score links agreeing, 63 incomplete starts excluded), the break-even question asks: **how many ordinary strikeouts must be eliminated per home run sacrificed to break even in team win probability?**

With **one out and a runner on third alone**, replacing removed strikeouts and home runs with the historical cell-conditional non-HR contact mix shifts the break-even price by more than **13×**:

| Situation (1 out, runner on 3rd) | K saved per HR lost | 90% game-bootstrap interval | Strict sacrifice range |
| --- | ---: | --- | --- |
| Bottom 9th, tied | **0.51** (0.508) | 0.48–0.54 | (0.51, 5.47) |
| Top 9th, tied | **0.85** (0.849) | 0.81–0.89 | (0.85, 5.47) |
| Top 3rd, tied | **1.92** (1.921) | 1.80–2.05 | (1.92, 5.47) |
| Bottom 9th, down 1 | **1.97** (1.971) | 1.87–2.08 | (1.97, 5.47) |
| Bottom 9th, down 2 | **6.68** (6.677) | 5.83–7.82 | None |

*(Source: [state_frontiers.csv](../results/case/state_frontiers.csv) across all 1,440 scenarios and [price_uncertainty.csv](../results/case/price_uncertainty.csv). A strict one-run sacrifice requires positive net WP gain, higher remaining-half `P(exactly 1 run)`, and lower neutral offensive run value.)*

### Full Remaining-Half Run Distributions & Negative Control

Because win probability depends on the entire scoring distribution—not just `P(exactly 1)`—`strategy-v7` prices full `P(0)`, `P(1)`, `P(2+)`, `P(3+)`, `P(≥1)`, and tie/win tails directly from the absorbing half-inning engine ([full_distributions_examples.csv](../results/strategy-v7/full_distributions_examples.csv)). Holding the exact same **−4 pp K / −1 pp HR ordinary-contact exchange** fixed for **Lawrence Butler** (full delivery, zero cost):

| Lawrence Butler matchup | Metric | HOA | WCA (−4 / −1) | Change |
| --- | --- | ---: | ---: | ---: |
| **Aug 26, tie B10, 1 out, 2nd & 3rd** | `P(0 remaining runs)` | 37.93% | 36.43% | −1.50 pp |
| Same | `P(exactly 1 run)` | 57.08% | 59.63% | **+2.54 pp** |
| Same | `P(2+ runs)` | 4.99% | 3.95% | −1.04 pp |
| Same | **Tree WP** | **83.26%** | **83.90%** | **+0.643 pp** |
| **B9, down 2, 1 out, runner on 3rd, RHP** *(Negative control)* | `P(0 remaining runs)` | 36.03% | 34.51% | −1.52 pp |
| Same | `P(exactly 1 run)` | 44.86% | 46.87% | **+2.01 pp** |
| Same | `P(2+ runs)` | 19.11% | 18.62% | −0.49 pp |
| Same | **Tree WP** | **14.29%** | **14.09%** | **−0.198 pp** |

The down-two control shows why `P(exactly 1)` alone cannot guide strategy: shifting probability into a single run *reduces* multi-run upside when the team needs two runs to tie, lowering win probability by **−0.198 pp**. In the tied bottom-10th state, by contrast, any legally credited run wins immediately (the 4.99% → 3.95% residual `P(2+)` reflects legally credited multi-run walk-off home runs), so reducing `P(0)` by 1.50 pp raises WP by **+0.643 pp**.

### Contact Quality & Double-Play Risk

![Contact–power break-even points](../reports/figures/break_even_by_state.png)

Replacement contact quality heavily shapes the hurdle. With **one out and third occupied alone** in a tied bottom 9th, the historical break-even ratio shifts from **0.44** (fly-ball replacement) to **0.51** (ordinary contact) to **0.71** (ground-ball replacement). With **runners on first and third and one out** in a tied bottom 9th, double-play risk widens the gap further: **0.50** (non-HR fly balls) vs. **0.69** (ordinary contact) vs. **1.23** (ground balls). *(Note: in the player-level action grid, the `air` sensitivity includes `fly_ball`, `line_drive`, and `popup`, labeled explicitly as `air_including_popups` to distinguish it from the historical fly-ball-only recipe.)*

### Neutral Reference-Schedule & Endpoint Quantifiers (`neutral_endpoints.csv`)

The historical league neutral cutoff is **5.472 K/HR** under empirical 24-cell state frequencies (442/720 open strict windows) versus **3.769 K/HR** under equal `1/24` uniform weights (320/720 open windows; verified in [neutral_league_cutoffs.json](../results/strategy-v7/neutral_league_cutoffs.json)).

For every standardized matchup and priority actual start, `strategy-v7` evaluates **all 6 neutral endpoints** (`{ordinary, ground} × {100%, 75/25, 75/10}`) across three neutral references—`legacy_event_weighted`, `common_historical_24`, and `common_uniform_24`—tracking full 24-cell coverage without silent renormalization ([neutral_endpoints.csv](../results/strategy-v7/neutral_endpoints.csv), [neutral_reference_comparison.csv](../results/strategy-v7/neutral_reference_comparison.csv)):

- **100% agreement between legacy and common historical 24-cell schedules on strict passes:** All **144/144** standardized strict 4/1 passes, all **31/31** repeater passes, and all **4/4** actual priority starts have complete 24-cell coverage (`1.0`) and stay strictly negative across all 6 endpoints under both `legacy_event_weighted` and `common_historical_24`.
- **Corrected neutral-improvement quantifier (`0` mislabeled rows):** Requiring nonnegative *minimum* neutral across all 6 endpoints under both `legacy` and `common_hist` assigns **0** standardized matchups to `general_offensive_improvement_hypothesis`. The **179** positive-WP matchups whose neutral sign flips across contact/delivery endpoints (174 mixed under legacy) or disagrees across references (5 Teoscar Hernandez vs. RHP rows nonnegative under legacy but strictly negative under common historical) are classified transparently as **`neutral_reference_or_contact_sensitive`**.
- **Sensitivity under equal `1/24` uniform weighting:** Weighting rare multi-runner states equally retains strict negativity across all 6 endpoints on **52/144** standardized passes (**6/31** repeaters: **Matt Olson** 4, **Adolis Garcia** 2) and **2/4** actual priority starts (Butler `TBA202506300:068` and Garcia `TEX202506270:087`), while ordinary-contact neutral turns barely positive on Butler's Aug 26 (`+0.00002` runs/turn) and Sep 10 (`+0.00029`) turns.

---

## 2. Expanded 12-Family Standardized Roster (648 Matchups Across All 27 Hitters)

To separate **conditional suitability** from **one-season schedule exposure**, `strategy-v7` preserves the archived 378-query benchmark (`results/queries.parquet`, untouched) and evaluates **5 additional late-leverage state families** (270 expanded matchups → **648 total**, 54 per state family) across both ordinary and ground contact and both tree and stationary Markov continuations ([state_decision_map.csv](../results/strategy-v7/state_decision_map.csv)).

**Practical threshold vs. zero break-even:** The **+0.30 pp WP** hurdle is a pragmatic decision screen rather than a rule from the case prompt. At the strict zero break-even (`> 1e-12` across all 12 endpoints), **321 of 648** standardized matchups qualify at *both* `−2/−0.5 pp` and `−4/−1 pp` (because both doses share the same 4:1 K/HR ratio). Applying the +0.30 pp screen separates the two strengths cleanly: **8 of 648** pass at `−2/−0.5 pp` (**2** among the six repeated-mechanics hitters) versus **144 of 648** at `−4/−1 pp` (**31** among the six repeaters, **15** surviving combined conservative stress).

| State family (54 matchups each) | Set | Median worst WP, −2/−0.5 full (pp) | Strict −4/−1 all-12 / 54 | Repeaters −4/−1 / 12 | Combined stress repeaters / 12 | Neg. neutral (leg+hist / unif) | 2025 starts (both hands) | State category |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Tied B9, 2nd & 3rd, 1 out | Expanded | **+0.389** | 35 | 7 | **2** | 35 / 18 | 3 | Primary conditional WCA window |
| Tied B9, 3rd, 1 out | Archived | **+0.356** | 22 | 4 | **1** | 22 / 18 | 5 | Primary conditional WCA window |
| Tied B9, 1st & 3rd, 1 out | Archived | **+0.321** | 48 | 12 | **11** | 54 / 18 | 5 | Primary conditional WCA window |
| Tied T9, 3rd, 1 out | Expanded | **+0.285** | 21 | 4 | **0** | 22 / 18 | 0 | Primary conditional WCA window |
| Down 1 B9, 1st & 3rd, 1 out | Expanded | **+0.176** | 18 | 4 | **1** | 54 / 18 | 2 | Borderline / DP-sensitive exception |
| Tied T10, 3rd, 1 out | Archived | +0.202 | 0 | 0 | 0 | 22 / 18 | 6 | Small positive below hurdle |
| Down 1 B9, 3rd, 1 out | Expanded | +0.198 | 0 | 0 | 0 | 22 / 18 | 2 | Small positive below hurdle |
| Tied B9, 3rd, 2 outs | Archived | +0.079 | 0 | 0 | 0 | 54 / 18 | 3 | Small positive below hurdle |
| Early control (T3, 3rd, 1 out) | Archived | +0.057 | 0 | 0 | 0 | 22 / 18 | 20 | Small positive below hurdle |
| Tied B9, 2nd, 1 out | Expanded | +0.025 | 0 | 0 | 0 | 54 / 18 | 6 | Small positive below hurdle |
| Down 2 B9, 3rd, 1 out | Archived | **−0.112** | 0 | 0 | 0 | 22 / 18 | 0 | Negative value — retain HOA |
| Tied B9, bases empty, 1 out | Archived | **−0.182** | 0 | 0 | 0 | 54 / 18 | 15 | Negative value — retain HOA |

*(Note: The median WP column uses the `−2/−0.5 pp` full-delivery dual-contact/dual-model dose, whereas the strict pass counts use the `−4/−1 pp` all-12-endpoint dose. Hand-specific comparable 2025 starts across the 12 templates sum cleanly to **67** across both hands; e.g., Lawrence Butler's tied-last 2nd & 3rd exposure is `0` vs. LHP and `1` vs. RHP. Preserved 200-draw paired game-block bootstrap intervals from `uncertainty_draws.parquet` apply strictly to the archived 378 queries at the fixed −2/−0.5 pp ordinary dose; expanded matchups and −4/−1 stresses are explicitly flagged as point sensitivities.)*

At the smaller **−2 pp K / −0.5 pp HR** dose, **8 of 648** matchups pass overall and **2** belong to confirmed repeaters — making them the most realistic **low-dose practice targets**:
- **Adolis Garcia** vs. RHP, tied bottom 9th, runners on 2nd & 3rd, 1 out: baseline worst-case net WP **+0.316 pp** (8.8% relative K cut, 11.7% relative HR cut; continuous LP min K = **1.89 pp**). Exposed to weak contact (**+0.292 pp** under 25% weak) and calibrated non-IBB risk (**+0.159 pp**, still strictly positive; **+0.110 pp** under all combined stresses).
- **Oneil Cruz** vs. RHP, tied bottom 9th, runners on 1st & 3rd, 1 out: baseline worst-case net WP **+0.303 pp** (7.9% relative K cut, 14.0% relative HR cut; continuous LP min K = **1.93 pp**). Exposed to weak contact (**+0.274 pp** under 25% weak) and calibrated non-IBB risk (**+0.234 pp**, still strictly positive; **+0.181 pp** under all combined stresses).

### Complete 27-Hitter Conditional Decision Table (`player_decision_summary.csv`)

Every one of the 27 case hitters receives a reasoned conditional tier, combined-stress survival count, observed mechanics profile, and actual 2025 exposure record (while operational certification remains on HOA for all 27):

| Hitter | Case tier | Adjustability grade | Std −4/−1 (/24) | Combined stress (/24) | Std −2/−0.5 (/24) | Passing worst WP (pp) | 2025 starts | 2025 survivors (base / comb) | 2024 swing Δ (len / ang) | 2025 len Δ |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |
| **Oneil Cruz** | Priority conditional | Repeated + 2025 confirmed | 7 | **3** | **1** | +0.337 to +0.607 | 545 | 0 / 0 | −0.49 ft / −4.2° | −0.38 ft |
| **Lawrence Butler** | Priority conditional | Repeated + 2025 confirmed | 6 | **3** | 0 | +0.306 to +0.527 | 632 | **3 / 1** | −0.24 ft / −2.8° | −0.23 ft |
| **Matt Olson** | Priority conditional | Repeated + 2025 confirmed | 6 | **1** | 0 | +0.309 to +0.549 | 724 | 0 / 0 | −0.22 ft / −3.7° | −0.31 ft |
| **Adolis Garcia** | Priority conditional | Repeated + 2025 confirmed | 4 | **2** | **1** | +0.368 to +0.633 | 550 | **1 / 0** | −0.32 ft / −2.2° | −0.23 ft |
| **Teoscar Hernandez** | Priority conditional | Repeated + 2025 confirmed | 2 | **2** | 0 | +0.391 to +0.518 | 546 | 0 / 0 | −0.25 ft / −2.6° | −0.17 ft |
| **Ryan McMahon** | Provisional conditional | Repeated, weak 2025 conf. | 6 | **4** | 0 | +0.324 to +0.559 | 589 | 0 / 0 | −0.28 ft / −4.1° | −0.05 ft |
| Pete Alonso | Practice candidate | 2024 full-year only | 7 | — | 0 | +0.358 to +0.575 | 709 | 0 / 0 | −0.15 ft / −2.1° | −0.06 ft |
| Willy Adames | Practice candidate | 2024 full-year only | 7 | — | 0 | +0.361 to +0.543 | 687 | 0 / 0 | −0.20 ft / −2.7° | −0.08 ft |
| Ian Happ | Practice candidate | 2024 full-year only | 5 | — | 0 | +0.309 to +0.569 | 665 | 0 / 0 | −0.15 ft / −2.5° | −0.12 ft |
| Randy Arozarena | Practice candidate | 2024 full-year only | 4 | — | 0 | +0.383 to +0.552 | 713 | 0 / 0 | −0.28 ft / −1.0° | −0.23 ft |
| Brent Rooker | Practice candidate | 2024 full-year only | 3 | — | 0 | +0.323 to +0.570 | 701 | 0 / 0 | −0.15 ft / −1.7° | −0.30 ft |
| Marcell Ozuna | Practice candidate | 2024 full-year only | 2 | — | 0 | +0.355 to +0.566 | 592 | 0 / 0 | −0.50 ft / −4.8° | −0.44 ft |
| Pete Crow-Armstrong | Needs adjustability ev. | No supported shift | 9 | — | 0 | +0.307 to +0.583 | 649 | 0 / 0 | +0.21 ft / +0.2° | +0.01 ft |
| Kyle Schwarber | Needs adjustability ev. | No supported shift | 8 | — | 0 | +0.308 to +0.569 | 727 | 0 / 0 | +0.07 ft / −0.4° | −0.03 ft |
| James Wood | Needs adjustability ev. | No supported shift | 7 | — | 1 | +0.329 to +0.629 | 692 | 0 / 0 | −0.18 ft / −2.8° | −0.08 ft |
| Jazz Chisholm Jr. | Needs adjustability ev. | No supported shift | 7 | — | 1 | +0.312 to +0.643 | 532 | 0 / 0 | −0.11 ft / −2.5° | −0.21 ft |
| Shea Langeliers | Needs adjustability ev. | No supported shift | 7 | — | 0 | +0.318 to +0.540 | 524 | 0 / 0 | −0.15 ft / −1.7° | −0.29 ft |
| Spencer Torkelson | Needs adjustability ev. | No supported shift | 7 | — | 0 | +0.355 to +0.530 | 649 | 0 / 0 | −0.05 ft / −0.8° | −0.11 ft |
| Christian Walker | Needs adjustability ev. | No supported shift | 6 | — | 1 | +0.342 to +0.638 | 640 | 0 / 0 | −0.04 ft / −2.3° | −0.10 ft |
| Riley Greene | Needs adjustability ev. | No supported shift | 6 | — | 1 | +0.341 to +0.608 | 656 | 0 / 0 | −0.11 ft / −1.8° | −0.07 ft |
| Michael Busch | Needs adjustability ev. | No supported shift | 6 | — | 0 | +0.306 to +0.521 | 593 | 0 / 0 | −0.10 ft / −2.4° | −0.07 ft |
| Rafael Devers | Needs adjustability ev. | No supported shift | 6 | — | 0 | +0.320 to +0.532 | 732 | 0 / 0 | −0.34 ft / −2.7° | −0.26 ft |
| Eugenio Suarez | Needs adjustability ev. | No supported shift | 4 | — | 2 | +0.325 to +0.654 | 662 | 0 / 0 | −0.11 ft / −0.9° | −0.04 ft |
| Elly De La Cruz | Needs adjustability ev. | No supported shift | 3 | — | 0 | +0.305 to +0.539 | 701 | 0 / 0 | −0.13 ft / −2.8° | −0.20 ft |
| Jo Adell | Needs adjustability ev. | No supported shift | 3 | — | 0 | +0.416 to +0.580 | 573 | 0 / 0 | −0.30 ft / −2.0° | −0.47 ft |
| Taylor Ward | Needs adjustability ev. | No supported shift | 3 | — | 0 | +0.398 to +0.586 | 665 | 0 / 0 | +0.06 ft / −0.5° | −0.07 ft |
| Zach Neto | Needs adjustability ev. | No supported shift | 3 | — | 0 | +0.337 to +0.550 | 556 | 0 / 0 | −0.11 ft / −3.0° | −0.16 ft |

*(Across all 648 standardized matchups in `case_decision_matrix.csv`, mutually exclusive classifications are: **31** `consider_wca_conditional`, **136** `practice_test_candidate`, **179** `neutral_reference_or_contact_sensitive`, **194** `small_or_assumption_dependent_benefit`, **108** `maintain_hoa_for_studied_trade`, **0** `general_offensive_improvement_hypothesis`, and **0** `insufficient_support`. Negative mechanical controls such as **Pete Crow-Armstrong** and **Kyle Schwarber** illustrate why high standardized state value does not justify WCA without adjustability evidence.)*

---

## 3. Actual 2025 Opportunities, Same-Dose Combined Stress & Objective Separation

All **17,204 eligible 2025 batting turns** for the 27 hitters remain in the actual opportunity denominator (16,502 have full absolute baseline/candidate values; 702 are contrast-only; marginal pricing reconciles with full branch evaluation to `1.1 × 10⁻¹⁶` WP).

- **Narrow real-game exposure:** Across the comparison groups for the 12 templates, the 27 hitters logged **67** comparable hand-specific starts in 2025 (586 total with 1 out and a runner on 3rd; **15** tied in the bottom of the ninth or later, of which **6** ended in pitchless IBBs; **5** with third alone). Over a full 2025 season state mix, applying `−2 pp K / −0.5 pp HR` unconditionally produces a **negative average WP change for all 27 hitters** (−0.014 to −0.032 pp per turn).
- **Threshold curve (full delivery, zero cost):** **2,600** starts exceed `1e-12` WP at the fixed `−2 / −0.5 pp` dose (`4,392` have some strict dose in the 54-grid; `843` among repeaters; `305` ordinary+ground repeaters), **137** clear `+0.10 pp` (`943` / `195` / `62`), and **30** clear `+0.30 pp` (`157` / `38` / `16`). At 75% delivered / 10% adverse, the repeated-mechanics strict counts are **817 / 136 / 20 / 8 / 0** across `>0 / 0.10 / 0.30 / 0.50 / 1.00 pp`.

The [historical comparison rules](../src/sabr_strategy/policy/case_matrix.py) group early situations across innings 1–4 and include extra innings for the last-home-half families. The 15 tied starts with one out and third occupied include two with the bases loaded. The three matching one-out families account for the other 13 (5 third alone, 5 first and third, 3 second and third). The 67 comparable starts also include other runner and out combinations.

### Separating Win Maximization from Strict Sacrifice (`objective_comparison.csv`)

| Assumed delivery / unchanged / adverse | Fixed WP | Fixed strict | Best WP across 54 clears | Of those winners, strict | Any strict scenario | Strict ordinary contact | Strict with repeated mechanics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 / 0 / 0% | **30** | **23** | 1,166 | 2 | **157** | 83 | **38** |
| 75 / 25 / 0% | **3** | **3** | 633 | 1 | **97** | 57 | **20** |
| 75 / 15 / 10% | **2** | **2** | 606 | 1 | **97** | 64 | **20** |
| 50 / 50 / 0% | **0** | **0** | 254 | 1 | **56** | 26 | **11** |
| 0 / 100 / 0% | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Same-Dose Joint Extended Stress (`case_candidate_joint_stress_summary.csv`)

Each row below reuses the same two groups. The rows describe alternative assumptions, so the counts need not decrease from one row to the next. The last column gives the smallest worst-case gain in each group, including failures.

Evaluating the **31** baseline conditional matchups and **4** actual 2025 survivors at the exact same `−4 pp K / −1 pp HR` dose across all 12 endpoints (`{ordinary, ground} × {tree, stationary} × {100%, 75/25, 75/10}`) separates individual stress effects from simultaneous conservative assumptions (never mixing favorable endpoints across doses or models):

| Same-dose 4/1 scenario (all 12 endpoints, +0.30 pp hurdle) | Forecast & denominator | Standardized (of 31) | Actual 2025 (of 4) | Min worst WP (std / actual, pp) |
| --- | --- | ---: | ---: | --- |
| Baseline (`weak=0`, `bb=0`, `cost=0`) | Frozen, unconditional | **31** | **4** | +0.306 / +0.352 |
| +25% weak-contact substitution | Frozen, unconditional | **24** | **3** | +0.246 / +0.276 |
| +0.5 pp walk loss & 0.05 pp attempt cost | Frozen, unconditional | **25** | **3** | +0.249 / +0.279 |
| +Weak contact, walk loss & attempt cost | Frozen, unconditional | **22** | **3** | +0.189 / +0.203 |
| 3-family calibrated HOA baseline *(1/31 donor infeasible)* | Calibrated, unconditional | **30** | **4** | +0.314 / +0.365 |
| Calibrated non-IBB opportunity scaling (`1 − p_ibb`) | Calibrated, non-IBB | **27** | **3** | +0.055 / +0.269 |
| Calibrated non-IBB + 25% weak contact | Calibrated, non-IBB | **20** | **2** | +0.051 / +0.263 |
| Calibrated non-IBB + 0.5 pp walk loss & 0.05 pp cost | Calibrated, non-IBB | **21** | **2** | +0.007 / +0.231 |
| **All conservative stresses combined** | **Calibrated, non-IBB** | **15** | **1** | **+0.003 / +0.203** *(survivors ≥ +0.302 / +0.348)* |

- **15 standardized combined-stress survivors:** 11 occur in `tied_last_double_play_risk` (led by Oneil Cruz vs. LHP **+0.519 pp**, Ryan McMahon vs. LHP **+0.496 pp**, Lawrence Butler vs. LHP **+0.482 pp**, Teoscar Hernandez vs. LHP **+0.480 pp**), 2 in `tied_last_runner_second_third` (Butler vs. LHP **+0.405 pp**, McMahon vs. LHP **+0.323 pp**), 1 in `tied_last_runner_third` (McMahon vs. LHP **+0.302 pp**), and 1 in the down-one exception `down_one_last_double_play_risk` (Cruz vs. LHP **+0.302 pp**).
- **Actual 2025 progressive survivors & continuous LP fragility (`continuous_stress.csv`):**

| Turn | Hitter (realized 2025 outcome*) | Baseline K / HR | Worst net WP, base (pp) | Min K if HR loss = 1 pp | At 0.5 pp BB + 0.05 pp cost | Combined stress worst WP (pp) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `TBA202506300:068` | Lawrence Butler *(triple)* | 25.38% / 4.41% | **+0.3939** | >3.39 pp | +0.3565 (pass) | **+0.3478 (pass)** |
| `ATH202509100:079` | Lawrence Butler *(single)* | 24.43% / 3.22% | **+0.4180** | >3.16 pp | +0.3689 (pass) | +0.2915 (below hurdle) |
| `ATH202508260:087` | Lawrence Butler *(walk)* | 24.20% / 3.32% | **+0.4703** | >2.81 pp | +0.4409 (pass) | +0.2239 (below hurdle) |
| `TEX202506270:087` | Adolis Garcia *(sac fly)* | 28.04% / 4.19% | **+0.3523** | **>3.74 pp** | +0.2786 (below hurdle) | +0.2035 (below hurdle) |

*(\*Realized outcomes are descriptive exposure diagnostics only, not counterfactual proof. All four actual turns require 14.3%–16.5% relative K cuts and 22.7%–31.1% relative HR cuts at −4/−1 pp. Continuous LP also finds two contrast-only interior starts — Ryan McMahon `ARI202505180:063` and Teoscar Hernandez `LAN202506030:065` — giving **6** continuous contrasts total, **4** with full baseline values. Across attempt costs of `0 / 0.05 / 0.10` pp, fixed WP passes move `30 / 7 / 3`, 4/1 grid survivors move `4 / 4 / 2`, and continuous survivors move `6 / 5 / 5` [`4 / 4 / 4` full-value]; see [continuous_cost_sensitivity.csv](../results/strategy-v7/continuous_cost_sensitivity.csv) and [walk_loss_stress.csv](../results/strategy-v7/walk_loss_stress.csv).)*

### Weak Contact, GDP & Calibrated Intentional-Walk Diagnostics

- **Weak contact ([contact_quality_stress.csv](../results/strategy-v7/contact_quality_stress.csv)):** Routing 25% of recovered Ks into weak contact reduces the 30 fixed-dose (`−2/−0.5 pp`) passes to **9** (Butler's Sep 10 turn falls from +0.3108 pp to +0.2804 pp). GDP stress is evaluated strictly where legally supported (`outs < 2` and runner on 1st) and flagged `gdp_structurally_unsupported` elsewhere.
- **Intentional walks ([ibb_and_calibration_sensitivity.csv](../results/strategy-v7/ibb_and_calibration_sensitivity.csv)):** Pitchless IBBs occurred in **7 of the 30** reference passes and **6 of 15** tied-last R3 1-out cohort starts. Across the 164-start tied-last R3 1-out league slice, frozen HOA predicted **1.71 IBBs** vs. **37 observed**, whereas the 2024 prior-only 3-family calibration lifts this to **30.50**. Scaling Butler's Aug 26 fixed-dose turn by `1 − p_ibb_calibrated` (`p_ibb = 40.8%`) reduces expected per-start WP from +0.311 pp to **+0.184 pp**; repricing directly in the calibrated HOA model under full combined stress puts that same turn at **+0.224 pp** at `−4/−1 pp`.

![How reliably must the adjustment be delivered?](../reports/figures/delivery_sensitivity.png)

---

## 4. Hitter Adjustability in Statcast Bat Tracking

Across **1,424,426 regular-season pitch opportunities in 2024–2025** (679,286 context-valid swings across 786 players), Empirical Bayes partial pooling on overlap-adjusted two-strike shifts substantially beats a single league average ([mechanics_transfer.csv](../results/strategy-v7/mechanics_transfer.csv)):

| Bat-tracking metric (2024 → 2025) | Pooled MSE (27) | Partially pooled MSE (27) | vs. league mean (27) | vs. own 2024 value (27) | vs. league mean (23 supported both yrs) | 90% coverage (27) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bat speed (mph²) | 1.1469 | **0.4598** | **−59.9%** | −16.6% | −52.0% | 26 / 27 |
| Swing length (feet²) | 0.01835 | **0.00888** | **−51.6%** | −21.2% | −27.7% | 22 / 27 |
| Attack angle (degrees²) | 2.0059 | **1.4750** | **−26.5%** | −11.3% | −18.3% | 22 / 27 |

![Observed player mechanics](../reports/figures/mechanical_profiles.png)

- **Mechanical capacity grades ([player_adjustability.csv](../results/strategy-v7/player_adjustability.csv)):** 5 hitters pass repeated 2024 shorter/flatter shifts with confirmed 2025 direction (`repeated_dev_later_confirmed`), 1 passes 2024 repetition with weaker 2025 confirmation (**Ryan McMahon**), 6 pass 2024 full-year descriptive support only, and 15 lack a supported 2024 shift (0/27 pass strict angle-preserving equivalence).
- **Mechanical persistence ≠ proven PA outcome gain:** Individual 2024→2025 fair-contact shifts transfer worse than pooling (**4.92 pp** vs. **3.26 pp** MAE, Spearman `r = 0.093`), personal contact-shape substitution worsens downstream one-run MSE in both years, and matched one-strike point-sacrifice passes overlap at random chance (2/27 broad, hypergeometric `P = 0.677`; 0/27 tight).

---

## 5. Out-of-Sample Validation, Local Calibration & Uncertainty Scopes

Consolidated local validation metrics are exported in [decision_slice_validation.csv](../results/strategy-v7/decision_slice_validation.csv):

- **Natural-outcome forecasts (2025):** Contextual Dirichlet–Multinomial HOA beats cohort count priors (`2.31078` vs. `2.35182` log loss on 17,203 cohort turns; `2.34329` league-wide on 183,374 turns). Prior-only 3-family calibration (`IBB`/`SF`/`GDP`) improves league log loss in **7/7** rolling seasons (2019–2025) and cohort log loss in **7/7** (`−0.00566` in 2025), whereas 6-family calibration overcorrects HR (635 predicted vs. 816 observed).
- **Tree vs. stationary win continuations (2025):** Monotone tree wins overall (`0.46388` vs. `0.46480` log loss, 0 score reversals across 4,800 checks), while stationary Markov edges out tree in late-close (`0.39008` vs. `0.39207`, `n = 24,636`) and extra innings (`0.52076` vs. `0.52344`, `n = 2,366`). In standardized visiting extra-inning queries, 38/54 clear +0.30 pp under tree vs. 0/54 under stationary — directly justifying the dual-model requirement.
- **Local tied-last calibration warning:** On the **165-start** 2025 league replay sample tied in the bottom of the final inning with third occupied and one out ([transport_validation.csv](../results/case/transport_validation.csv)), frozen replay predicts **66.3%** scoring vs. **57.6%** observed and **62.2%** exactly one run vs. **52.7%** observed.
- **Honest uncertainty scopes:** The 200 paired game-block bootstrap refits (`uncertainty_draws.parquet`) cover ONLY the archived 378 standardized queries at the fixed −2/−0.5 pp ordinary-contact dose (with deterministic null mixtures). Expanded 270 standardized queries, −4/−1 doses, same-dose combined stress, and retrospective actual subsets are explicitly labelled point sensitivities; causal response uncertainty remains unmeasured without randomized practice assignment (per-pitch illustrative power in [practice_power.csv](../results/strategy-v7/practice_power.csv); measuring joint K/HR/BB shifts requires randomly assigned complete plate appearances).

See the [Competition PowerPoint Deck](SABR_Hitter_Strategy_Presentation.pptx), [20-Minute Presentation Notes](presentation.md), [Methods](methods.md), [Data Dictionary](data_dictionary.md), and the [run manifest](../results/strategy-v7/manifest.json) for full specifications and SHA-256 hashes.
