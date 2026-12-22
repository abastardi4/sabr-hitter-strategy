# Findings

This report summarizes the main empirical results of the project—covering historical game-state pricing, standardized scenario comparisons, actual 2025 plate-appearance exposure, objective separation and multi-model stress tests, Statcast bat-tracking adjustability across the 27 hitters, and out-of-sample model validation.

One important boundary applies throughout: **observational MLB data do not record when a coach instructed a hitter to change their approach or how reliably the hitter executed it.** Historical break-even prices are estimated on 2015–2024 data, with 2025 evaluated as a retrospective confirmation window (both seasons were examined during development, so this is not a pre-registered live trial). Throughout the analysis, **the conditional value of a contact–power trade** is kept separate from **whether a hitter has been proven to deliver it on instruction**.

---

## 1. How Game State Changes the Value of Contact

To measure when trading home-run power for contact improves team win probability, I estimated exact break-even exchange rates across **1,547,527 historical batting turns** in complete pre-final halves (2015–2024; 382,087 adjacent half-score links agreeing, 63 incomplete starts excluded). The metric asks a direct question: **how many ordinary strikeouts must be eliminated per home run sacrificed to break even in team win probability?**

With **one out and a runner on third alone**, replacing removed strikeouts and home runs with the historical cell-conditional non-HR contact mix yields a wide shift across innings and score margins:

| Situation (1 out, runner on 3rd) | K saved per HR lost | 90% game-bootstrap interval | Strict sacrifice range |
| --- | ---: | --- | --- |
| Bottom 9th, tied | **0.51** (0.508) | 0.48–0.54 | (0.51, 5.47) |
| Top 9th, tied | **0.85** (0.849) | 0.81–0.89 | (0.85, 5.47) |
| Top 3rd, tied | **1.92** (1.921) | 1.80–2.05 | (1.92, 5.47) |
| Bottom 9th, down 1 | **1.97** (1.971) | 1.87–2.08 | (1.97, 5.47) |
| Bottom 9th, down 2 | **6.68** (6.677) | 5.83–7.82 | None |

*(Source: [state_frontiers.csv](../results/case/state_frontiers.csv) across all 1,440 scenarios and [price_uncertainty.csv](../results/case/price_uncertainty.csv). A "strict sacrifice" requires positive win-probability gain, higher probability of scoring exactly one run, and lower neutral-schedule expected runs. On a common 24-state schedule weighted by the historical frequency of each base/out state—ranging from 0.17% to 24.59%—K, ordinary contact, and HR average roughly 0.209, 0.472, and 1.913 remaining runs.)*

Three patterns stand out:
- **Bottom 9th, tied (0.51 K/HR):** A single run wins immediately, so an extra run from a two-run homer carries zero additional win value. Moving `0.001` each from K and HR into `0.002` of ordinary non-HR contact raises the probability of scoring exactly one run by **+0.123 pp** and increases win probability by **+0.012 pp**.
- **Bottom 9th, down 1 (1.97 K/HR):** Although trailing by one run late often feels like a contact situation, the break-even hurdle is nearly four times higher than in a tied game—because scoring one run only ties the score, whereas a two-run homer wins the game outright.
- **Bottom 9th, down 2 (6.68 K/HR):** Here, moving `0.001` each from K and HR into `0.002` of ordinary non-HR contact still increases `P(exactly 1 run)` by **+0.099 pp**, *but lowers win probability by **−0.037 pp***. When trailing by two, multi-run upside dominates, so the reference 4-to-1 trade hurts team win odds (any exchange above 6.68 would exceed the 5.47 neutral-run cutoff and therefore would not be a strict sacrifice).

### Reference-Schedule Weighting Sensitivity

The upper sacrifice cutoff of **5.472** comes from weighting the 24 base/out states by their historical frequency. As a sensitivity check, weighting all 24 states equally (`1/24` each) shifts the neutral-run values and narrows the strict sacrifice window while leaving every win-probability break-even price untouched:

| Historical full-period weighting | K runs | Contact runs | HR runs | Ordinary neutral cutoff | Open strict intervals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical state frequencies | 0.209 | 0.472 | 1.913 | **5.472** | 442 / 720 |
| Uniform (`1/24` per state) | 0.459 | 0.950 | 2.798 | **3.769** | 320 / 720 |

*(In the recent-era subset, open strict intervals similarly shift from 446 to 315 under uniform weighting. Note that the production v4 ledger uses separate empirical state distributions for each event rather than a common 24-state schedule.)*

### Contact Quality Can Reverse the Decision

![Contact–power break-even points](../reports/figures/break_even_by_state.png)

Replacement contact quality heavily shapes the hurdle. Even with only third base occupied and one out in a tied bottom 9th, the break-even ratio shifts from **0.44** (fly-ball replacement) to **0.51** (ordinary contact) to **0.71** (ground-ball replacement)—and when trailing by two, fly-ball replacement climbs to **17.88**.

With **runners on first and third and one out** in a tied bottom 9th, double-play risk widens the gap further:
- **Non-HR fly-ball replacement:** **0.50** K per HR (sacrifice flies score the winning run)
- **Ordinary non-HR replacement:** **0.69** K per HR
- **Ground-ball replacement:** **1.23** K per HR (double plays end the inning without scoring)

*(Direct historical late-half checks yield a third-only hurdle near `0.40` with a 90% interval of `0.23–0.68`, while limited 2025 support yields `0.86`; see [late_check.csv](../results/case/late_check.csv).)*

---

## 2. Same Adjustment Across Different Game States (Standardized Scenarios)

Next, I evaluated the fitted outcome, transition, and win-probability models on **378 prespecified standardized scenarios** (all 27 hitters × left/right pitchers × 7 game-state families) under a fixed reference adjustment: **reducing strikeout probability by 2 percentage points and home-run probability by 0.5 percentage points** (holding walks constant and reallocating both to each hitter's conditional non-HR contact mix).

Across those 378 scenarios, the exact same adjustment shifts win probability anywhere from **−0.175 pp to +0.453 pp**:

| State family | Queries | Min ΔWP (pp) | Median ΔWP (pp) | Max ΔWP (pp) |
| --- | ---: | ---: | ---: | ---: |
| 3rd inning · runner on 3rd (1 out, tied) | 54 | +0.025 | +0.061 | +0.075 |
| Bottom 9th tied · runner on 3rd (1 out) | 54 | +0.276 | +0.392 | +0.453 |
| Bottom 9th down 2 · runner on 3rd (1 out) | 54 | -0.135 | -0.105 | -0.083 |
| Bottom 9th tied · 1st & 3rd (1 out) | 54 | +0.297 | +0.375 | +0.450 |
| Bottom 9th tied · runner on 3rd (2 outs) | 54 | +0.033 | +0.120 | +0.191 |
| Top 10th tied · runner on 3rd (1 out) | 54 | +0.209 | +0.331 | +0.391 |
| Bottom 9th tied · bases empty (1 out) | 54 | -0.175 | -0.165 | -0.150 |

For a single prespecified demonstration matchup—**Spencer Torkelson vs. a right-handed pitcher**—here is how the full distribution and 95% intervals (from 200 paired shared-game bootstrap refits) change across states:

| State (Torkelson vs. RHP) | Half P(exactly 1) | Half P(at least 1) | Neutral run-value Δ | ΔWP (pp) | Paired 95% CI (pp) |
| --- | --- | --- | ---: | ---: | --- |
| 3rd inning · runner on 3rd | 0.4210 → 0.4301 | 0.6037 → 0.6103 | -0.00007 | +0.051 | [+0.032, +0.083] |
| Bottom 9th tied · runner on 3rd | 0.5466 → 0.5584 | 0.6046 → 0.6112 | -0.00007 | +0.357 | [+0.302, +0.413] |
| Bottom 9th down 2 · runner on 3rd | 0.4210 → 0.4301 | 0.6037 → 0.6103 | -0.00007 | -0.110 | [-0.130, -0.074] |
| Bottom 9th tied · 1st & 3rd | 0.5448 → 0.5557 | 0.5858 → 0.5913 | -0.00321 | +0.297 | [+0.212, +0.367] |
| Bottom 9th tied · 2 outs, runner on 3rd | 0.2356 → 0.2432 | 0.2757 → 0.2784 | -0.00137 | +0.130 | [+0.057, +0.179] |
| Top 10th tied · runner on 3rd | 0.4210 → 0.4301 | 0.6037 → 0.6103 | -0.00007 | +0.294 | [+0.223, +0.357] |
| Bottom 9th tied · bases empty | 0.1320 → 0.1286 | 0.1558 → 0.1528 | -0.00222 | -0.169 | [-0.183, -0.150] |

![Conditional state comparison](../figures/scenario_state_comparison.png)

Two structural boundaries stand out clearly:
- With **bases empty** in a tied bottom 9th, trading HR for contact **loses −0.169 pp WP** because extra-base power is essential to generate a run from an empty base state.
- With **two outs and a runner on third**, the gain drops by more than half (+0.130 pp vs. +0.357 pp with one out) because productive outs no longer score the runner.

Across all five declared fixed-response scenarios (`no_execution`, `partial_execution`, `declared_response`, `weak_contact`, and `double_play_stress`), **93 scenario rows** meet the deterministic conditional one-run tradeoff (remaining-half `P(1)` rises, neutral batting value falls, and net WP clears `+0.3 pp`). Exact branch arithmetic and HiGHS linear-programming bounds are saved in [`branch_values.parquet`](../results/branch_values.parquet), [`action_values.parquet`](../results/action_values.parquet), and [`frontiers.csv`](../results/frontiers.csv).

![Player-specific contact–power frontier](../figures/contact_power_frontier.png)

*(In the frontier chart above, `algebraic_break_even_k_drop` targets the `+0.3 pp` practical WP threshold rather than zero-gain break-even, capped at a 10-percentage-point K reduction inside the legal probability simplex.)*

---

## 3. Actual 2025 Opportunities, Objective Separation & Stress Tests

Standardized states show what an adjustment can be worth in theory, but practical value depends on **how often those situations occur in real games**, **whether we separate win maximization from strict sacrifice**, and **how reliably a hitter executes the cue**.

I evaluated all **17,204 eligible 2025 batting turns** for the 27 hitters (16,502 have full absolute baseline/candidate values; the other 702 contain an unchanged rare missing transition that cancels cleanly in the contrast, and the marginal-price equation reconciles with the full branch calculation to `1.1 × 10⁻¹⁶` WP). All threshold and sign checks use a consistent numerical tolerance of `1e-12` to prevent floating-point ties from drifting across platforms.

Actual 2025 exposure is narrow:
- Across the full season, these 27 hitters recorded **586** one-out starts with a runner on third, only **15** tied in the final home half, and just **5** with third base alone—and **6 of those 15 were pitchless intentional walks** (likewise, **7 of the 30** fixed-response passes later ended in pitchless intentional walks; they remain in the pre-turn population because filtering on a realized walk would leak future outcomes).
- Over a hitter's full 2025 state mix, applying the `−2 pp K / −0.5 pp HR` adjustment unconditionally produces a **negative average WP change for all 27 hitters** (−0.014 pp to −0.032 pp per turn), because most turns occur with bases empty or in lower-leverage innings where power dominates.
- Under 100% delivery of the fixed reference response, **2,600** starts have gross gain above `1e-12` (eliminating 33 numerical ties near zero), **137** clear `+0.1 pp`, and **30** clear `+0.3 pp` (`17,174` classified as `never_clears` and `30` as clearing below an in-range adverse boundary). Of those 30 starts, **11** are contrast-only cases, **23** satisfy all three strict sacrifice conditions, and **13** clear the WP hurdle under both tree and stationary continuations—with **9** satisfying both win models *and* both sacrifice conditions. In a separate sensitivity that routes 25% of recovered Ks into weak contact, **9** starts clear the WP hurdle (a different criterion from the 9 dual-model strict passes).

### Separating Win Maximization from Strict Sacrifice (`objective_comparison.csv`)

Maximizing win probability first across the 54-dose grid finds **1,166** starts clearing `+0.3 pp` under full delivery—but 998 of those winners select the air-contact sensitivity and 1,119 hit the `20% K / 5% HR` corner of the grid, leaving only **2** WP winners that also satisfy the strict sacrifice definition (`P(exactly 1)` up and neutral run value down). Filtering all three sacrifice criteria **before** ranking yields a completely different picture ([objective_comparison.csv](../results/strategy-v5/objective_comparison.csv)):

| Assumed delivery / unchanged / adverse | Fixed WP | Fixed strict | Best WP across 54 clears | Of those winners, strict | Any strict scenario | Strict ordinary contact | Strict with repeated mechanics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 / 0 / 0% | **30** | **23** | 1,166 | 2 | **157** | 83 | **38** |
| 75 / 25 / 0% | **3** | **3** | 633 | 1 | **97** | 57 | **20** |
| 75 / 15 / 10% | **2** | **2** | 606 | 1 | **97** | 64 | **20** |
| 50 / 50 / 0% | **0** | **0** | 254 | 1 | **56** | 26 | **11** |
| 0 / 100 / 0% | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

*(Attempt cost is zero; adverse execution loses the specified HR mass without recovering strikeouts. Columns overlap and must not be added together. None of the 30 fixed plane-preserving starts has repeated mechanical support for preserving attack angle; all 38 repeated-mechanics starts use the flatter-path ground-contact sensitivity. Full threshold curves live in [threshold_sensitivity.csv](../results/strategy-v5/threshold_sensitivity.csv), and `PYTHONPATH=src python scripts/compare_objectives.py --out work/comparison-01` independently verifies every row.)*

![How reliably must the adjustment be delivered?](../reports/figures/delivery_sensitivity.png)

In the sensitivity surface above, the **0.0 pp** break-even line tolerates substantial null or adverse risk before expected gain turns negative, whereas clearing a practical **+0.3 pp** threshold restricts the favorable region to the lower-left corner. Under the reference dose, **Randy Arozarena** (5 starts), **Elly De La Cruz** (3), and **Taylor Ward** (3) had the most 2025 starts clearing `+0.3 pp`, while 8 hitters—including **Kyle Schwarber**, **Marcell Ozuna**, **Matt Olson**, **Oneil Cruz**, and **Riley Greene**—had **0** ([player_opportunities.csv](../reports/tables/player_opportunities.csv)).

### Progressive Multi-Endpoint & Dual-Model Stress Test (`joint_stress_summary.csv`)

To identify the strongest retrospective candidates for experimental practice testing, I held the exact same K/HR dose fixed within each start for the six hitters with repeated 2024 mechanics, required strict sacrifice under **both** ground-ball and ordinary contact replacement, repriced those outcomes under **both** the tree and stationary Markov win models, and checked survival across **both** 75% delivery scenarios ([joint_stress_summary.csv](../results/strategy-v5/joint_stress_summary.csv), [joint_stress_tests.csv](../results/strategy-v5/joint_stress_tests.csv)):

| Additional condition, applied in sequence | Qualifying 2025 starts |
| --- | ---: |
| At least one strict ground-contact scenario for a repeated-mechanics hitter | 38 |
| Same K/HR dose also qualifies with ordinary contact | 16 |
| Both tree and stationary Markov win models clear +0.3 pp for both contact mixes | 12 |
| Same dose also survives both 75% delivery mixtures (25% null; 10% adverse) | **4** |

Because all three criteria are linear in contact-mix weights and delivery probabilities at a fixed dose, passing both endpoints covers any mixture between ground and ordinary contact under the model. Those **4** surviving turns involve just two hitters—all requiring **−4 pp K / −1 pp HR** within the tested grid (and all having supported absolute values):

| Hitter | Turn ID | Situation (all with 1 out) |
| --- | --- | --- |
| Lawrence Butler | `ATH202508260:087` | Tied, bottom 10th, 2nd & 3rd *(also passes at 50% delivery)* |
| Lawrence Butler | `ATH202509100:079` | Tied, bottom 9th, 3rd only |
| Lawrence Butler | `TBA202506300:068` | Tied, top 9th, 1st & 3rd |
| Adolis Garcia | `TEX202506270:087` | Down 1, bottom 10th, 1st & 3rd |

At the smaller reference **−2 pp K / −0.5 pp HR** dose, 9 starts among the six repeaters pass with ground contact at full delivery, 2 pass with both mixes, **1** passes both mixes and both win models—**Lawrence Butler's August 26 turn** (`+0.322 pp` tree / `+0.375 pp` stationary under ordinary contact; `+0.419 pp` / `+0.489 pp` under ground contact)—and none clears `+0.3 pp` at 75% delivery.

### Execution Fragility, Attempt Cost & Continuous Linear Optimization (`continuous_stress.csv`)

To test whether the discrete 54-dose grid missed intermediate opportunities—and how sensitive those four cases are to imperfect execution—I solved a **continuous SciPy HiGHS linear program** across the absolute-dose rectangle (`1–4 pp` K reduction × `0.25–1 pp` HR loss, zero walk loss) requiring all 12 combinations (`{ordinary, ground} × {tree, stationary} × {delivered ≥ 75% mixtures}`) to clear strict sacrifice simultaneously ([continuous_stress.csv](../results/strategy-v5/continuous_stress.csv), [continuous_cost_sensitivity.csv](../results/strategy-v5/continuous_cost_sensitivity.csv)):

| Turn | Hitter | Worst WP gain across 12 tests (pp) | Margin over +0.3 pp | Min K drop if HR loss stays at 1 pp | Min K drop at 4:1 ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| `ATH202508260:087` | Lawrence Butler | **+0.4703** | +0.1703 | >2.81 pp | ~2.55 pp |
| `ATH202509100:079` | Lawrence Butler | **+0.4180** | +0.1180 | >3.16 pp | ~2.87 pp |
| `TBA202506300:068` | Lawrence Butler | **+0.3939** | +0.0939 | >3.39 pp | ~3.05 pp |
| `TEX202506270:087` | Adolis Garcia | **+0.3523** | +0.0523 | >3.74 pp | ~3.41 pp |

Three takeaways sharpen the practical picture:
- **Adolis Garcia's case is fragile to partial K execution:** If his intended 4.0 pp strikeout reduction reaches only 3.6 pp while the 1.0 pp HR loss persists, Garcia falls below the +0.3 pp hurdle while all three Butler starts still qualify (a distinct failure mode from null delivery, where both shifts disappear together).
- **Continuous search finds 6 feasible strict contrasts, but only the same 4 have full baseline support:** The two additional continuous contrasts—**Ryan McMahon** (`ARI202505180:063`, which later ended in a pitchless intentional walk) and **Teoscar Hernandez** (`LAN202506030:065`, which later ended in a fielder's choice)—both contain an unsupported unchanged branch that cancels out in the contrast (realized outcomes are noted strictly as retrospective exposure diagnostics, never as pre-turn filters).
- **Attempt cost narrows the field sharply:** Across the configured attempt-cost grid of **0 / 0.05 / 0.10 pp WP**, the fixed full-delivery reference drops from **30 → 7 → 3** WP passes, the discrete `−4 / −1` grid stress survivors drop from **4 → 4 → 2** (only Butler's August 26 and September 10 starts survive `0.10 pp`), and continuous LP contrasts go **6 → 5 → 5** (all 4 full-baseline starts retain continuous interior solutions). Continuous bounds describe mathematical feasibility limits—not evidence that a hitter can deliver them.

### Own-Mix vs. Standardized 2025 Exposure Across All 27 Hitters

![Actual and standardized opportunity mixes](../figures/opportunity_mix.png)

| Hitter | Supported / eligible 2025 starts | Own-mix ΔWP (pp) | Standardized 14-query ΔWP (pp) | Standardized 95% CI (pp) |
| --- | --- | ---: | ---: | --- |
| Adolis Garcia | 550 / 550 | -0.028 | +0.149 | [+0.126, +0.180] |
| Brent Rooker | 701 / 701 | -0.019 | +0.162 | [+0.143, +0.201] |
| Christian Walker | 640 / 640 | -0.030 | +0.146 | [+0.125, +0.174] |
| Elly De La Cruz | 701 / 701 | -0.014 | +0.165 | [+0.132, +0.202] |
| Eugenio Suarez | 662 / 662 | -0.017 | +0.167 | [+0.148, +0.201] |
| Ian Happ | 665 / 665 | -0.015 | +0.151 | [+0.128, +0.180] |
| James Wood | 692 / 692 | -0.016 | +0.145 | [+0.121, +0.187] |
| Jazz Chisholm Jr. | 532 / 532 | -0.016 | +0.142 | [+0.123, +0.176] |
| Jo Adell | 573 / 573 | -0.029 | +0.134 | [+0.106, +0.164] |
| Kyle Schwarber | 727 / 727 | -0.030 | +0.108 | [+0.085, +0.137] |
| Lawrence Butler | 632 / 632 | -0.020 | +0.130 | [+0.104, +0.166] |
| Marcell Ozuna | 592 / 592 | -0.029 | +0.141 | [+0.119, +0.173] |
| Matt Olson | 724 / 724 | -0.028 | +0.123 | [+0.099, +0.167] |
| Michael Busch | 593 / 593 | -0.019 | +0.133 | [+0.106, +0.168] |
| Oneil Cruz | 545 / 545 | -0.014 | +0.146 | [+0.124, +0.185] |
| Pete Alonso | 709 / 709 | -0.032 | +0.126 | [+0.101, +0.155] |
| Pete Crow-Armstrong | 649 / 649 | -0.024 | +0.127 | [+0.097, +0.168] |
| Rafael Devers | 732 / 732 | -0.018 | +0.138 | [+0.117, +0.168] |
| Randy Arozarena | 713 / 713 | -0.019 | +0.141 | [+0.116, +0.171] |
| Riley Greene | 656 / 656 | -0.017 | +0.154 | [+0.137, +0.188] |
| Ryan McMahon | 589 / 589 | -0.020 | +0.138 | [+0.115, +0.173] |
| Shea Langeliers | 524 / 524 | -0.031 | +0.118 | [+0.090, +0.151] |
| Spencer Torkelson | 649 / 649 | -0.026 | +0.118 | [+0.090, +0.148] |
| Taylor Ward | 665 / 665 | -0.024 | +0.163 | [+0.138, +0.200] |
| Teoscar Hernandez | 546 / 546 | -0.016 | +0.164 | [+0.144, +0.198] |
| Willy Adames | 687 / 687 | -0.029 | +0.125 | [+0.098, +0.155] |
| Zach Neto | 556 / 556 | -0.024 | +0.137 | [+0.114, +0.166] |

*(Own-mix columns reflect each player's realized 2025 state mix and have no paired interval; standardized columns average equally across the 7 state families × 2 pitcher hands under the same fixed shift.)*

---

## 4. Hitter Adjustability in Statcast Bat Tracking

To examine which hitters already show measurable swing adjustments under strikeout pressure, I compiled a league-wide tracking table of **1,424,426 regular-season pitch opportunities in 2024–2025** (679,286 context-valid swings across 786 players; 459 paired players league-wide in transfer evaluation) and compared early-count swings (0–1 strikes) against two-strike swings after adjusting for pitch type, velocity, movement, normalized location, balls, and handedness.

I evaluated three adjustment methods (**exact binning**, **coarse matching**, and **cross-fitted spline overlap weighting**) and tested whether 2024 individual contrasts forecast 2025 contrasts using **Normal–Normal Empirical Bayes partial pooling** ([mechanics_transfer.csv](../results/strategy-v5/mechanics_transfer.csv)):

| Bat-tracking metric (2024 → 2025) | Pooled MSE (27) | Partially pooled MSE (27) | vs. league mean (27) | vs. own 2024 value (27) | vs. league mean (23 supported both yrs) | 90% coverage (27) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bat speed (mph²) | 1.1469 | **0.4598** | **−59.9%** | −16.6% | −52.0% | 26 / 27 |
| Swing length (feet²) | 0.01835 | **0.00888** | **−51.6%** | −21.2% | −27.7% | 22 / 27 |
| Attack angle (degrees²) | 2.0059 | **1.4750** | **−26.5%** | −11.3% | −18.3% | 22 / 27 |

Those reductions show genuine player-level persistence in swing mechanics compared with a single league average—while the gain over carrying forward a hitter's own 2024 shift is smaller and statistically uncertain (a paired 20,000-resample hitter bootstrap of fixed prediction errors gives a 95% bat-speed MSE difference interval of **−0.233 to +0.035** against own-year carry-forward). Note that 24 cohort hitters meet full support in 2024, 25 in 2025, and 23 in both years; the 23-player sensitivity holds 2024 predictions fixed and restricts evaluation only (2025 support never selects 2025 forecasts).

![Observed player mechanics](../reports/figures/mechanical_profiles.png)

Several clear patterns emerge from the overlap-adjusted profiles above:
- **Large two-strike adjusters:** Hitters such as **Oneil Cruz** and **Marcell Ozuna** noticeably reduce bat speed (~−3 mph), shorten swing length (~−0.5 ft), and flatten attack angle (~−4° to −5°) with two strikes.
- **Shorter/flatter repeaters:** Under overlap adjustment, **12 of 27** hitters pass the full-year shorter/flatter mechanical pathway in 2024, and **6 hitters** repeat it in both halves of 2024 (**Adolis Garcia, Lawrence Butler, Matt Olson, Oneil Cruz, Ryan McMahon, and Teoscar Hernandez**; [practice_candidates.csv](../results/strategy-v5/practice_candidates.csv)). In a separate retrospective check on 2025, **5 of those 6** met the same full-year criterion again (Ryan McMahon was the exception). By contrast, **0 hitters** pass the strict "shorten while preserving attack angle" equivalence pattern.
- **Minimal or opposite adjusters:** **Pete Crow-Armstrong** swings slightly *faster* and *longer* with two strikes, while **Kyle Schwarber** shows almost no shift in swing length or attack angle.
- *(Under the stricter frozen exact-binning screen in `capacity.py`, **0/27** pass the split-2024 repeatability check while **7/27** pass full-2024 + 2025 direction confirmation; see figure below.)*

![Matched directional mechanics](../figures/mechanical_capacity.png)

### Separating Mechanical Capacity from Performance Response

While swing-mechanics shifts transfer across seasons, **observational contact-rate shifts do not**:

1. **Fair-contact shifts lack year-to-year stability:** Projecting a hitter's 2024 two-strike fair-contact change into 2025 yields worse MAE (**4.92 pp**) than using the pooled average (**3.26 pp**), with a rank correlation of only **0.093**.
2. **Personal contact-shape substitution did not hold up out of sample:** Partially pooling individual non-HR contact shapes improved contact-shape log loss in both 2024 (−0.00369) and 2025 (−0.00662), *but worsened downstream one-run MSE in both years*, and personal HR/K splits worsened 2025 log loss. Personal contact shapes were therefore retained as a diagnostic rather than promoted into the default engine.
3. **Matched one-strike swing passes overlap at random chance:** Comparing matched swings in the tied-last, third-only focus state produces **6/27** joint point passes in 2024 and **9/27** in 2025—only **2 repeat**, matching random expectation ($6 \times 9 / 27 = 2$, hypergeometric $P = 0.677$). Tighter matching yields **0** repeats (`4` in 2024, `8` in 2025).

| Hitter | 2025 starts | Tied final, 3rd occ. | 3rd only | Broad passes /4 | Tight passes /4 | 2025 matched-swing ΔWP (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Adolis Garcia | 550 | 0 | 0 | 3 | 3 | +0.408 |
| Brent Rooker | 701 | 1 | 0 | 0 | 0 | +0.483 |
| Christian Walker | 640 | 1 | 0 | 0 | 1 | +0.259 |
| Elly De La Cruz | 701 | 1 | 1 | 1 | 1 | +1.510 |
| Eugenio Suarez | 662 | 0 | 0 | 1 | 1 | +0.087 |
| Ian Happ | 665 | 1 | 0 | 2 | 2 | +0.626 |
| James Wood | 692 | 0 | 0 | 2 | 2 | +0.459 |
| Jazz Chisholm Jr. | 532 | 0 | 0 | 2 | 1 | +0.753 |
| Jo Adell | 573 | 0 | 0 | 0 | 1 | +0.010 |
| Kyle Schwarber | 727 | 0 | 0 | 0 | 0 | +1.110 |
| Lawrence Butler | 632 | 2 | 1 | 0 | 0 | -0.149 |
| Marcell Ozuna | 592 | 0 | 0 | 4 | 3 | +0.014 |
| Matt Olson | 724 | 0 | 0 | 2 | 2 | +0.166 |
| Michael Busch | 593 | 0 | 0 | 0 | 0 | -0.455 |
| Oneil Cruz | 545 | 0 | 0 | 2 | 0 | -0.115 |
| Pete Alonso | 709 | 2 | 0 | 0 | 2 | -0.123 |
| Pete Crow-Armstrong | 649 | 1 | 0 | 1 | 3 | -0.244 |
| Rafael Devers | 732 | 1 | 1 | 0 | 0 | -0.788 |
| Randy Arozarena | 713 | 1 | 1 | 2 | 2 | -0.581 |
| Riley Greene | 656 | 0 | 0 | 2 | 1 | +0.656 |
| Ryan McMahon | 589 | 0 | 0 | 4 | 1 | +0.060 |
| Shea Langeliers | 524 | 1 | 1 | 1 | 2 | +0.272 |
| Spencer Torkelson | 649 | 0 | 0 | 2 | 2 | +0.181 |
| Taylor Ward | 665 | 0 | 0 | 2 | 0 | +0.033 |
| Teoscar Hernandez | 546 | 0 | 0 | 0 | 2 | -0.220 |
| Willy Adames | 687 | 2 | 0 | 0 | 1 | +0.352 |
| Zach Neto | 556 | 1 | 0 | 2 | 2 | +0.012 |

*(Changes are per matched one-strike swing under ordinary replacement prices, not per full plate appearance, and should not be multiplied by turn counts. **Marcell Ozuna** stands out as an exploratory matched-swing candidate, **Ryan McMahon** is lower priority because foul-ball changes complicate interpretation, **Brent Rooker**'s signals reflect general offensive upside rather than a strict sacrifice tradeoff, and **Rafael Devers** is unfavorable under this adjustment. Neither Ozuna nor McMahon appeared in those five exact 2025 third-only tied-final spots.)*

---

## 5. Out-of-Sample Model Validation & Diagnostics

All underlying predictive models were validated using strict chronological partitions so no future games or outcomes leaked into training.

### Held-Out 2025 Confirmation Scores

The win-probability family selected on 2024 validation (182,903 turns) is the monotone-constrained **Histogram Gradient Boosting** (`tree`) model. Across the 4,800-point score-order verification grid, it exhibits **0 score-order reversals** (outs are evaluated diagnostically: 57 of 3,280 adjacent comparisons show small reversals up to 0.0674 pp).

| Prediction target (2025 held-out) | Rows | Log loss | Brier |
| --- | ---: | ---: | ---: |
| Win probability (`tree`) | 183,385 | 0.463880 | 0.155685 |
| Detailed natural outcomes (Dirichlet–Multinomial) | 183,374 | 2.343293 | 0.867486 |

*(11 substituted-batter turns are excluded from the scored natural-outcome check, and 1 rare held-out class—`reached_on_error|bunt_line`—had zero training observations and is logged explicitly with a finite floating-point floor.)*

![2025 win calibration](../figures/win_calibration.png)

On the **17,203 response-attributable 2025 cohort turns**, the contextual Dirichlet–Multinomial model clearly improves over simpler count-prior baselines:

| Natural-outcome benchmark (2025 cohort) | Turns | Hitters | Log loss | Multiclass Brier |
| --- | ---: | ---: | ---: | ---: |
| League count prior | 17,203 | 27 | 2.35518 | 0.86612 |
| Cohort count prior | 17,203 | 27 | 2.35182 | 0.86576 |
| **Frozen contextual model** | 17,203 | 27 | **2.31078** | **0.86269** |

### Seven-Year Rolling Calibration Benchmarks (2019–2025)

I also tested prior-only **log-odds calibration** across 7 rolling seasons ([rolling_scores.csv](../results/case/rolling_scores.csv)), calibrating 1, 3 (`IBB`, `SF`, `GDP`), or 6 outcome families using only prior-year errors:

| Population | Families | Starts | Baseline LL | Candidate LL | Baseline Brier | Candidate Brier | LL better yrs | Brier better yrs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| League (15,474 games) | 1 | 1,168,779 | 2.359511 | 2.357632 | 0.865777 | 0.865572 | 7/7 | 7/7 |
| League | **3** | 1,168,779 | 2.359511 | **2.355903** | 0.865777 | **0.865481** | 7/7 | 7/7 |
| League | 6 | 1,168,779 | 2.359511 | 2.355207 | 0.865777 | 0.865404 | 7/7 | 7/7 |
| 27-hitter cohort | 1 | 73,955 | 2.337684 | 2.334783 | 0.862901 | 0.862518 | 7/7 | 6/7 |
| 27-hitter cohort | **3** | 73,955 | 2.337684 | **2.333076** | 0.862901 | **0.862439** | 7/7 | 6/7 |
| 27-hitter cohort | 6 | 73,955 | 2.337684 | 2.334162 | 0.862901 | 0.862502 | 7/7 | 6/7 |

- The **3-family calibration** is the strongest performer (improving league scores in 7/7 years, cohort log loss in 7/7 with a 2025 cohort change of −0.00566 [95% CI: −0.00754 to −0.00379], and cohort Brier in 6/7). The 6-family version over-corrects cohort home runs (forecasting 635 vs. 816 observed in 2025).
- In the **164 eligible 2025 tied-last, third-occupied, 1-out starts**, 3-family calibration reduces log loss from **3.199 to 2.657** and lifts predicted IBBs from 1.71 to **30.50** (vs. 37 observed), while sac-fly predictions slip from 10.28 to 7.92 (vs. 13 observed). For administrative-only IBB risk across the 2025 cohort (`57/73` prior scaling), predictions sit at 46.99 / 48.06 vs. 67 observed (124 of 154 linked 2024–2025 IBBs were pitchless).
- Including **strike count** in a pitch-level forecast cuts 2025 log loss by **0.03258** across 69,132 pitches (95% CI: −0.03437 to −0.03080; full count adds −0.00233), whereas extra hitter-by-strike interaction terms do not reliably improve forecasts.

### Model Disagreements & Local Calibration Limits

Model limitations and estimator disagreements are documented alongside headline scores:

| 2025 population slice | Estimator | Starts | Log loss | Brier |
| --- | --- | ---: | ---: | ---: |
| All turns | Stationary league reference | 183,385 | 0.46480 | 0.15614 |
| All turns | **Frozen tree model** | 183,385 | **0.46388** | **0.15569** |
| Late & close | **Stationary league reference** | 24,636 | **0.39008** | **0.12331** |
| Late & close | Frozen tree model | 24,636 | 0.39207 | 0.12385 |
| Extra innings | **Stationary league reference** | 2,366 | **0.52076** | **0.17610** |
| Extra innings | Frozen tree model | 2,366 | 0.52344 | 0.17750 |
| Two outs | Stationary league reference | 58,913 | 0.45232 | 0.15159 |
| Two outs | **Frozen tree model** | 58,913 | **0.45190** | **0.15122** |
| Double-play spots | Stationary league reference | 36,449 | 0.47097 | 0.15815 |
| Double-play spots | **Frozen tree model** | 36,449 | **0.47060** | **0.15788** |

- The tree model has lower overall 2025 log loss (−0.00092), while the stationary Markov model has lower 2025 point estimates in late-close (+0.00199) and extra-inning (+0.00268) subsets. All three paired 2025 intervals include zero ([paired_win.csv](../results/case/paired_win.csv)). In visiting extra-inning standardized queries, **38/54** clear `+0.3 pp` under the tree model vs. **0/54** under the stationary model—which is why dual-model agreement is required in the progressive stress test above rather than selecting whichever model yields larger gains.
- In a separate **165-start** 2025 league replay sample tied in the last home half with third occupied and one out ([transport_validation.csv](../results/case/transport_validation.csv), distinct from the 164-start calibrated subgroup above which excludes one substituted-batter turn), replay predicts 66.3% scoring vs. 57.6% observed (and 62.2% exactly one vs. 52.7% observed; replay-minus-tree WP Brier = +0.0024, 95% CI: −0.0098 to +0.0146). Down-two late support is very small (29 starts: 25.2% predicted vs. 48.3% observed).

### Uncertainty Scopes & Limitations

- **Paired full-pipeline bootstrap:** **200 shared-game draws** (378,000 scenario rows, 0 failed refits) provide conditional model-refit intervals for the fixed-response standardized scenarios. Across the 378 declared-response queries, 32 lower-quantile Monte Carlo ranges straddle the unrounded `0.003` boundary (35 across all five families). Selection-adjusted uncertainty intervals do not exist for the retrospective 157-start or 4-start stress subsets. Separate uncertainty scopes (1,000–3,000 Poisson game-weighted historical-price draws, 1,000 matched-swing draws, and fixed-weight mechanics linearization) are reported separately rather than combined.
- **Causal boundary:** Every marginal contrast alters one focal turn while holding the future lineup and opponent responses (such as intentional walks or infield positioning) fixed. Because no real coaching instruction was assigned in these seasons, **the strict operational certification gate stays on HOA across all 17,204 starts**—not because switching can never help, but because demonstrating causal delivery requires controlled experimentation (specified in [Methods](methods.md) with illustrative per-pitch fair-contact power simulations in [practice_power.csv](../results/strategy-v5/practice_power.csv); measuring joint K, HR, and walk responses requires randomly assigned complete plate appearances).

See [Methods](methods.md), [Data Dictionary](data_dictionary.md), and the [run manifest](../results/strategy-v5/manifest.json) for full technical specifications and reproducibility hashes.
