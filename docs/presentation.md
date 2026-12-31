# 20-Minute Case Presentation — Power vs. Contact Decisions

**Case:** 2026 SABR Diamond Dollars Case Competition ([original prompt](project_prompt.pdf))  
**Competition Deck:** [SABR_Hitter_Strategy_Presentation.pptx](SABR_Hitter_Strategy_Presentation.pptx) (10-slide 16:9 deck — Title + 8 presentation sections + 27-hitter Q&A Appendix — generated directly from `results/strategy-v7/` via `scripts/build_presentation.py`)  
**Run ID:** `strategy-v7` (frozen models through 2024; 2025 retrospective evaluation; 17,204 actual starts and 648 standardized matchups across all 27 hitters)

This presentation delivers a **conditional player-by-state strategy** built directly from [case_decision_matrix.csv](../results/strategy-v7/case_decision_matrix.csv), [player_decision_summary.csv](../results/strategy-v7/player_decision_summary.csv), [state_decision_map.csv](../results/strategy-v7/state_decision_map.csv), and [case_candidate_joint_stress_summary.csv](../results/strategy-v7/case_candidate_joint_stress_summary.csv), while keeping conditional case recommendations strictly separate from causal operational certification.

---

Use slide 1 for the title and introductions. The timings below total 20 minutes. Reserve the roster on slide 10 for questions.

## Slide 2 — Answer Up Front (2 min)

**Headline:** A blanket power-to-contact switch hurts every one of the 27 hitters over a full season (−0.014 to −0.032 pp WP per turn). The **primary window** to consider trading home-run power for contact is **late, tied innings with a runner on third and fewer than two outs**; a **down-one, first-and-third, one-out** state can justify a narrower, double-play-sensitive exception (18/54 strict passes overall, 4/12 repeaters; Oneil Cruz vs. LHP retains +0.302 pp under combined stress). Low-leverage, bases-empty, two-out, and down-two controls stay firmly on HOA.

- **Pragmatic +0.30 pp screen vs. zero break-even:** Across all 648 standardized matchups, **321/648** clear a strict positive break-even (`> 1e-12`) across all 12 baseline endpoints at both proportional doses (`−2/−0.5` and `−4/−1` pp, identical 4:1 ratio). Our **+0.30 pp WP** decision screen (a pragmatic threshold, not a prompt rule) narrows those to **8 of 648** at `−2/−0.5 pp` (**2** among the 6 repeated-mechanics hitters) and **144 of 648** at `−4/−1 pp` (**31** among the 6 repeaters).
- **Two distinct decision layers:**
  1. **Conditional Case Recommendation:** Every hitter-by-state-by-hand matchup receives one of seven mutually exclusive statuses (`31` `consider_wca_conditional`, `136` `practice_test_candidate`, `179` `neutral_reference_or_contact_sensitive`, `194` `small_or_assumption_dependent_benefit`, `108` `maintain_hoa_for_studied_trade`, `0` `general_offensive_improvement_hypothesis`, `0` `insufficient_support`).
  2. **Operational Certification:** Remains on **HOA (usual approach)** across all 17,204 starts because observational MLB data do not record voluntary coaching cues or prove causal plate-appearance execution.
- **Priority conditional candidates across all 27 hitters (baseline 31 → conservative combined stress 15):**
  - **Priority tier (5 hitters — repeated 2024 shorter/flatter swings confirmed in 2025):** Oneil Cruz (`7 → 3`), Lawrence Butler (`6 → 3`; `3 → 1` actual 2025 survivors), Matt Olson (`6 → 1`), Adolis Garcia (`4 → 2`; `1 → 0` actual), Teoscar Hernandez (`2 → 2`).
  - **Provisional tier (1 hitter):** Ryan McMahon (`6 → 4`; repeated in 2024, weaker 2025 confirmation).
  - **Lowest-dose practice targets (`−2 pp K / −0.5 pp HR`):** Adolis Garcia (tied B9, 2nd & 3rd vs. RHP: +0.316 pp baseline; +0.159 pp under calibrated non-IBB) and Oneil Cruz (tied B9, 1st & 3rd vs. RHP: +0.303 pp baseline; +0.234 pp under calibrated non-IBB).

---

## Slide 3 — Why One Run Beats Season-Average Output: Full Run Distributions (3 min)

Season-long hitting value (neutral expected runs) prices every run equally. Late-game win probability does not. Under the exact same **−4 pp K / −1 pp HR ordinary-contact exchange** (full delivery, zero extra cost) for **Lawrence Butler** ([full_distributions_examples.csv](../results/strategy-v7/full_distributions_examples.csv)):

| Butler situation | Remaining-half metric | HOA | WCA (−4 / −1) | Change | Why it matters |
| --- | --- | ---: | ---: | ---: | --- |
| **Aug 26 — Tie B10, 1 out, 2nd & 3rd** *(Favorable)* | `P(0 runs)` | 37.93% | 36.43% | **−1.50 pp** | Fewer scoreless halves |
| Same | `P(exactly 1 run)` | 57.08% | 59.63% | **+2.54 pp** | One run wins immediately |
| Same | `P(2+ runs)` | 4.99% | 3.95% | **−1.04 pp** | Extra runs carry zero win value (walk-off HR credit only) |
| Same | **Tree WP** | **83.26%** | **83.90%** | **+0.643 pp** | **Strict sacrifice increases WP** |
| **Down 2 B9, 1 out, 3rd only vs. RHP** *(Negative Control)* | `P(0 runs)` | 36.03% | 34.51% | −1.52 pp | Fewer scoreless halves |
| Same | `P(exactly 1 run)` | 44.86% | 46.87% | **+2.01 pp** | Still raises `P(1)`… |
| Same | `P(2+ runs)` | 19.11% | 18.62% | **−0.49 pp** | …but cuts the multi-run tail needed to tie or win |
| Same | **Tree WP** | **14.29%** | **14.09%** | **−0.198 pp** | **Higher `P(1)` HURTS WP — retain HOA** |

**Key teaching point:** Raising `P(exactly 1 run)` is never sufficient by itself. A true **strict one-run sacrifice** requires net WP up, remaining-half `P(1)` up, and neutral expected offensive runs down across all 6 neutral endpoints under both legacy and common historical schedules—filtered *before* ranking.

---

## Slide 4 — Game-State Decision Map (3 min)

Combining the **1,440-row historical league frontier** (2015–2024) with the **12 standardized state families** (648 matchups across all 27 hitters × LHP/RHP in [state_decision_map.csv](../results/strategy-v7/state_decision_map.csv)):

- **Historical break-even K saved per HR lost (1 out, runner on 3rd alone, ordinary contact):**
  - Bottom 9th tied: **0.51 K/HR** (0.44 fly ball · 0.71 ground ball)
  - Top 9th tied: **0.85 K/HR**
  - Top 3rd tied: **1.92 K/HR**
  - Bottom 9th down 1: **1.97 K/HR** (1 run only ties; a 2-run HR wins outright)
  - Bottom 9th down 2: **6.68 K/HR** (above the 5.47 neutral cutoff — no strict sacrifice window)
  - With **1st & 3rd, 1 out, tied bottom 9th**: **0.50** fly-ball vs. **0.69** ordinary vs. **1.23** ground-ball (double-play risk nearly doubles the price).

| Standardized state family (54 matchups each) | Median worst WP, **−2/−0.5 full** (pp) | Strict **−4/−1 all-12** / 54 | Repeaters **−4/−1** / 12 | Combined stress repeaters / 12 | State decision category |
| --- | ---: | ---: | ---: | ---: | --- |
| Tied B9, 2nd & 3rd, 1 out | **+0.389** | 35 | 7 | **2** | Primary conditional WCA window |
| Tied B9, 3rd, 1 out | **+0.356** | 22 | 4 | **1** | Primary conditional WCA window |
| Tied B9, 1st & 3rd, 1 out | **+0.321** | 48 | 12 | **11** | Primary conditional WCA window |
| Tied T9, 3rd, 1 out | **+0.285** | 21 | 4 | **0** | Primary conditional WCA window |
| Down 1 B9, 1st & 3rd, 1 out | **+0.176** | 18 | 4 | **1** | Borderline / DP-sensitive exception |
| Tied T10, 3rd, 1 out | +0.202 | 0 | 0 | 0 | Small positive below hurdle — retain HOA |
| Down 1 B9, 3rd, 1 out | +0.198 | 0 | 0 | 0 | Small positive below hurdle — retain HOA |
| Tied B9, 3rd, 2 outs | +0.079 | 0 | 0 | 0 | Small positive below hurdle — retain HOA |
| Early control (T3, 3rd, 1 out) | +0.057 | 0 | 0 | 0 | Small positive below hurdle — retain HOA |
| Tied B9, 2nd, 1 out | +0.025 | 0 | 0 | 0 | Small positive below hurdle — retain HOA |
| Down 2 B9, 3rd, 1 out | **−0.112** | 0 | 0 | 0 | Negative value — retain HOA |
| Tied B9, bases empty, 1 out | **−0.182** | 0 | 0 | 0 | Negative value — retain HOA |

*(Column doses differ deliberately: median WP shows the smaller `−2/−0.5 pp` full-delivery dual-contact/dual-model dose, while the count columns show the `−4/−1 pp` all-12-endpoint and combined-stress tests. In extra innings, tree and stationary continuations diverge sharply — 38/54 vs. 0/54 at −2/−0.5 pp — so requiring both prevents over-recommending extra-inning switches.)*

---

## Slide 5 — Which Hitters and What Target? (3 min)

Standardized evaluation separates **conditional suitability** from **one-season schedule luck**. All 27 hitters have between 2 and 9 standardized matchups clearing the −4/−1 pp 12-endpoint test (**144/648 total**), so the critical differentiator is **observed adjustability evidence** paired with **same-dose combined stress** ([player_decision_summary.csv](../results/strategy-v7/player_decision_summary.csv), [player_adjustability.csv](../results/strategy-v7/player_adjustability.csv)):

| Hitter (Repeated 2024 Mechanics) | 2024 swing Δ (length / angle) | 2025 confirmed? | Baseline passes (−4/−1) | Combined stress (−4/−1) | Low-dose (−2/−0.5) pass | Actual 2025 (base / comb) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Oneil Cruz** | −0.49 ft / −4.2° | Yes (−0.38 ft) | **7 / 24** | **3 / 7** | **1** (B9 tie, 1st & 3rd vs. RHP) | 0 / 0 |
| **Lawrence Butler** | −0.24 ft / −2.8° | Yes (−0.23 ft) | **6 / 24** | **3 / 6** | 0 | **3 / 1** |
| **Matt Olson** | −0.22 ft / −3.7° | Yes (−0.31 ft) | **6 / 24** | **1 / 6** | 0 | 0 / 0 |
| **Adolis Garcia** | −0.32 ft / −2.2° | Yes (−0.23 ft) | **4 / 24** | **2 / 4** | **1** (B9 tie, 2nd & 3rd vs. RHP) | **1 / 0** |
| **Teoscar Hernandez** | −0.25 ft / −2.6° | Yes (−0.17 ft) | **2 / 24** | **2 / 2** | 0 | 0 / 0 |
| **Ryan McMahon** *(Provisional)* | −0.28 ft / −4.1° | Weak (−0.05 ft) | **6 / 24** | **4 / 6** | 0 | 0 / 0 |

- **Descriptive 2024-only practice candidates (6 hitters):** Pete Alonso, Willy Adames, Ian Happ, Randy Arozarena, Brent Rooker, Marcell Ozuna — met full-year 2024 shorter/flatter support without both-half replication.
- **Negative mechanical controls (retain HOA unless tested):** **Pete Crow-Armstrong** clears 9/24 standardized matchups on paper, yet swings **+0.21 ft longer** and **+1.44 mph faster** with two strikes; **Kyle Schwarber** clears 8/24 mathematically but shows **+0.07 ft** longer swings in 2024. State leverage alone never proves a player can execute the adjustment.

## Slide 6 — Practice targets for Cruz and Garcia (2 min)

Both smaller-change examples assume one out in a tied bottom of the ninth against a right-hander. With second and third occupied, Adolis Garcia clears +0.316 points before adjusting for recalibration and intentional walks. That estimate falls to +0.159 points afterward. Compare it with Cruz below.

### Oneil Cruz

- **Trigger:** Bottom 9th tied, runners on 1st & 3rd, 1 out vs. RHP (plus LHP tied 1st & 3rd `+0.519 pp` and down-one 1st & 3rd `+0.302 pp` under combined stress).
- **Observed adjustment evidence:** Largest repeated two-strike mechanical adjustment in the cohort (−0.49 ft swing length, −4.2° attack angle, −3.24 mph bat speed in 2024; confirmed −0.38 ft / −3.87° in 2025).
- **Modeled exchange target:** At −2 pp K / −0.5 pp HR (**7.9% relative K cut, 14.0% relative HR cut**), baseline worst-case net WP is **+0.303 pp** (continuous LP min K = **1.93 pp**); under calibrated non-IBB risk it remains strictly positive at **+0.234 pp** (**+0.181 pp** under all combined stresses). At −4/−1 pp, worst-case net WP reaches **+0.607 pp** baseline and **+0.396 pp** under full combined stress.
- **Failure states:** Do **not** use with bases empty, 2 outs, or trailing by 2+. Stop if weak contact/GDP share spikes or intentional walk removes the swing opportunity.
- **Honest boundary:** Observed two-strike mechanics confirm capacity to alter the swing, not measured voluntary PA outcomes; verify in blocked practice sessions before game deployment.

---

## Slide 7 — Historical Frequency & Hand-Specific Exposure (2 min)

Across all **17,204 eligible 2025 starts** for the 27 hitters:
- Across the broader historical comparison groups for the 12 templates, the 27 hitters logged **67 hand-specific comparable starts** in 2025 (586 total with 1 out and a runner on 3rd; **15** tied in the bottom of the ninth or later including two bases-loaded starts, of which **6** ended in pitchless intentional walks).
- Under the fixed −2/−0.5 pp reference dose, **2,600** starts are strictly positive (`> 1e-12`), **137** clear +0.10 pp, and **30** clear +0.30 pp under full delivery (7 of the 30 ended in pitchless IBBs; kept in the pre-turn denominator to prevent future leakage).
- Under the progressive baseline multi-endpoint stress test, **4 actual 2025 starts** survive (**3 for Lawrence Butler**, **1 for Adolis Garcia**; continuous LP adds 2 contrast-only interior points for McMahon and Hernandez). Adding simultaneous weak-contact, walk-loss, attempt-cost, and calibrated non-IBB stress narrows those **4 actual starts to 1** (Lawrence Butler `TBA202506300:068`, **+0.348 pp**).
- **Why zero 2025 actual survivors does not disqualify Cruz or Olson:** Exposure in one season is small-sample schedule noise (e.g., Butler had 0 vs. LHP and 1 vs. RHP in tied B9 2nd & 3rd). Conditional recommendations rest on state value plus adjustability evidence, not one-season schedule luck.
- **No season-wins multiplication:** Per-turn counterfactual WP gains are local accounting estimates, never additive season wins.

---

## Slide 8 — Same-Dose Stress Tests & Key Risks (3 min)

Evaluating the exact same `−4/−1 pp` dose across all 12 endpoints under simultaneous conservative assumptions (`case_candidate_joint_stress_summary.csv`):

| Same-dose stress layer (`−4/−1 pp`, all 12 endpoints) | Standardized (of 31) | Actual 2025 (of 4) | Key risk illustrated |
| --- | ---: | ---: | --- |
| Baseline (`frozen`, unconditional) | **31** | **4** | Requires 14%–17% rel. K cut & 23%–31% rel. HR cut |
| +25% weak-contact substitution | **24** | **3** | Popups/weak grounders erode K-recovery gain |
| +0.5 pp walk loss & 0.05 pp attempt cost | **25** | **3** | Garcia drops to +0.279 pp (below +0.30 pp hurdle) |
| +Weak contact, walk loss & attempt cost | **22** | **3** | Compounding contact + patience penalties |
| Calibrated 3-family non-IBB opportunity scaling | **27** | **3** | Pre-decision IBB dilution (`37` observed vs `1.71` frozen, `30.50` calibrated) |
| **All conservative stresses combined** | **15** | **1** | **Sole actual survivor: Butler `TBA202506300:068` (+0.348 pp)** |

- **Additional fragility diagnostics:**
  - **Execution shortfall:** Holding HR loss at 1 pp, **Adolis Garcia** requires **>3.74 pp K reduction** to stay above +0.30 pp (a 6.6% shortfall eliminates it), versus 2.81–3.39 pp across Butler's three turns.
  - **Neutral reference sensitivity:** All **144/144** strict passes (and 31/31 repeaters) agree under legacy and common historical 24-cell weights; under equal `1/24` uniform weights, **52/144** (`6/31` repeaters: Olson 4, Garcia 2; `2/4` actual starts) stay strictly negative across all 6 endpoints.
  - **Low-dose sensitivity:** Both `−2/−0.5 pp` practice targets remain positive under calibrated non-IBB scaling (`+0.234 pp` Cruz, `+0.159 pp` Garcia) but fall below the +0.30 pp screen—so both baseline (31) and combined-stress (15) priority sets are reported side-by-side.

---

## Slide 9 — Validation, Practice Protocol & Final Recommendation (2 min)

- **Model validation ([decision_slice_validation.csv](../results/strategy-v7/decision_slice_validation.csv)):**
  - Contextual Dirichlet–Multinomial HOA beats cohort count priors on 2025 log loss (`2.31078` vs. `2.35182`); prior-only 3-family calibration improves log loss in **7/7** rolling seasons.
  - Monotone tree WP beats stationary Markov overall (`0.46388` vs. `0.46480`, 0 score reversals), while stationary edges out tree in late-close (`0.39008` vs. `0.39207`) and extra innings (`0.52076` vs. `0.52344`) — justifying dual-model agreement.
  - **Local calibration warning:** On the 165-start tied-last R3 1-out replay check, the model predicts 66.3% scoring vs. 57.6% observed (62.2% vs. 52.7% exactly one run).
  - **Mechanics vs. outcomes:** Partial pooling cuts 2025 mechanical MSE by 60% / 52% / 26% vs. league average, whereas individual fair-contact shifts do not transfer (`r = 0.093`; broad one-strike pass overlap is 2/27 = chance; tight overlap is 0/27).
- **How a club validates before game deployment:** Run a **blocked randomized practice pilot** (`player × session × count × pitch-design`) with intention-to-treat analysis retaining all takes, misses, fouls, and noncompliance, built around **complete randomly assigned plate appearances** to measure joint K, HR, BB, and contact-quality shifts directly.
- **Final decision rule:** Default to **HOA** in low-leverage, bases-empty, two-out, and down-two states. Use the **648-matchup state/hand decision lookup** to target WCA conditionally in **tied late R3 (<2 out)** states and the narrower **down-one 1st & 3rd** exception—prioritizing the **5 confirmed repeaters** (Cruz, Butler, Olson, Garcia, Hernandez; McMahon provisional), testing the **15 combined-stress matchups** and **Cruz/Garcia low-dose targets** first in controlled practice, while keeping operational game certification on HOA until assigned-intent evidence confirms reliable execution.
