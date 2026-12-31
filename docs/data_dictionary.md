# Data Dictionary & Provenance

This document details the data sources, reconciliation and exclusion rules, and complete table inventory for `data/` and `results/`.

---

## 1. Data Sources

1. **Retrosheet play-by-play, game logs, and raw event rules (2015–2025):**
   - Parsed plays and game logs are pinned by exact download URL, timestamp, HTTP metadata, and SHA-256 hash in `data/raw/retrosheet/*.json`.
   - For the supplied event archives the original URLs and retrieval dates are unknown. The [data audit](../data/processed/data_validation.json) records those fields as null alongside file hashes. Local raw mirrors are excluded from Git. Raw event archives in `data/raw/retrosheet_rules/` supply scheduled game length (7 vs. 9 innings), extra-inning automatic-runner flags, mid-turn substitutions, and pitch-bearing administrative records (preserved byte-for-byte; `2020seve.zip` spans multiple seasons and is inventoried by actual contents rather than filename).
2. **MLB Baseball Savant / Statcast pitch tracking (2024–2025):**
   - The supplied Statcast archive contains **1,531,043 total pitch rows**: **1,424,426 regular-season rows**, 79,504 spring-training rows, and 27,113 postseason rows (non-regular-season rows are excluded from the analysis).
   - For the **27-player cohort**, all **134,310 regular-season pitch/count records** (64,831 in 2024; 69,479 in 2025) are retained—including takes, misses, fouls, and non-terminal pitches. This includes 642 `automatic_ball` and 18 `automatic_strike` administrative rows, which remain in the count audit but never enter swing-mechanics models.
   - For the **league-wide mechanics table** (`data/processed/mechanics_league.parquet`), all **1,424,426 regular-season pitch opportunities** (keyed by `game_pk`, `at_bat_number`, `pitch_number`, 25 columns) are stored with takes keeping structurally missing bat-tracking measurements (never zero-filled). Source and output SHA-256 hashes are recorded in [mechanics_league.json](../data/processed/mechanics_league.json) and `data/processed/pitch_provenance.json` (original upstream acquisition query and retrieval timestamp are explicitly disclosed as null).
   - *Features omitted in this release:* Sprint speed, defensive alignment, and intercept-depth variables are not used; adding them would require separate pre-decision validation.
3. **Chadwick Bureau player register:**
   - Supplies a one-to-one crosswalk between Retrosheet IDs and MLBAM IDs (`24,672` records, commit and SHA-256 hashes pinned in `data/raw/chadwick/provenance_manifest.json`).

---

## 2. Cleaning, Reconciliation & Exclusion Rules

- **Accepted games & turns:** Out of **25,191** regular-season games (2015–2025), **25,188 games** and **1,909,015 eligible turn starts** reconcile cleanly on final home/away scores, winners, outs, and completed PAs. Statcast final scores provide an independent second-source check across all **4,859** modern regular-season games (2024–2025).
- **Three quarantined games:** Three games are excluded due to source data anomalies—`PIT201609290` (tie game), `BOS201705020` (source out-count discrepancy), and `ANA201904040` (duplicate/conflicting play keys).
- **Turn-start reconstruction:** Every turn starts *before* the terminal pitch. Administrative no-play (`NP`) records recover pre-substitution batter/pitcher identities when unambiguous, without overriding mandatory automatic extra-inning runner placement. Substituted-batter turns remain in the opportunity ledger (`eligible_start`) but are excluded from hitter-response estimation (`hoa_estimation_eligible = False`) so a starter is not credited with a pinch-hitter's outcome. Across all 17,204 cohort starts in 2025, 17,201 carry `"L"` or `"R"` pitcher handedness and 3 carry `"U"` (unknown in source register; 0 fall inside the 12 comparison groups).
- **Special plays & edge cases:** Pitchless intentional walks and runner-only turn endings (such as a caught stealing for the third out) remain explicit observations. Intervening runs and terminal-play runs are tracked separately so a hypothetical walk-off terminates at the first winning event. Called-game terminal records contribute to win-probability training but are excluded from the play-transition kernel, and half-inning continuations use only complete non-walk-off halves. Positive third-out force/batter-before-first flags are restricted to unambiguous two-out cases (`/FO` or direct ground-ball out before first).
- **Suspended games:** Window assignment uses the reconciled completion date (`analysis_game_date`) when available so a suspended game never splits across training and validation periods.

---

## 3. Current Run Outputs (`results/strategy-v7/`)

Every `results/<run-id>/` directory is immutable and records exact code, configuration, and input/output SHA-256 hashes in `manifest.json` (`results/strategy-v6/` is preserved untouched as the prior release fixture). Win-probability gains are stored on the `0–1` scale internally (display `_pp` columns multiply by 100 for percentage points). Dose columns (`k_drop`, `hr_loss`, `bb_loss`) always record absolute transferred probability mass alongside explicit relative donor shares (`relative_k_share`, `relative_hr_share`). Unsupported absolute levels stay null—never silently clipped or zero-filled.

| Artifact | Row meaning & keys | Producer / consumer |
| --- | --- | --- |
| `event_prices.parquet` | Query × replacement law ((17,204 actual + 648 standardized) × 3 laws = 53,556 rows) with full remaining-half run distributions (`P0`, `P1`, `P2+`, `P3+`, `P≥1`, tie/win tails, `E[runs]`), `p_ibb`, `supported_branch_mass`, and weak/GDP conditional values; `(query_id, replacement)` | `valuation.prices` / candidate evaluator & case matrix |
| `candidate_responses.parquet` | Query × action × dose (964,008 rows, zstd-9 compressed, 46 MB) with decoupled `mechanical_hypothesis`, `replacement_law`, `pathway_status`, and relative donor shares; `(query_id, action_id, dose_id)` | `policy.pipeline` / conditional choice & sensitivity |
| `case_decision_matrix.parquet`, `case_decision_matrix.csv` | Unified 648-row standardized decision tool (`27 hitters × 2 hands × 12 state families`) with 7-category conditional `case_decision` (including `neutral_reference_or_contact_sensitive`), hand-specific exposure (`actual_2025_comparable_starts_hand` vs. `_all_hands`), full neutral min/max bounds, combined-stress priority layer, and `operational_certification` | `policy.case_matrix` / presentation & decision tables |
| `player_decision_summary.csv` | One complete decision row per hitter for all 27 cohort hitters (standardized baseline/combined/uniform passes, payoff ranges, 2025 exposure, 2024/2025 mechanics, case tier, and operational certification) | `policy.case_matrix` / roster table |
| `state_decision_map.csv` | 12 standardized state families with median worst WP (`−2/−0.5` full vs. `−4/−1` all-12), repeater baseline & combined-stress counts, strict negative neutral counts (`legacy+hist` and `uniform`), P0/P1/P2+ shifts, and comparable both-hands 2025 exposure (`sum = 67`) | `policy.case_matrix` / state map |
| `player_adjustability.csv` | 27-player mechanics (2024 full/H1/H2 + 2025 full deltas, SE, 90% CIs, ESS, coverage, max SMD, grades) reported separately from matched-swing outcome shifts | `policy.case_matrix` / adjustability evidence |
| `full_distributions_examples.csv` | Full `P(0)`, `P(1)`, `P(2+)`, `P(≥1)`, `P(≥win)`, `E[runs]`, and WP under HOA vs. WCA (`−2/−0.5` and `−4/−1`) for priority actual starts and Butler standardized controls | `policy.case_matrix` / distribution examples |
| `neutral_reference_comparison.csv`, `neutral_endpoints.csv`, `neutral_league_cutoffs.json` | Complete 24-cell `legacy_event_weighted`, `common_historical_24`, and `common_uniform_24` neutral schedules (with exact covered weights), all 6 contact × delivery neutral endpoints per query & dose, and league 5.472/3.769 cutoff verification | `valuation.neutral` / sacrifice & classifier audit |
| `case_candidate_joint_stress.csv`, `case_candidate_joint_stress_summary.csv` | Same-dose joint extended sensitivity repricing the 31 standardized conditional candidates + 4 actual survivors across frozen & calibrated HOA, tree & stationary continuations, ordinary & ground contact, 3 high-delivery mixtures, unconditional & non-IBB denominators, and weak/walk/cost stresses at `2_05` and `4_1` doses | `policy.stress` / combined conservative priority layer |
| `contact_quality_stress.csv`, `walk_loss_stress.csv`, `ibb_and_calibration_sensitivity.csv` | Weak-contact (0/10/25%), split K/HR recipient, supported 10% GDP, walk-loss (0–1 pp) × attempt-cost, and 2024 prior-only 3-family calibrated IBB sensitivity tables | `policy.stress` / robustness & risk tables |
| `decision_slice_validation.csv` | Consolidated 2025 tree vs. stationary log-loss/Brier slices, local transport calibration warnings (including the 165-start tied-last R3 1-out check), and 3-family calibration scores | `policy.case_matrix` / validation summary |
| `recommendations.parquet` | Primary reference response per actual 2025 turn (with `adverse_boundary_status` & `adverse_crossing_in_domain`); `query_id` | `policy.pipeline` / default sensitivity-region view |
| `conditional_policy.parquet` | WP-maximizing finite-grid candidate per turn & delivery mixture; `(query_id, assumption_set_id)` | `policy.pipeline` / WP-only scenario summary |
| `strict_sacrifice_policy.parquet` | Strict-sacrifice-first candidate per turn & delivery mixture (`unsupported`, `no_qualifying_sacrifice`, `qualifying_strict_sacrifice`); `(query_id, assumption_set_id)` | `policy.pipeline` / sacrifice-constrained summary |
| `objective_comparison.csv`, `strict_repeated_by_hitter.csv` | Mixture-level counts separating fixed WP, fixed strict, grid WP, strict-among-WP, strict grid, strict ordinary, and strict repeated | `policy.pipeline` / headline comparison table |
| `joint_stress_summary.csv`, `joint_stress_tests.csv`, `joint_stress_endpoints.csv` | Dual-model (tree + stationary Markov) and dual-contact-mix (ordinary + ground) stress test for repeated-mechanics hitters with walk-loss support | `policy.pipeline` / robustness checks |
| `continuous_stress.csv`, `standardized_continuous_stress.csv`, `continuous_cost_sensitivity.csv` | Continuous SciPy HiGHS LP feasibility bounds, shortfall limits, and single-charged monotone attempt-cost sensitivity on actual and standardized populations | `policy.continuous` / feasibility & fragility checks |
| `player_opportunities.csv`, `state_opportunities.csv` | Actual 2025 per-hitter (27 rows) and per-state exposure summaries | `policy.pipeline` / exposure diagnostics |
| `threshold_sensitivity.csv`, `cost_sensitivity.csv` | Named delivery mixture × hurdle & attempt cost (with `1e-12` tolerance) | `policy.pipeline` / sensitivity charts & tables |
| `mechanics_estimates.csv`, `mechanics_profiles.csv`, `mechanics_transfer.csv`, `tracking_by_outcome.csv`, `contact_profile_downstream.csv` | League bat-tracking overlap/matched contrasts, Empirical Bayes forecasts, 2024→2025 transfer MSE/coverage, tracking missingness audit, and downstream contact-shape checks | `mechanics.estimate` / adjustability diagnostics |
| `fixed_response_intervals.csv` | Archived 378 standardized query × delivery/null paired bootstrap bounds (200 draws) | `evaluation.policy` / narrowly scoped uncertainty |
| `practice_candidates.csv`, `practice_power.csv` | Repeated-mechanics candidates and illustrative per-pitch randomized practice power curves | `evaluation.practice` / pilot design |
| `policy_summary.json`, `mechanics_summary.json` | Summary counts, solver/fold diagnostics, tolerances, and scope notes | Pipeline stages / report rendering |

---

## 4. Complete Table Inventory

| Table | Rows | Columns | What one row represents |
| --- | ---: | ---: | --- |
| [data/processed/cohort_turns.parquet](../data/processed/cohort_turns.parquet) | 33,235 | 97 | One regular-season cohort turn start (including unlinked/incomplete starts) |
| [data/processed/event_audit.parquet](../data/processed/event_audit.parquet) | 34,426 | 252 | One official component play in a cohort turn with full linkage fields |
| [data/processed/game_audit.csv](../data/processed/game_audit.csv) | 25,643 | 49 | One game's acceptance, reference totals, and reconciliation status |
| [data/processed/game_linkage.csv](../data/processed/game_linkage.csv) | 4,859 | 8 | Retrosheet-to-Statcast game linkage check |
| [data/processed/games.parquet](../data/processed/games.parquet) | 25,643 | 49 | Combined official games & reconciliation table (2015–2025) |
| [data/processed/games_2015.parquet](../data/processed/games_2015.parquet) | 2,466 | 48 | 2015 official games & reconciliation |
| [data/processed/games_2016.parquet](../data/processed/games_2016.parquet) | 2,464 | 48 | 2016 official games & reconciliation |
| [data/processed/games_2017.parquet](../data/processed/games_2017.parquet) | 2,469 | 48 | 2017 official games & reconciliation |
| [data/processed/games_2018.parquet](../data/processed/games_2018.parquet) | 2,465 | 48 | 2018 official games & reconciliation |
| [data/processed/games_2019.parquet](../data/processed/games_2019.parquet) | 2,467 | 49 | 2019 official games & reconciliation |
| [data/processed/games_2020.parquet](../data/processed/games_2020.parquet) | 951 | 48 | 2020 official games & reconciliation |
| [data/processed/games_2021.parquet](../data/processed/games_2021.parquet) | 2,467 | 48 | 2021 official games & reconciliation |
| [data/processed/games_2022.parquet](../data/processed/games_2022.parquet) | 2,471 | 48 | 2022 official games & reconciliation |
| [data/processed/games_2023.parquet](../data/processed/games_2023.parquet) | 2,472 | 48 | 2023 official games & reconciliation |
| [data/processed/games_2024.parquet](../data/processed/games_2024.parquet) | 2,473 | 48 | 2024 official games & reconciliation |
| [data/processed/games_2025.parquet](../data/processed/games_2025.parquet) | 2,478 | 48 | 2025 official games & reconciliation |
| [data/processed/pitches_2024.parquet](../data/processed/pitches_2024.parquet) | 64,831 | 53 | One 2024 regular-season cohort Statcast pitch/count record |
| [data/processed/pitches_2025.parquet](../data/processed/pitches_2025.parquet) | 69,479 | 53 | One 2025 regular-season cohort Statcast pitch/count record |
| [data/processed/player_crosswalk.csv](../data/processed/player_crosswalk.csv) | 24,672 | 8 | One versioned Chadwick RetroID ↔ MLBAM player record |
| [data/processed/primary_outcome_counts.csv](../data/processed/primary_outcome_counts.csv) | 1,004 | 5 | Counts of exclusive canonical outcomes across source populations |
| [data/processed/sample_flow.csv](../data/processed/sample_flow.csv) | 55 | 4 | Year × processing-stage observation flow counts |
| [data/processed/source_primary_flag_counts.csv](../data/processed/source_primary_flag_counts.csv) | 66 | 19 | Year × game-type counts of overlapping source event flags |
| [data/processed/statcast_games.csv](../data/processed/statcast_games.csv) | 4,859 | 9 | One Statcast game with clubs, date, and final-score linkage fields |
| [data/processed/turn_linkage.csv](../data/processed/turn_linkage.csv) | 33,231 | 11 | One cohort Statcast batting segment and its Retrosheet match status |
| [data/processed/turns_2015.parquet](../data/processed/turns_2015.parquet) | 186,900 | 88 | 2015 ordered batting turns (with acceptance/eligibility flags) |
| [data/processed/turns_2016.parquet](../data/processed/turns_2016.parquet) | 187,680 | 88 | 2016 ordered batting turns |
| [data/processed/turns_2017.parquet](../data/processed/turns_2017.parquet) | 188,608 | 88 | 2017 ordered batting turns |
| [data/processed/turns_2018.parquet](../data/processed/turns_2018.parquet) | 188,245 | 88 | 2018 ordered batting turns |
| [data/processed/turns_2019.parquet](../data/processed/turns_2019.parquet) | 189,653 | 88 | 2019 ordered batting turns |
| [data/processed/turns_2020.parquet](../data/processed/turns_2020.parquet) | 70,667 | 88 | 2020 ordered batting turns |
| [data/processed/turns_2021.parquet](../data/processed/turns_2021.parquet) | 185,015 | 88 | 2021 ordered batting turns |
| [data/processed/turns_2022.parquet](../data/processed/turns_2022.parquet) | 185,541 | 88 | 2022 ordered batting turns |
| [data/processed/turns_2023.parquet](../data/processed/turns_2023.parquet) | 187,677 | 88 | 2023 ordered batting turns |
| [data/processed/turns_2024.parquet](../data/processed/turns_2024.parquet) | 186,243 | 88 | 2024 ordered batting turns |
| [data/processed/turns_2025.parquet](../data/processed/turns_2025.parquet) | 187,106 | 88 | 2025 ordered batting turns |
| [results/action_values.csv](../results/action_values.csv) | 1,890 | 94 | Standardized hitter × state × hand × fixed-response contrasts |
| [results/action_values.parquet](../results/action_values.parquet) | 1,890 | 94 | Parquet version of `action_values.csv` |
| [results/branch_values.parquet](../results/branch_values.parquet) | 99,252 | 33 | Every legal joint branch under natural hitting for standardized queries |
| [results/capacity.csv](../results/capacity.csv) | 27 | 37 | Per-hitter frozen directional mechanics & support diagnostics |
| [results/case/annual_parameters.csv](../results/case/annual_parameters.csv) | 700 | 6 | Rolling annual forecast scores, offsets, and scorer agreement checks |
| [results/case/case_exposure.csv](../results/case/case_exposure.csv) | 27 | 7 | Cohort hitter actual late-game exposure counts |
| [results/case/case_hitters.csv](../results/case/case_hitters.csv) | 27 | 36 | Cohort hitter matched-swing pass counts and profiles |
| [results/case/challenger_1_2025.csv](../results/case/challenger_1_2025.csv) | 7 | 35 | 2025 scores for 1-family calibrated challenger |
| [results/case/challenger_3_2025.csv](../results/case/challenger_3_2025.csv) | 7 | 35 | 2025 scores for 3-family calibrated challenger |
| [results/case/challenger_6_2025.csv](../results/case/challenger_6_2025.csv) | 7 | 35 | 2025 scores for 6-family calibrated challenger |
| [results/case/continuation_after_swing.csv](../results/case/continuation_after_swing.csv) | 8 | 12 | Count continuation after one-strike swings |
| [results/case/continuation_prices.csv](../results/case/continuation_prices.csv) | 22 | 6 | Historical continuation price summaries by era/state |
| [results/case/delta_ledger_2025.csv](../results/case/delta_ledger_2025.csv) | 17,204 | 19 | Per-turn 2025 contrast ledger |
| [results/case/earlier_protection.csv](../results/case/earlier_protection.csv) | 972 | 23 | Broad-matched earlier-protection contrasts by hitter/year/price |
| [results/case/earlier_protection_tight.csv](../results/case/earlier_protection_tight.csv) | 972 | 23 | Tight-matched earlier-protection contrasts |
| [results/case/event_prices.csv](../results/case/event_prices.csv) | 624 | 16 | Historical event-value table by era and base-out state |
| [results/case/family_scores.csv](../results/case/family_scores.csv) | 108 | 9 | Event-family proper scoring benchmarks |
| [results/case/fold_inputs.csv](../results/case/fold_inputs.csv) | 8 | 9 | Prior-only rolling fold sizes and coverage |
| [results/case/half_inputs.csv](../results/case/half_inputs.csv) | 11 | 8 | Annual half-inning reconciliation counts |
| [results/case/hitter_cards.csv](../results/case/hitter_cards.csv) | 27 | 50 | Full 27-hitter case summary cards |
| [results/case/hitter_transfer.csv](../results/case/hitter_transfer.csv) | 12 | 10 | Year-to-year hitter fair-contact transfer check |
| [results/case/late_check.csv](../results/case/late_check.csv) | 15 | 22 | Direct late-half historical hurdle checks |
| [results/case/leverage_calibration.csv](../results/case/leverage_calibration.csv) | 120 | 20 | Natural-outcome calibration across leverage slices |
| [results/case/matched_swing_diagnostics.csv](../results/case/matched_swing_diagnostics.csv) | 54 | 35 | Hitter-year matched-swing mechanical & outcome diagnostics |
| [results/case/observed_state_audit.csv](../results/case/observed_state_audit.csv) | 3,629 | 11 | State-cell audit of observed 2025 cohort opportunities |
| [results/case/offsets_1_fit_2024.csv](../results/case/offsets_1_fit_2024.csv) | 10 | 2 | 2024-fitted 1-family calibration offsets |
| [results/case/offsets_3_fit_2024.csv](../results/case/offsets_3_fit_2024.csv) | 10 | 4 | 2024-fitted 3-family calibration offsets |
| [results/case/offsets_6_fit_2024.csv](../results/case/offsets_6_fit_2024.csv) | 10 | 7 | 2024-fitted 6-family calibration offsets |
| [results/case/opportunity_test.csv](../results/case/opportunity_test.csv) | 84 | 22 | Prior-trained administrative IBB risk forecasts |
| [results/case/paired_win.csv](../results/case/paired_win.csv) | 12 | 14 | Paired tree vs. stationary win-model comparisons |
| [results/case/pitch_differences.csv](../results/case/pitch_differences.csv) | 8 | 12 | Paired pitch-level forecast log-loss differences |
| [results/case/pitch_models.csv](../results/case/pitch_models.csv) | 10 | 8 | Same-pitch temporal model scores (count/strike features) |
| [results/case/pitchless_summary.csv](../results/case/pitchless_summary.csv) | 3 | 15 | Administrative-only vs. tracked-pitch IBB reconciliation |
| [results/case/pooled_scores.csv](../results/case/pooled_scores.csv) | 24 | 14 | Pooled proper-scoring summary across rolling folds |
| [results/case/price_uncertainty.csv](../results/case/price_uncertainty.csv) | 120 | 15 | Game-resampled historical break-even price intervals |
| [results/case/profile_estimates.csv](../results/case/profile_estimates.csv) | 54 | 20 | Personal contact-shape estimates per hitter-year |
| [results/case/profile_parameters.csv](../results/case/profile_parameters.csv) | 12 | 5 | Fitted prior parameters for personal contact profiles |
| [results/case/profile_validation.csv](../results/case/profile_validation.csv) | 8 | 20 | Temporal validation of personal contact profiles |
| [results/case/query_audit.csv](../results/case/query_audit.csv) | 378 | 43 | Standardized query audit table |
| [results/case/replication.csv](../results/case/replication.csv) | 18 | 11 | Year-to-year pass overlap & hypergeometric replication tests |
| [results/case/rolling_scores.csv](../results/case/rolling_scores.csv) | 126 | 43 | Complete 7-year rolling calibration scores |
| [results/case/score_equivalence.csv](../results/case/score_equivalence.csv) | 48 | 8 | Independent scorer arithmetic verification |
| [results/case/sensitivity_counts.csv](../results/case/sensitivity_counts.csv) | 24 | 6 | Threshold pass counts across fixed-response assumptions |
| [results/case/shape_to_runs.csv](../results/case/shape_to_runs.csv) | 12 | 16 | Downstream one-run MSE checks for contact-shape substitution |
| [results/case/state_frontiers.csv](../results/case/state_frontiers.csv) | 1,440 | 28 | Full historical break-even price table (1,440 state/contact scenarios) |
| [results/case/swing_overlap.csv](../results/case/swing_overlap.csv) | 54 | 31 | Broad-matched swing overlap diagnostics |
| [results/case/swing_overlap_tight.csv](../results/case/swing_overlap_tight.csv) | 54 | 31 | Tight-matched swing overlap diagnostics |
| [results/case/thirty_starts.csv](../results/case/thirty_starts.csv) | 30 | 43 | The 30 actual 2025 starts clearing +0.3 pp WP under 100% reference delivery |
| [results/case/transport_validation.csv](../results/case/transport_validation.csv) | 105 | 16 | Historical replay vs. observed 2025 late-state transport checks |
| [results/case/uncertainty_boundary.csv](../results/case/uncertainty_boundary.csv) | 378 | 7 | Monte Carlo decision-boundary precision audit |
| [results/case/variant_pairs.csv](../results/case/variant_pairs.csv) | 42 | 17 | Pairwise calibration-variant score comparisons |
| [results/case/walk_links.csv](../results/case/walk_links.csv) | 154 | 16 | Linked 2024–2025 cohort intentional-walk records |
| [results/cohort_profiles.csv](../results/cohort_profiles.csv) | 54 | 10 | Hitter × season turn, PA, game, and pitch-link counts |
| [results/continuation_comparison.csv](../results/continuation_comparison.csv) | 10 | 5 | Tree vs. stationary win-model comparison slices |
| [results/decisions_2025.parquet](../results/decisions_2025.parquet) | 17,204 | 142 | Frozen reference certification ledger across all 2025 cohort starts |
| [results/decisions_by_hitter.csv](../results/decisions_by_hitter.csv) | 27 | 9 | Per-hitter summary of the reference certification ledger |
| [results/era_sensitivity.csv](../results/era_sensitivity.csv) | 1,890 | 11 | Full-history vs. 2022–2024 destination-kernel comparison |
| [results/frontiers.csv](../results/frontiers.csv) | 3,780 | 28 | Break-even K-drop intervals across HR/BB-loss grids |
| [results/frontiers.parquet](../results/frontiers.parquet) | 3,780 | 28 | Parquet version of `frontiers.csv` |
| [results/hitter_summary.csv](../results/hitter_summary.csv) | 27 | 16 | Per-hitter own-mix vs. standardized 14-query WP summary |
| [results/hitter_uncertainty.csv](../results/hitter_uncertainty.csv) | 135 | 6 | Per-hitter paired bootstrap quantiles across standardized queries |
| [results/hoa_baseline_benchmarks.csv](../results/hoa_baseline_benchmarks.csv) | 3 | 9 | Frozen contextual outcome model vs. count-prior baselines (2025) |
| [results/hoa_class_calibration.csv](../results/hoa_class_calibration.csv) | 174 | 6 | Class-by-class predicted vs. observed outcome frequencies |
| [results/hoa_predictions_2024.parquet/part-000.parquet](../results/hoa_predictions_2024.parquet/part-000.parquet) | 50,000 | 73 | Held-out 2024 natural-outcome predictions (part 0) |
| [results/hoa_predictions_2024.parquet/part-001.parquet](../results/hoa_predictions_2024.parquet/part-001.parquet) | 50,000 | 73 | Held-out 2024 natural-outcome predictions (part 1) |
| [results/hoa_predictions_2024.parquet/part-002.parquet](../results/hoa_predictions_2024.parquet/part-002.parquet) | 50,000 | 73 | Held-out 2024 natural-outcome predictions (part 2) |
| [results/hoa_predictions_2024.parquet/part-003.parquet](../results/hoa_predictions_2024.parquet/part-003.parquet) | 32,903 | 73 | Held-out 2024 natural-outcome predictions (part 3) |
| [results/hoa_predictions_2025.parquet/part-000.parquet](../results/hoa_predictions_2025.parquet/part-000.parquet) | 50,000 | 73 | Held-out 2025 natural-outcome predictions (part 0) |
| [results/hoa_predictions_2025.parquet/part-001.parquet](../results/hoa_predictions_2025.parquet/part-001.parquet) | 50,000 | 73 | Held-out 2025 natural-outcome predictions (part 1) |
| [results/hoa_predictions_2025.parquet/part-002.parquet](../results/hoa_predictions_2025.parquet/part-002.parquet) | 50,000 | 73 | Held-out 2025 natural-outcome predictions (part 2) |
| [results/hoa_predictions_2025.parquet/part-003.parquet](../results/hoa_predictions_2025.parquet/part-003.parquet) | 33,385 | 73 | Held-out 2025 natural-outcome predictions (part 3) |
| [results/observed_opportunities_2025.parquet](../results/observed_opportunities_2025.parquet) | 86,020 | 30 | Actual 2025 cohort starts × 5 fixed conditional scenarios |
| [results/observed_outcomes.csv](../results/observed_outcomes.csv) | 83 | 4 | Annual counts of exclusive `primary|contact` outcomes |
| [results/observed_states.csv](../results/observed_states.csv) | 7,115 | 11 | Annual counts by full signed-margin/rule game state |
| [results/queries.csv](../results/queries.csv) | 378 | 23 | Prespecified standardized hitter × state × pitcher-hand queries |
| [results/queries.parquet](../results/queries.parquet) | 378 | 23 | Parquet version of `queries.csv` |
| [results/response_envelopes.csv](../results/response_envelopes.csv) | 378 | 20 | HiGHS linear-programming response bounds per query |
| [results/response_envelopes.parquet](../results/response_envelopes.parquet) | 378 | 20 | Parquet version of `response_envelopes.csv` |
| [results/state_summary.csv](../results/state_summary.csv) | 3,629 | 13 | Actual 2025 cohort state-cell exposure counts |
| [results/threshold_curve.csv](../results/threshold_curve.csv) | 5 | 5 | Reference certification pass counts across practical WP thresholds |
| [results/uncertainty_draws.parquet](../results/uncertainty_draws.parquet) | 378,000 | 9 | All 200 paired shared-game bootstrap draws × 1,890 standardized contrasts |
| [results/uncertainty_intervals.csv](../results/uncertainty_intervals.csv) | 1,890 | 21 | Paired bootstrap 95% intervals and Monte Carlo diagnostics |
| [results/uncertainty_precision.csv](../results/uncertainty_precision.csv) | 1,890 | 17 | Lower-quantile Monte Carlo precision diagnostics |
| [results/unsupported_queries.csv](../results/unsupported_queries.csv) | 0 | 0 | Failed standardized queries (empty = none failed) |
| [results/unsupported_queries.parquet](../results/unsupported_queries.parquet) | 0 | 0 | Parquet version of `unsupported_queries.csv` |
| [results/win_predictions_2024.parquet](../results/win_predictions_2024.parquet) | 182,903 | 14 | Held-out 2024 win-probability predictions |
| [results/win_predictions_2025.parquet](../results/win_predictions_2025.parquet) | 183,385 | 15 | Held-out 2025 win-probability predictions |

Full machine-readable field types, units, missing counts, and file sizes live in [results/data_dictionary.json](../results/data_dictionary.json), [results/case/data_dictionary.json](../results/case/data_dictionary.json), and [results/strategy-v7/data_dictionary.json](../results/strategy-v7/data_dictionary.json).

---

## Source Attribution

- **Retrosheet:** Play-by-play and game logs are obtained free of charge from and copyrighted by [Retrosheet](https://www.retrosheet.org/) ([parsed plays](https://www.retrosheet.org/downloads/plays.html), [game logs](https://www.retrosheet.org/gamelogs/index.html), [event format](https://www.retrosheet.org/eventfile.htm), [data-use policy](https://www.retrosheet.org/notice.htm)).
- **Chadwick Bureau:** Player identifiers come from the [Chadwick Bureau Register](https://github.com/chadwickbureau/register) under the Open Data Commons Attribution License 1.0.
- **MLB Baseball Savant / Statcast:** Pitch- and bat-tracking data follow [Statcast field definitions](https://baseballsavant.mlb.com/csv-docs); MLB's source-data rights and terms apply.
- **Case prompt:** Original Diamond Dollars Case Competition prompt by Vince Gennaro.
