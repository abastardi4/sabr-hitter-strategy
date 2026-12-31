# When should a hitter give up power for contact?

Imagine a tied baseball game. The home team is batting in the bottom of the ninth inning. A runner stands on third base, 90 feet from home. There is one out.

A home run wins the game. So can a fly ball that an outfielder catches. If the runner waits for the catch and beats the throw home, the batter is out, but the team wins. A strikeout usually leaves the runner on third and gives the next hitter just one out to work with.

**Would you ask the hitter to shorten his swing if it meant fewer strikeouts but also fewer home runs?**

Our best place to test that idea is a tie in the bottom of the ninth with **one out and runners on first and third**. That situation accounts for 11 of the 15 matchups that still qualified when we made several unfavorable assumptions at once. A ground ball can also end the inning with a double play, so the kind of contact matters.

**For a game today, keep the usual swing.** The data show how players have swung in different situations. They cannot tell us whether asking a particular hitter to shorten his swing will produce the trade we modeled. The practical result is a shortlist for a controlled practice test.

This guide explains the 27-hitter study for the [2026 SABR Diamond Dollars case](project_prompt.pdf). The first three sections cover the decision. The later sections explain how we checked it and how to reproduce the calculations.

- [What changes when the score changes?](#one-hitter-two-scores)
- [How do we decide what qualifies?](#what-counts-as-a-good-trade)
- [Which situations and players qualify?](#where-to-test-the-idea)
- [How often did these situations occur?](#what-happened-in-2025)
- [How reliable are the estimates?](#how-much-to-trust-the-numbers)
- [What should a team try next?](#a-practice-test)
- [How do the models work?](#inside-the-calculation)
- [How can I verify a result?](#checking-the-results)

## One hitter, two scores

**The rules you need.** In a typical inning, each team gets a turn to bat. The visitors bat first (the top half), then the home team (the bottom half). Three outs end a half. A runner scores one run by reaching home after touching first, second and third in order. The team with more runs wins. A tie after nine innings normally sends the game to extra innings.

In the bottom of the ninth or later, the game ends as soon as the home team takes the lead. This is a *walk-off*. A game-ending home run can still count multiple runs. The visitors must defend a lead in the bottom half.

**Power** here means the ability to hit home runs. **Contact** here means putting the ball in play, including plays that produce outs. A strikeout usually ends a batter’s turn on a third strike. A walk normally sends the hitter to first after four balls. A double play gives the defense two outs on one play.

### The change we priced

We compared each hitter's usual mix of outcomes with a hypothetical change. Think of 100 similar trips to the plate. In the **larger change**, four strikeouts and one home run become five other balls put in play, on average. Some become hits. Others become outs. We did **not** assume five extra hits.

| Outcome | Smaller change per 100 turns | Larger change per 100 turns |
| --- | ---: | ---: |
| Strikeouts | −2 | −4 |
| Home runs | −0.5 | −1 |
| Other balls put in play | +2.5 | +5 |
| Change in total turns | 0 | 0 |

Half a home run per 100 means one fewer home run per 200 on average. Each column keeps the same ratio of four strikeouts avoided per home run lost. Those are **assumptions** we can vary. Neither column is a measured effect of coaching. A shorter swing is one possible way to try to make contact more often.

The [case](project_prompt.pdf) focuses on 27 hitters who combine home-run power with frequent strikeouts. It supplied the roster in advance. Our conclusions apply to those hitters and the changes we tested.

The files call the usual approach **HOA** (hitter-optimized approach) and the situation-specific alternative **WCA** (win-creation approach). We estimate the usual approach from observed outcomes. Its name does not establish that any player's current swing is optimal.

### Lawrence Butler against a right-handed pitcher

Put Butler in the bottom of the ninth with one out and a runner on third alone. Compare a tie with a two-run deficit. Keep the hitter, pitcher hand, inning, outs and runners fixed. Both situations are constructed comparisons. For this example, assume the larger change works in full and the extra balls in play follow the ordinary mix of non-home-run contact.

<!-- butler -->

| Score | Approach | 0 runs | 1 run | 2+ runs | Win chance | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tied | Usual | 36.00% | 57.92% | 6.08% | 80.060% | — |
| Tied | More contact | 34.48% | 60.48% | 5.04% | 80.880% | +0.820 pp |
| Down two | Usual | 36.03% | 44.86% | 19.11% | 14.286% | — |
| Down two | More contact | 34.51% | 46.87% | 18.62% | 14.088% | −0.198 pp |

<!-- /butler -->

**Read across a row.** The three run columns cover the batting team from the start of Butler's turn through the end of that half-inning, including later batters. They add to 100% before rounding. The win column covers the whole game, including possible extra innings. Its change is measured in **percentage points (pp)**. Going from 80% to 81% is a gain of one point.

**Tied.** The chance of no runs drops from 36.00% to 34.48%. That gives the team more ways to win immediately. The modeled win chance climbs from 80.060% to 80.880%. Even if the team scores nothing this inning, it can still win in extras. That explains why its win chance is higher than its chance of scoring now.

**Down two.** One run still leaves the team behind. It needs two to tie and three to win immediately. The chance of exactly one run rises by 2.01 points, while the chance of two or more falls by 0.49 points. The model estimates a **0.198-point loss** in win probability. It estimates the eventual winner separately from the run distribution, so subtracting those run percentages alone will not give the win change.

**Why Butler's tied example is not automatically a recommendation.** His win estimate improves by 0.820 points in this example. But the two ways we measure the usual cost in runs disagree about whether he actually gives anything up. That matters because the case specifically asks about a sacrifice. The example explains the score effect. A different Butler situation makes the practice shortlist.

[See the four underlying rows](../results/strategy-v7/full_distributions_examples.csv) by filtering for Butler, `ordinary`, `HOA` and `WCA_4_1` in `tied_last_runner_third` and `down_two_last_runner_third` against `R`.

## What counts as a good trade?

A coach asking “Which swing gives us the best chance to win?” can accept an adjustment that helps in every situation. The [case prompt](project_prompt.pdf) asks a narrower question. When might a hitter give up some ordinary run production to make exactly one run more likely and improve the team's chance to win?

We call a change a **strict sacrifice** when it meets three conditions.

1. **Winning becomes more likely.** For the practical shortlist, the win gain must clear 0.30 percentage points. For scale, a change from 50.00% to 50.30% is right at that bar. We chose the bar to screen out small modeled differences. It is a judgment call, not a statistical significance test.
2. **Exactly one run becomes more likely** over the rest of the current half-inning. That is different from *at least one*, which includes two or more.
3. **Ordinary run production falls.** We also value the change away from this particular score and inning. We ask whether it costs expected runs across a reference mix of situations. This is the project's *neutral* comparison. Both the original event-based calculation and a common historical mix of base and out situations must show a loss across the tested contact and delivery assumptions.

A useful change can fail the third condition precisely because it might also help in ordinary situations. A failed screen is not proof that a swing is harmful. The project keeps a [separate comparison of the two objectives](../results/strategy-v7/objective_comparison.csv).

### Why a matchup gets twelve checks

We do not know what kind of contact the hitter will make, how often he can carry out the change, or which forecast best describes the rest of the game. We try every combination below at the **same size of change**.

| Question | Alternatives |
| --- | --- |
| What replaces the lost strikeouts and home runs? | The usual mix of non-home-run contact, or ground balls. |
| How do we estimate who wins from the resulting position? | A model trained on game results, or a calculation that plays out innings using historical scoring patterns. |
| How often does the change work? | Every time, 75% with the rest unchanged, or 75% with 15% unchanged and 10% losing power without avoiding strikeouts. |

Two contact choices × two forecasts × three ways of carrying out the change give **12 checks per matchup**. We use the least favorable result. These are deliberately chosen possibilities. We do not know their real-world frequencies.

The **12 game situations** in the next table are a different dozen. They describe *when* a hitter bats. The checks above describe *how we evaluate* each situation.

## Where to test the idea

We put all 27 hitters into the same 12 situations against both left- and right-handed pitchers. That gives **648 standardized matchups**, or 54 per situation and 24 per hitter. Giving everyone the same opportunities lets us compare players even if one never faced a particular situation in 2025. It also means that 15 out of 648 is **not** an estimate of how often to change a swing during a season.

With any positive win gain allowed, 321 matchups meet the strict conditions at each size. Requiring a gain above 0.30 points leaves **8** for the smaller change and **144** for the larger one. Doubling a proportional change can preserve its sign while moving it past a fixed cutoff. The larger change may also be harder to achieve.

For example, in Butler’s June 30 matchup discussed below, the starting strikeout and home-run estimates were 25.38% and 4.41%. The larger target would take them to 21.38% and 3.41%. That is about 16% fewer strikeouts and 23% fewer home runs relative to his starting rates.

### How to read the tables

- **Small** and **Large** count matchups that pass the respective practical screens across all 12 checks. Read them separately. Never add the two columns.
- **Tested** counts large-change passes for the six hitters who repeatedly showed a shorter, flatter swing in two parts of 2024. We ran a further combined stress test on those 31 matchups.
- **Passed** counts the tested matchups that still qualified under all the extra assumptions together. A zero means we tested some and none passed. A dash means there was no qualifying matchup to test.

<!-- states -->

| Situation | Outs | Runners | Small | Large | Tested | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bottom 9, tied | 1 | 1st and 3rd | 4 | 48 | 12 | 11 |
| Bottom 9, tied | 1 | 2nd and 3rd | 4 | 35 | 7 | 2 |
| Bottom 9, tied | 1 | 3rd | 0 | 22 | 4 | 1 |
| Top 9, tied | 1 | 3rd | 0 | 21 | 4 | 0 |
| Bottom 9, down one | 1 | 1st and 3rd | 0 | 18 | 4 | 1 |
| Bottom 9, down one | 1 | 3rd | 0 | 0 | 0 | — |
| Bottom 9, down two | 1 | 3rd | 0 | 0 | 0 | — |
| Bottom 9, tied | 1 | 2nd | 0 | 0 | 0 | — |
| Bottom 9, tied | 1 | Empty | 0 | 0 | 0 | — |
| Bottom 9, tied | 2 | 3rd | 0 | 0 | 0 | — |
| Top 10, tied | 1 | 3rd | 0 | 0 | 0 | — |
| Top 3, tied | 1 | 3rd | 0 | 0 | 0 | — |

<!-- /states -->

**Why first and third deserves a closer look.** With one out, a deep fly can score the runner on third. With a runner on first, a ground ball can instead let the defense turn a double play and erase the opportunity. In the tied bottom of the ninth, 48 of 54 matchups clear the larger screen with first and third occupied. With third alone, 22 do. Those counts measure the full three-part screen. They do not establish that adding a runner on first makes contact safer.

**The exception.** Fourteen of the 15 final passes are tied in the bottom of the ninth. The other is Oneil Cruz against a left-hander, down one with first and third and one out. Its least favorable gain is just **0.302 points**. A small change in the cutoff would remove it.

### Which 15 matchups passed?

All 15 have **one out in the bottom of the ninth**. The letters give the pitcher's throwing hand. **L** means left, **R** means right. “None” means we tested at least one hand in that situation and neither hand qualified. A dash means neither hand reached the combined test. McMahon's swing evidence is provisional.

<!-- shortlist -->

| Hitter | Tied, 1st and 3rd | Tied, 2nd and 3rd | Tied, 3rd alone | Down one, 1st and 3rd |
| --- | ---: | ---: | ---: | ---: |
| Adolis Garcia | L and R | None | — | — |
| Lawrence Butler | L and R | L | None | None |
| Matt Olson | L | None | None | — |
| Oneil Cruz | L and R | None | None | L |
| Ryan McMahon | L and R | L | L | None |
| Teoscar Hernandez | L and R | — | — | — |

<!-- /shortlist -->

For Butler, the list includes either pitcher hand with first and third, and only a left-hander with second and third. The runner-on-third-alone example at the start is absent because it failed the earlier sacrifice screen.

### Which hitters showed a repeatable swing change?

We used bat tracking to compare swings with two strikes to swings with zero or one. A third strike usually ends the turn, so two strikes provide a natural setting to look for changes in swing length and angle. Players also face different pitches and make different decisions about when to swing. We compare similar pitches to reduce those differences.

“Confirmed” means the 2025 data also supported a shorter, flatter swing after accounting for uncertainty. We required sufficiently comparable pitches and upper limits of the 90% intervals below −0.05 feet for the swing-length change and below zero degrees for the angle change. Ryan McMahon's evidence weakened, so we label him provisional. A dash in the swing column means the hitter did not meet the repeated 2024 criterion. It says nothing definitive about his ability to learn.

<!-- players -->

| Hitter | Swing pattern | Small | Large | Tested | Passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adolis Garcia | Confirmed | 1 | 4 | 4 | 2 |
| Brent Rooker | — | 0 | 3 | 0 | — |
| Christian Walker | — | 1 | 6 | 0 | — |
| Elly De La Cruz | — | 0 | 3 | 0 | — |
| Eugenio Suarez | — | 2 | 4 | 0 | — |
| Ian Happ | — | 0 | 5 | 0 | — |
| James Wood | — | 1 | 7 | 0 | — |
| Jazz Chisholm Jr. | — | 1 | 7 | 0 | — |
| Jo Adell | — | 0 | 3 | 0 | — |
| Kyle Schwarber | — | 0 | 8 | 0 | — |
| Lawrence Butler | Confirmed | 0 | 6 | 6 | 3 |
| Marcell Ozuna | — | 0 | 2 | 0 | — |
| Matt Olson | Confirmed | 0 | 6 | 6 | 1 |
| Michael Busch | — | 0 | 6 | 0 | — |
| Oneil Cruz | Confirmed | 1 | 7 | 7 | 3 |
| Pete Alonso | — | 0 | 7 | 0 | — |
| Pete Crow-Armstrong | — | 0 | 9 | 0 | — |
| Rafael Devers | — | 0 | 6 | 0 | — |
| Randy Arozarena | — | 0 | 4 | 0 | — |
| Riley Greene | — | 1 | 6 | 0 | — |
| Ryan McMahon | Provisional | 0 | 6 | 6 | 4 |
| Shea Langeliers | — | 0 | 7 | 0 | — |
| Spencer Torkelson | — | 0 | 7 | 0 | — |
| Taylor Ward | — | 0 | 3 | 0 | — |
| Teoscar Hernandez | Confirmed | 0 | 2 | 2 | 2 |
| Willy Adames | — | 0 | 7 | 0 | — |
| Zach Neto | — | 0 | 3 | 0 | — |

<!-- /players -->

For example, Pete Crow-Armstrong clears nine of 24 large-change matchups, more than any other hitter. He lacks the repeated 2024 swing evidence required for the shortlist. Teoscar Hernandez clears only two, but both meet that evidence requirement and pass the combined stress test. **The rankings depend on which question you ask.**

[Player summaries](../results/strategy-v7/player_decision_summary.csv) give the underlying measurements. The [full matchup table](../results/strategy-v7/case_decision_matrix.csv) gives the pitcher hand and situation behind every count.

## What happened in 2025

The 27 hitters started **17,204 batting turns** in 2025. A turn starts when a hitter comes up, even if a runner is caught stealing to end the inning before the hitter finishes. We keep such opportunities because a decision would have to be made at the start.

- **586** starts had one out and a runner on third, counting other occupied bases too.
- **15** of those were tied in the bottom of the ninth or later. Six ended with an intentional walk without a pitch. A defense can choose to send a batter straight to first, leaving no swing to change.
- Separately, **67** starts fit the broader [comparison rules](../src/sabr_strategy/policy/case_matrix.py) for the 12 situations. For example, the early-game comparison includes either half of innings one through four, and the final home-half comparisons include extra innings. Some situations have nobody on third.

Of the 15 tied starts, five had third alone, five had first and third, three had second and third, and two had the bases loaded. The 12 templates omit the bases-loaded case. That is why their corresponding tied, one-out rows account for 13 of these starts.

When we applied the **smaller** change with ordinary contact to the whole season's mix of situations, the average modeled win change was negative for every hitter, from −0.014 to −0.032 points per turn. These are local comparisons with the rest of the game modeled from each starting position. Adding them up would not produce an estimate of extra season wins. Earlier changes can alter which later opportunities occur.

### One real turn, one hypothetical comparison

On June 30, Lawrence Butler came up against a right-hander in the top of the ninth with the score tied, one out and runners on first and third. **He tripled.** The replay asks what the team could reasonably have expected *before* the pitch. The triple is not an input to that decision.

Of all 17,204 starts, four met the larger-change screen with repeated swing evidence across all 12 checks. Butler had three, Adolis Garcia one. Butler's June 30 turn was the only one still above the threshold under all the extra assumptions together. Its worst modeled gain fell from **+0.394 to +0.348 points**. We do not know what instruction he received or what he would have done with a different one.

Why does this top-of-the-ninth result coexist with zero final passes for the standardized top of the ninth? The standardized top-ninth situation has **third alone**. Butler had **first and third**, against an actual pitcher. The historical replay covers situations beyond the 12 templates.

### What if several things go wrong?

We retested the same 31 standardized matchups and four actual starts at the larger change. **Each row starts again with those same groups.** These are alternative scenarios. For example, the 25 that clear the walk-and-cost test need not be among the 24 that clear the weak-contact test.

<!-- stress -->

| Assumptions | Standardized (31) | Historical (4) |
| --- | ---: | ---: |
| Baseline | 31 | 4 |
| Weaker contact | 24 | 3 |
| Fewer walks and an attempt cost | 25 | 3 |
| Both preceding changes | 22 | 3 |
| Recalibration and intentional walks | 27 | 3 |
| All changes together | 15 | 1 |

<!-- /stress -->

- **Weaker contact** gives 25% of the avoided strikeouts a weak-contact outcome mix. It does not make a quarter of all swings weak.
- **Fewer walks and an attempt cost** gives up 0.5 walks per 100 turns when the change works and deducts 0.05 win-probability points once for trying. That cost is an assumed penalty.
- **Recalibration and intentional walks** adjusts the baseline forecast using earlier data on intentional walks, sacrifice flies and ground-ball double plays. It scales the proposed change by the chance the batter avoids an intentional walk. A 20% intentional-walk chance would leave 80% of the proposed effect before the fixed cost.

These choices explore how the result might break. They do not measure how often all these setbacks occur together. We did not rerun this combined test on the other 617 standardized matchups.

The [detailed stress table](../results/strategy-v7/case_candidate_joint_stress.csv) uses `TBA202506300:068` for the June 30 turn. A missing estimate can mean the change is impossible under that forecast. For example, a hitter with a predicted 0.8% chance of a home run cannot give up a full percentage point. Missing is different from an estimated gain of zero.

## How much to trust the numbers

**The largest uncertainty is whether a player can deliver the trade.** We can observe that a player shortens his swing with two strikes. The pitcher also changes how he pitches, and the hitter changes which pitches he swings at. A correlation between those swings and contact cannot isolate what a coach's instruction would do.

There are also limits to what the forecasts can tell us.

**The most important situation is rare.** Across the league in 2025, the replay forecast a 66.3% chance of scoring at least once in 165 turns that began with a tie, one out and third occupied in the bottom of the ninth or later. Teams actually scored 57.6% of the time. For exactly one run the comparison was 62.2% predicted versus 52.7% observed. Those are league-wide checks, distinct from the 15 starts for our hitters. The gap warns against treating a few tenths of a point as precise. It does not directly measure the error in the *difference* between two approaches.

**The reference mix matters.** Each of the 144 large-change passes costs runs under both of our main reference calculations. Only 52 also qualify if all 24 base and out combinations get equal weight, including rare positions. The 52 are a separate sensitivity check on the 144. The combined-stress count of 15 starts from the 31 with repeated swing evidence.

**The models disagree in some situations.** The table compares predictions with actual 2025 game winners. The score is *log loss*. Smaller is better, and a confident wrong forecast costs more than a cautious wrong one. These scores are not percentages.

<!-- loss -->

| 2025 sample | Turns | Learned win model | Historical inning model |
| --- | ---: | ---: | ---: |
| All turns | 183,385 | 0.46388 | 0.46480 |
| Late and close | 24,636 | 0.39207 | 0.39008 |
| Extra innings | 2,366 | 0.52344 | 0.52076 |

<!-- /loss -->

The learned model does slightly better overall. The historical inning model does slightly better in the two narrower groups. That is why we require agreement. Both use historical baseball data, so they can share blind spots.

**The uncertainty calculations have a limited scope.** We resampled whole games within seasons and refit models 200 times, comparing the usual and changed approach on the same draws. Those paired comparisons cover the original 378 standardized matchups at the fixed smaller change with ordinary contact and specified no-change mixtures. They do not give confidence intervals for the 270 additional matchups, the larger change, the 15 combined passes or the June 30 result. No resampling of observational records can tell us the causal effect of an unrecorded instruction.

[Forecast checks](../results/strategy-v7/decision_slice_validation.csv) · [Local scoring comparison](../results/case/transport_validation.csv) · [Scope of the uncertainty estimates](../results/strategy-v7/fixed_response_intervals.csv)

## A practice test

**Start with a question a coach can answer.** Can a shorter, flatter swing reduce strikeouts enough to justify the home runs and walks a hitter gives up? Two players with repeated swing evidence cleared the smaller-change screen. Both face right-handers with one out in a tied bottom of the ninth.

<!-- practice -->

| Player | Runners | Small change, worst gain | After recalibration and intentional-walk adjustment |
| --- | ---: | ---: | ---: |
| Oneil Cruz | First and third | +0.303 pp | +0.234 pp |
| Adolis Garcia | Second and third | +0.316 pp | +0.159 pp |

<!-- /practice -->

Both estimates stay positive but fall below 0.30 points after that adjustment. This is a reason to measure the effect before using it. A team could run the following experiment.

1. Within each player's practice sessions, group comparable pitching plans and starting counts. Randomly assign **complete trips to the plate** to either the usual approach or a specific shorter, flatter swing cue.
2. Record every assigned trip, even if the player takes a pitch, misses, ignores the cue or has missing tracking data. Keep the original assignment for analysis. Report missing outcomes explicitly.
3. Measure strikeouts, home runs, walks and the type and quality of contact together. A higher rate of balls put in play could still lead to more double plays. Check whether the intended swing change happened too.
4. Reprice the measured joint changes in the target situations. Compare the range of plausible gains with the decision threshold and look for costs elsewhere. Retain the usual approach if the evidence remains inconclusive.

The existing [practice simulation](../results/strategy-v7/practice_power.csv) works at the **pitch** level. In one simulated design, six players each faced 40 pitches in 32 sessions, or 7,680 pitches. With a four-point fair-contact effect when delivered and 75% adherence, the test detected the effect in 80.5% of 200 simulations. For a two-point effect it detected 27.5%. Those numbers describe a proposed experiment. A study of strikeouts, walks and home runs per completed trip needs its own sample-size calculation.

## Inside the calculation

The rest of the guide is optional. It follows one prediction from raw records to a decision. The [methods](methods.md) give the full equations, model settings and support rules.

### 1. Build an honest starting position

[Retrosheet](https://www.retrosheet.org/) supplies the play histories. Of 25,191 regular-season games from 2015 through 2025, we accepted 25,188 with 1,909,015 batting turns. The [game audit](../data/processed/game_audit.csv) identifies the three exclusions. Pittsburgh's September 29, 2016 game ended tied, Boston's May 2, 2017 data disagreed on the out count, and the Angels' April 4, 2019 data had a duplicate play key.

A starting position records the inning, which side bats, the score, outs, runners, scheduled game length and extra-inning rules. Three bases can each be occupied or empty, producing eight patterns. With zero, one or two outs, that makes **24 base and out combinations**. The files encode first as 1, second as 2 and third as 4. Add them for occupied bases. For example, 5 means first and third.

We use earlier dates for pitcher history and keep a suspended game's result with its completion date. We first trained through 2023 and used 2024 for model selection. We then refit through 2024, using 2022–2024 for the hitter model, and evaluated predictions on 2025. Researchers saw 2025 results during later revisions, so this is a retrospective evaluation. A future season would provide a cleaner independent test.

The [data dictionary](data_dictionary.md) gives source and eligibility details. The [audit](../data/processed/data_validation.json) includes file fingerprints for supplied event archives even where their original download URLs and dates are unknown. Fingerprints can verify a copy of a file. They cannot recover its missing download history.

### 2. Predict what happens to the hitter

A hitter might have only a few turns against a particular kind of pitcher with a particular set of runners. Treating two strikeouts in three such turns as a precise 67% rate would give three observations too much influence.

We combine the hitter's record, league results in similar positions and the hitter's own experience in that position. This is *partial pooling*. The [hitter model](../src/sabr_strategy/models/outcomes.py) uses a Dirichlet–multinomial model to learn how much players typically vary across outcome categories. Its final contextual update has a simple form.

$$
\widehat p_k=\frac{n_k+\lambda t_k}{N+\lambda}
$$

Here $n_k$ is the number of times outcome $k$ occurred in $N$ comparable turns. The estimate starts near a reference probability $t_k$ based on the player and the league. The weight $\lambda$ sets how much data it takes for the player's own results in that specific context to dominate. For illustration, two strikeouts in three turns combined with a 25% reference carrying the weight of 100 turns gives $(2+100\times0.25)/(3+100)=26.2\%$. The implementation removes impossible outcomes and rescales the remaining probabilities.

The model uses batter and pitcher hands, a pitcher-quality group based on earlier strikeouts, walks and home runs, outs and occupied bases. We compared its predictions for the 27 hitters with a simpler count model. Log loss fell from 2.35182 to 2.31078 on 17,203 attributable turns in 2025. The opportunity count is 17,204 because an initial hitter can be replaced before the turn ends.

### 3. Follow runners and finish the game

A single can leave the runner on third or bring him home. We estimate the runs, outs and new runner positions **together** from historical plays. For a rare contact type we borrow information from the same broader outcome in the same base and out position. The [game engine](../src/sabr_strategy/engine.py) applies scoring and inning rules. A third out on a force play, for example, prevents a run on that play from counting even if the runner reached home first.

Let $F_s(r)$ be the chance of scoring exactly $r$ more runs this half from position $s$. Each possible play scores $j$ and leaves a new position $s'$. We weight the chance of scoring the remaining $r-j$ by the probability of that play.

$$
F_s(r)=\sum_{j,s'}P(j,s'\mid s)\,F_{s'}(r-j)
$$

At the end of the half there are zero future runs with certainty. Negative run totals have probability zero. A walk-off calculation also tracks the runs needed to win. Because some plays score nothing and keep the inning alive, the code solves the linked equations together. This is an *absorbing Markov chain*. It represents later play with historical averages. It cannot anticipate every substitution or tactical decision.

A separate count model uses the same idea for four possible ball counts and three strike counts. An ordinary uncaught foul with two strikes can leave the count unchanged. Solving the loop avoids arbitrarily ending the turn after a fixed number of pitches. The [count model](../src/sabr_strategy/policy/counts.py) is a simplified check of how pitch events can produce turn outcomes.

For eventual victory, the learned forecast combines many small decision trees. Each new tree corrects errors in earlier predictions. The model constrains the effect of score so an extra run for the home team cannot reduce its predicted win chance with other inputs fixed. The second forecast instead combines historical half-inning scoring distributions and allows tied games to continue into extras. Neither forecast observes a future swing instruction.

### 4. Calculate the price of giving up a home run

Return to Butler's tied example. The model values a strikeout at a 61.22% eventual win chance, ordinary non-home-run contact at 85.38% and a home run at 100%. The contact number averages good and bad outcomes, including outs.

Let $V_K$, $V_C$ and $V_H$ be those three chances as decimals. Moving four turns per 100 from strikeouts to ordinary contact earns the first term. Moving one from a home run to ordinary contact costs the second.

$$
\begin{aligned}
\Delta W
&=0.04(V_C-V_K)-0.01(V_H-V_C)\\
&\approx 0.04(0.853792-0.612237)-0.01(1-0.853792)\\
&\approx 0.00820=0.820\text{ percentage points}.
\end{aligned}
$$

When contact is worth more than a strikeout, dividing the cost of one lost home run by the benefit of one avoided strikeout gives the *break-even ratio*.

$$
r^*=\frac{V_H-V_C}{V_C-V_K}
$$

For this example it is about 0.61 strikeouts per home run. Our assumed ratio of four clears that bar. This is one player's forecast under one contact assumption. The [historical comparison](findings.md) averages different observations and gives 0.51 in a tied bottom ninth with third alone and one out, versus 6.68 down two. Those historical prices are useful context for why the same four-for-one trade can change sign.

### 5. Check which assumptions drive the answer

The [action list](../configs/actions.json) also examines different strikeout and home-run changes, including proportional changes and contact in the air. A drop from 25% to 21% is four percentage points, or 16% of the starting strikeout rate. Mixing those units gives the wrong answer.

The [continuous calculation](../src/sabr_strategy/policy/continuous.py) uses linear programming to explore changes between the preset choices. For a fixed contact mix, each amount of probability moved has a fixed modeled value. The solver can search for the best worst-case gain subject to the selected limits. It cannot establish whether a hitter can physically produce the chosen change.

The [combined stress calculation](../src/sabr_strategy/policy/stress.py) also accounts for walks, weaker contact and unsuccessful attempts. In the 75% success, 10% adverse scenario, the strikeout benefit applies 75% of the time, the power loss applies 85% of the time and the remaining 15% is unchanged. The assumed walk loss applies on successful attempts. The code subtracts the cost of trying once. The combined stress uses the event-based neutral measure after the baseline screen has checked both main references.

### 6. Check observed swing changes separately

MLB Baseball Savant's Statcast data supply 1,424,426 regular-season pitch records in 2024–2025. The mechanics analysis uses 679,286 swings across 786 players. A pitch taken without a swing has no swing length. Recording it as a zero-length swing would bias the comparison.

We compare similar pitches by grouping them on pitch type, count context, location and handedness, with finer comparisons also using speed and movement. An additional model estimates how likely a similar pitch is to occur with two strikes. Giving more weight to pitches that could plausibly occur in either group makes the comparison less dependent on unusual pitches.

We also partially pool noisy player estimates toward a league estimate. Compared with using one league average for all 27 hitters, that cut 2025 mean squared prediction error by about 60% for bat speed, 52% for swing length and 26% for attack angle. Those are reductions in **forecast error**, not changes in speed, length or angle. The players' measured fair-contact changes carried over weakly from one year to the next. [Swing results and coverage](findings.md#4-hitter-adjustability-in-statcast-bat-tracking) explain why we treat mechanics as a clue for practice.

## Checking the results

**Without code**, open the [matchup CSV](../results/strategy-v7/case_decision_matrix.csv). Filter `case_decision` to `consider_wca_conditional` for 31 rows. Within those, filter `combined_stress_4pp_strict_pass` to true for 15. Eleven have `state_family` equal to `tied_last_double_play_risk`. Read `throws` as the pitcher's hand. Check `combined_stress_scope` before interpreting a false flag outside the tested group.

**With Python 3.14**, run these commands from the repository root in a clean environment. After setup, the first check compares this guide with saved data. The remaining commands exercise the implementation and verify the saved release.

```sh
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
python scripts/check_explainer.py
make reproduce-small
make test
make check
```

To view the local report, run `make report` and open `work/reports/strategy-v7/index.html`. To create a separate analysis run, choose an unused identifier such as `make results RUN_ID=local-01` and use `make report RUN_ID=local-01` afterward. Existing runs are protected. Checking the saved release does not require rebuilding it or downloading raw archives.

**Which file answers which question?**

| Question | Where to look |
| --- | --- |
| What exactly did the assignment ask? | [Original case, pages 2–5](project_prompt.pdf) |
| How were games and turns counted? | [Data sources and exclusions](data_dictionary.md) |
| Why did a matchup qualify or fail? | [Decision table](../results/strategy-v7/case_decision_matrix.csv) and [classification code](../src/sabr_strategy/policy/case_matrix.py) |
| Where are the detailed tests of assumptions? | [Findings](findings.md) and [stress results](../results/strategy-v7/case_candidate_joint_stress_summary.csv) |
| How are the models specified? | [Methods](methods.md) and [analysis settings](../configs/analysis.json) |
| Which files belong to this saved run? | [Run inventory](../results/strategy-v7/manifest.json) |

The case was written by Vince Gennaro. Retrosheet provides copyrighted play-by-play data free of charge. MLB Baseball Savant supplies tracking data, and the Chadwick Bureau Register links player identifiers. See the [source inventory](data_dictionary.md) for attribution and coverage.
