# The Complete Ground-Up Guide to SABR Hitter Strategy

**An exhaustive, zero-prerequisites guide to every rule of baseball, every piece of data, every mathematical formula and step-by-step derivation, every machine-learning and optimization algorithm, every line of architecture and coding engineering, every empirical finding, and every scientific limit in this repository.**

> **Who this guide is written for:** Imagine a curious high school student who has **never watched a full baseball game**, has **never taken AP Statistics, calculus, or linear algebra**, and is **just learning how real-world Python data-science projects are built**. Rather than hiding difficult math or software concepts behind vague summaries, this document builds every single idea from first principles—starting with simple coin flips, dice, and high-school algebra—and walks all the way to the exact equations and Python modules powering `results/strategy-v7/`.

---

## Table of Contents

- [Chapter 0 — Math, Probability & Coding Warm-Up (From Absolute Scratch)](#chapter-0--math-probability--coding-warm-up-from-absolute-scratch)
- [Chapter 1 — Baseball From Zero & The Strategic Puzzle (HOA vs. WCA)](#chapter-1--baseball-from-zero--the-strategic-puzzle-hoa-vs-wca)
- [Chapter 2 — The Big Picture & Chronological Architecture](#chapter-2--the-big-picture--chronological-architecture)
- [Chapter 3 — Data Engineering, Cleaning & Reconciliation (1.91M Turns & 1.42M Pitches)](#chapter-3--data-engineering-cleaning--reconciliation-191m-turns--142m-pitches)
- [Chapter 4 — Encoding Exact Baseball Physics in Code (`engine.py`)](#chapter-4--encoding-exact-baseball-physics-in-code-enginepy)
- [Chapter 5 — Stage 1: Natural Hitter Outcomes (Dirichlet–Multinomial Hierarchical Model)](#chapter-5--stage-1-natural-hitter-outcomes-dirichletmultinomial-hierarchical-model)
- [Chapter 6 — Stage 2: Joint Play Destinations (`JointTransitionModel`)](#chapter-6--stage-2-joint-play-destinations-jointtransitionmodel)
- [Chapter 7 — Stage 3: Score-Monotone Win Probability (`MonotoneWinModel`)](#chapter-7--stage-3-score-monotone-win-probability-monotonewinmodel)
- [Chapter 8 — Stage 4: Absorbing Markov Chains (Half-Innings, Extra Innings & Foul Loops)](#chapter-8--stage-4-absorbing-markov-chains-half-innings-extra-innings--foul-loops)
- [Chapter 9 — Stage 5: Exact Contact–Power Pricing, Strict Sacrifice & Neutral Schedules](#chapter-9--stage-5-exact-contactpower-pricing-strict-sacrifice--neutral-schedules)
- [Chapter 10 — Stage 6: Delivery Uncertainty, Continuous HiGHS LP & Same-Dose Combined Stress](#chapter-10--stage-6-delivery-uncertainty-continuous-highs-lp--same-dose-combined-stress)
- [Chapter 11 — Stage 7: Measuring Swing Adjustability in Statcast (B-Splines, Overlap Weighting & Empirical Bayes)](#chapter-11--stage-7-measuring-swing-adjustability-in-statcast-b-splines-overlap-weighting--empirical-bayes)
- [Chapter 12 — Stage 8: Paired Game-Block Bootstrap & Randomized Practice Trials](#chapter-12--stage-8-paired-game-block-bootstrap--randomized-practice-trials)
- [Chapter 13 — Complete Walkthrough of All Empirical Findings (`strategy-v7`)](#chapter-13--complete-walkthrough-of-all-empirical-findings-strategy-v7)
- [Chapter 14 — How Everything Was Built (Complete Coding & Engineering Walkthrough)](#chapter-14--how-everything-was-built-complete-coding--engineering-walkthrough)
- [Chapter 15 — Scientific Limits, Honest Boundaries & Tough-Question Q&A Playbook](#chapter-15--scientific-limits-honest-boundaries--tough-question-qa-playbook)
- [Chapter 16 — Plain-English Glossary of Every Term](#chapter-16--plain-english-glossary-of-every-term)

---

## Chapter 0 — Math, Probability & Coding Warm-Up (From Absolute Scratch)

Every advanced concept in this project is really just a clever combination of six basic ideas. If you understand this warm-up chapter, you will be able to follow **100% of the equations in the rest of the guide**.

### 0.1 Probabilities, Distributions, Simplices, and Expected Value
- **Probability:** A number between `0` (impossible) and `1` (guaranteed). People often write probabilities as percentages (`0.25 = 25%`) and differences between percentages as **percentage points (`pp`)**.
  - *Crucial distinction:* Going from `80.0%` to `80.5%` is an increase of **`+0.5 percentage points` (`+0.5 pp`)**, or `+0.005` on the `0–1` probability scale. Internally, our Python code stores probabilities on the `0–1` scale (so `+0.30 pp` is written `0.003`), and only multiplies by `100` when printing display columns ending in `_pp`.
- **Probability Distribution & Simplex:** Suppose a random event has $K$ mutually exclusive outcomes (exactly one must happen—like rolling a 6-sided die, or a baseball turn ending in a strikeout, walk, single, home run, etc.). Listing a probability $p_k \ge 0$ for each outcome such that $p_1 + p_2 + \dots + p_K = 1$ gives a **probability distribution**. Mathematicians call the set of all valid lists of nonnegative numbers that add up to `1` the **probability simplex**.
- **Conditional Probability $P(A \mid B)$:** Read the vertical bar `|` as **"given that"**. For example, $P(\text{runner scores} \mid \text{batter hits a fly ball})$ means: *out of only the plays where the batter hits a fly ball, what fraction result in the runner scoring?*
- **Expected Value $\mathbb{E}[X]$ (Weighted Average):** Imagine a game where you roll a fair 6-sided die:
  - Roll 1–4 (prob $4/6$): win `0` points.
  - Roll 5 (prob $1/6$): win `1` point.
  - Roll 6 (prob $1/6$): win `4` points.
  Your **expected value** is the probability-weighted average of every outcome:
  $$\mathbb{E}[\text{points}] = \frac{4}{6}(0) + \frac{1}{6}(1) + \frac{1}{6}(4) = \frac{5}{6} \approx 0.833\text{ points}$$
  Notice you can *never* literally score `0.833` points on one roll—it is the long-run average if you repeated the exact same roll thousands of times.
- **Linearity of Expectation (The Superpower Behind Chapter 9):** If you shift probability mass `0.04` away from an outcome worth `0.69` and onto an outcome worth `0.88`, your expected value changes by **exactly** $0.04 \times (0.88 - 0.69) = +0.0076$, *regardless of what every other outcome in the list is doing!*

### 0.2 Variance, Standard Deviation, Standard Error, MSE, and Confidence Intervals
- **Variance & Standard Deviation (Spread):** Suppose two archers both average hitting the bullseye (`0` inches off). Archer A lands every arrow within `1` inch; Archer B misses `10` inches left half the time and `10` inches right half the time. Their average is identical, so we measure **spread** by averaging the *squared* distance from the mean $\mu$:
  $$\text{Var}(X) = \mathbb{E}\big[(X - \mu)^2\big], \qquad \text{SD}(X) = \sqrt{\text{Var}(X)}$$
  Squaring prevents negative misses from canceling positive misses; taking the square root brings the units back from "inches²" to "inches".
- **Mean Squared Error (MSE) & Mean Absolute Error (MAE):** When grading predictions $\hat{y}_1, \dots, \hat{y}_n$ against actual future values $y_1, \dots, y_n$:
  $$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2, \qquad \text{MAE} = \frac{1}{n}\sum_{i=1}^{n} \lvert \hat{y}_i - y_i \rvert$$
  Lower is better! MSE penalizes huge misses much harder than MAE because errors are squared.
- **Standard Error (SE) & Confidence Interval (CI):** Suppose you flip a mystery coin 100 times and get 60 heads ($\hat{p} = 0.60$). How sure are you that the true heads rate isn't `0.55` or `0.65`? The **standard error (`SE`)** measures the typical wiggle of your *estimate* due to finite sample size. For an approximately bell-shaped (Normal) estimate:
  - A **90% confidence interval** is $\hat{\theta} \pm 1.645 \times \text{SE}$ (where $1.645 = z_{0.95}$).
  - A **95% confidence interval** is $\hat{\theta} \pm 1.960 \times \text{SE}$ (or using the slightly wider Student-$t$ critical value when the number of independent groups/sessions is small).
  If a hitter's 90% confidence interval for two-strike swing length change is `[-0.62 ft, -0.36 ft]`, the *entire* interval sits below zero, meaning random noise is very unlikely to explain the shorter swing.

### 0.3 Logarithms ($\log$), Exponentials ($e^x$), and the Sigmoid Function ($\sigma$)
Three functions appear constantly in probability models:
1. **Exponential ($e^x$):** Here $e \approx 2.71828$. For *any* real number $x$ (even $x = -1000$!), $e^x$ is always strictly positive ($e^x > 0$). That is why we optimize $\theta = \log \alpha$ instead of $\alpha$ directly—setting $\alpha = e^\theta$ guarantees $\alpha > 0$ automatically!
2. **Natural Logarithm ($\log x$, written $\ln x$ in high school):** The exact undo button for $e^x$: $\log(e^x) = x$. Why do statisticians love taking logs of probabilities?
   - **Rule:** $\log(a \times b) = \log(a) + \log(b)$.
   - Multiplying 500,000 probabilities together like $0.2 \times 0.3 \times \dots$ produces $10^{-300000}$, which instantly rounds to `0.0` in computer memory (**floating-point underflow**)! Taking logs turns that gigantic product into a clean, well-behaved sum of negative numbers!
3. **The Sigmoid / Logistic Function ($\sigma(z)$):** Suppose a linear score $z = \beta_0 + \beta_1 x_1 + \beta_2 x_2$ can be any real number from $-\infty$ to $+\infty$ (like `z = +3.5` when the Home team leads by 4 runs in the 9th, or `z = -2.0` when trailing). How do you turn $z$ smoothly into a valid probability between `0` and `1`? Plug it into the **sigmoid** (`scipy.special.expit(z)`):
   $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
   Check three numbers to see how it works:
   - $z = 0 \implies \sigma(0) = \frac{1}{1 + 1} = 0.50$ (exact 50/50 toss-up!)
   - $z = +3 \implies \sigma(3) = \frac{1}{1 + e^{-3}} \approx \frac{1}{1.0498} \approx 0.953$ (95.3% win probability!)
   - $z = -3 \implies \sigma(-3) = \frac{1}{1 + e^{3}} \approx \frac{1}{21.086} \approx 0.047$ (4.7% win probability!)
   The inverse of $\sigma(z)$ is the **log-odds (logit)**: $z = \log\!\left(\frac{p}{1 - p}\right)$.

### 0.4 Derivatives, Gradients, and Optimization (`L-BFGS-B`)
Suppose you are standing blindfolded on a foggy mountain valley and want to walk to the lowest point (minimizing a "loss" function $L(\theta)$):
- **Derivative ($\frac{dL}{d\theta}$):** In 1 dimension, the derivative is simply the **slope** of the ground under your feet. If the slope is positive (ground rises to the right), step left! At the exact bottom of the bowl, the ground is completely flat: slope $= 0$.
- **Gradient ($\nabla L(\theta)$):** When you have $K$ parameters $(\theta_1, \dots, \theta_K)$—say $K = 58$ outcome classes—the **gradient** is simply the list of all 58 slopes (partial derivatives): $\left(\frac{\partial L}{\partial \theta_1}, \dots, \frac{\partial L}{\partial \theta_{58}}\right)$. It forms an arrow pointing straight **uphill**, so stepping in the negative gradient direction moves downhill.
- **Chain Rule:** If $L$ depends on $\alpha$, and $\alpha = e^\theta$, how fast does $L$ change when you wiggle $\theta$? Multiply the two slopes: $\frac{\partial L}{\partial \theta} = \frac{\partial L}{\partial \alpha} \cdot \frac{d\alpha}{d\theta} = \frac{\partial L}{\partial \alpha} \cdot e^\theta = \alpha \frac{\partial L}{\partial \alpha}$.
- **Why `L-BFGS-B`?** Simple downhill stepping ("gradient descent") zigzags slowly in narrow valleys. **L-BFGS-B** (Limited-memory Broyden–Fletcher–Goldfarb–Shanno with Box bounds) remembers the last few slopes to sketch the *bowl shape (curvature)* of the valley, leaps straight toward the bottom, and respects hard min/max box boundaries like $\alpha_k \in [10^{-6}, 10^6]$ or $\beta_{\text{score}} \ge 0$.

### 0.5 Vectors, Matrices, Linear Systems $(I - Q)x = b$, and LU Factorization
In Chapter 8, we solve baseball innings using matrices. Here is a 60-second worked $2\times 2$ example so nothing feels mysterious:
- A **vector** is just a column of numbers, like $m = \begin{bmatrix} m_1 \\ m_2 \end{bmatrix}$.
- A **matrix** is a rectangular grid of numbers, like $Q = \begin{bmatrix} 0.2 & 0.5 \\ 0.0 & 0.3 \end{bmatrix}$.
- **Matrix-vector multiplication $Q m$** takes the weighted sum of each row of $Q$ against $m$:
  $$Q m = \begin{bmatrix} 0.2\,m_1 + 0.5\,m_2 \\ 0.0\,m_1 + 0.3\,m_2 \end{bmatrix}$$
- The **Identity Matrix $I$** has `1`s down the main diagonal and `0`s elsewhere ($I = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$), acting just like the number `1` ($I m = m$).
- **Solving $(I - Q)m = g$:** Suppose $g = \begin{bmatrix} 0.4 \\ 0.7 \end{bmatrix}$. Then:
  $$I - Q = \begin{bmatrix} 1 - 0.2 & 0 - 0.5 \\ 0 - 0.0 & 1 - 0.3 \end{bmatrix} = \begin{bmatrix} 0.8 & -0.5 \\ 0.0 & 0.7 \end{bmatrix}$$
  So $(I - Q)m = g$ is literally just **two high-school algebra equations in two unknowns**:
  1. $0.7\,m_2 = 0.7 \implies m_2 = 1.0$
  2. $0.8\,m_1 - 0.5(1.0) = 0.4 \implies 0.8\,m_1 = 0.9 \implies m_1 = 1.125$!
  In Python, `np.linalg.solve(I - Q, g)` solves 24 equations in 24 unknowns (or 200 equations in 200 unknowns!) in less than a millisecond.
- **What is LU Factorization (`lu_factor` / `lu_solve`)?** Notice in step 1–2 above how easy solving was because the bottom-left entry was `0` (an **upper-triangular** matrix)! Any invertible square matrix $A$ can be factored once into $A = P L U$ (a row permutation $P$, a **Lower**-triangular matrix $L$, and an **Upper**-triangular matrix $U$). Once you pay the tiny cost to factor $A = P L U$ **one time**, solving $A f_k = b_k$ for 21 different run buckets $k = 0, 1, \dots, 20$ requires only super-fast forward/backward substitution—instead of inverting the matrix 21 separate times!

### 0.6 Coding Concepts Used Throughout This Repo
You will see these software terms throughout the guide; here is what each one means in plain English:
- **Python Package (`src/sabr_strategy/`):** Instead of one messy 10,000-line script, code is split into small focused files ("modules") organized into folders (`models/`, `valuation/`, `policy/`, `mechanics/`, `evaluation/`, `visualization/`).
- **`@dataclass(frozen=True)`:** A clean Python blueprint for an object (like a baseball `State`) whose fields **cannot be accidentally modified** after creation (`frozen=True`), preventing hidden mutation bugs.
- **`NumPy` arrays & `Pandas` DataFrames:** `NumPy` does lightning-fast C-speed math on whole columns of numbers at once ("vectorization"); `Pandas` works like programmable Excel tables (`DataFrame`) with named columns.
- **`.csv` vs. `.parquet`:** A `.csv` file stores tables as plain text separated by commas (easy for humans to read, huge on disk, loses exact data types). **Apache Parquet (`.parquet`)** stores tables column-by-column in compressed binary (`zstd`), preserving exact `int64`/`float64`/`bool` types and shrinking our 964,008-row `candidate_responses` table from ~300 MB as CSV down to **46 MB**!
- **`joblib`:** Saves a trained Python machine-learning object (like our frozen `results/model.joblib`) cleanly to disk so we can reload it later without retraining from scratch.
- **SHA-256 Hash:** A mathematical "digital fingerprint" (64 hexadecimal characters) computed from a file's exact bytes. Change even a single comma or digit in a 50 MB file and its SHA-256 fingerprint changes completely—letting our verification scripts prove 100% mathematically that no input or output file was silently altered.
- **Unit Tests (`unittest`) & CI (GitHub Actions):** Automated mini-programs that run hundreds of sanity checks on our code (`130` tests + `787` release checks). **CI (Continuous Integration)** means every time we push code to GitHub, GitHub automatically rents a clean Linux computer, installs our exact pinned library versions from `requirements.lock`, and runs every single check from scratch to prove nothing broke.

---

## Chapter 1 — Baseball From Zero & The Strategic Puzzle (HOA vs. WCA)

Now let's understand baseball itself—and why one specific rule turns standard hitting strategy upside down in the 9th inning.

### 1.1 The Complete Rules You Need to Know
Two teams—**Away** (bats first in each inning) and **Home** (bats second)—take turns on offense and defense.

1. **Innings, Halves, and Outs:**
   - A standard game has **9 innings** (`scheduled = 9`; during the 2020–2021 COVID seasons, doubleheaders used `scheduled = 7`).
   - Each inning has a **Top** half (`bottom = False`, Away bats) and a **Bottom** half (`bottom = True`, Home bats). *(In rare neutral-site games where the nominal home team batted first, `home_bats_first = True` flips who bats in the bottom half.)*
   - Each offensive half continues until the defense records **3 outs**. At out #3, the half ends immediately and any baserunners left stranded are wiped off the bases.
2. **Bases and Runs:**
   - Four bases form a diamond: **Home Plate → 1st Base → 2nd Base → 3rd Base → Home Plate**.
   - Every runner who safely touches Home Plate scores **1 run**.
   - At the start of any batting turn, there are `3` possible out counts (`0, 1, 2`) and `8` possible base patterns (empty through bases loaded), creating **$3 \times 8 = 24$ base-out states**.
3. **Winning, Walk-Offs, and Extra Innings:**
   - After 9 full innings, the team with more runs wins.
   - If the Home team is already ahead after the Top of the 9th, the Bottom of the 9th is skipped (Home wins `1.0`).
   - **The Walk-Off Rule:** If the Home team bats in the Bottom of the 9th (or any extra inning) tied or trailing, **the very instant the go-ahead run crosses Home Plate, the game ends immediately!**
     - On a non-home-run hit (say, a single with runners on 2nd and 3rd in a tied bottom 9th), MLB stops the game as soon as the runner from 3rd touches Home Plate—so only **1 run** is credited, even if the runner on 2nd would have scored easily in the 3rd inning.
     - On a **walk-off home run**, MLB rules let the batter and all runners finish circling the bases, crediting up to 4 runs—**yet** those extra 1–3 runs beyond the winning run still add **zero extra win probability** (winning by 4 gives `100%` win probability, the exact same as winning by 1!).
   - **Extra Innings & the Automatic ("Ghost") Runner:** If tied after 9 innings, play continues inning by inning (10th, 11th, …). Since 2020 (`automatic_runner = True`), every extra half-inning starts with an automatic runner placed on **2nd base** (`bases = 2`, 0 outs) so games end sooner.

### 1.2 Pitches, Counts, Outcomes, and Contact Quality
During a batting turn, the pitcher throws pitches while the umpire tracks `(balls, strikes)`:
- **Balls (`0, 1, 2, 3`):** Pitches outside the strike zone that the batter doesn't swing at. Ball #4 awards a **Walk (`BB`)**—batter takes 1st base, pushing forced runners forward. Sometimes the defense skips pitching entirely and grants a **Pitchless Intentional Walk (`IBB`)** (for example, with 1st base open and a dangerous slugger up in a tied 9th inning, to set up a force play or double play!).
- **Strikes (`0, 1, 2`):** Called strikes in the zone, swings-and-misses, or **foul balls** hit out of bounds. Strike #3 (called or swinging miss) is a **Strikeout (`K`)**—the batter is out and baserunners almost never advance.
  - **The Two-Strike Foul Loop:** Once `strikes == 2`, hitting a foul ball does *not* end the turn—the count stays at 2 strikes! A batter can theoretically foul off 5, 10, or 15 pitches in a row.
- **Hit By Pitch (`HBP`) / Catcher's Interference:** Batter takes 1st base automatically.
- **Fair Balls in Play (Contact):** When the batter hits a fair ball, *how* they hit it (**contact type**) radically changes what happens:
  - **Home Run (`HR`):** Clears the outfield fence. Batter + every runner on base score automatically (1 to 4 runs), 0 outs recorded!
  - **Single / Double / Triple:** Batter reaches 1st, 2nd, or 3rd safely; runners advance and often score.
  - **Sacrifice Fly (`SF`):** With **fewer than 2 outs** and a runner on 3rd (or occasionally 2nd), a deep fly ball is caught for an out, **but** the runner on 3rd tags the base after the catch and sprints home to score! (Impossible with 2 outs, because catching the fly ball is out #3 and ends the inning immediately!)
  - **Productive Groundout:** With `< 2` outs and a runner on 3rd (and 1st base open), even a routine groundout to the infield often scores the runner from 3rd while the defense throws the batter out at 1st.
  - **Grounded Into Double Play (`GIDP`) — The Contact Trap:** With `< 2` outs and a runner on **1st base**, a ground ball lets the defense throw to 2nd and then 1st for **two outs on one pitch**! Worse, under the **Force Third-Out Rule**, if the 2nd out of that double play is out #3 of the inning, **no run counts** even if a runner from 3rd crossed Home Plate before the throw arrived at 1st!
  - **Popups (`popup`):** High, shallow fly balls inside the infield—almost automatic outs where baserunners cannot even tag up and advance!

### 1.3 The 27 Power-Variance Hitters & The Core Strategic Tradeoff
This project answers the **2026 SABR Diamond Dollars Case Competition** ([project_prompt.pdf](project_prompt.pdf)), studying **27 MLB power-variance sluggers** defined in `config.json`:

> Adolis Garcia, Brent Rooker, Christian Walker, Elly De La Cruz, Eugenio Suarez, Ian Happ, James Wood, Jazz Chisholm Jr., Jo Adell, Kyle Schwarber, Lawrence Butler, Marcell Ozuna, Matt Olson, Michael Busch, Oneil Cruz, Pete Alonso, Pete Crow-Armstrong, Rafael Devers, Randy Arozarena, Riley Greene, Ryan McMahon, Shea Langeliers, Spencer Torkelson, Taylor Ward, Teoscar Hernandez, Willy Adames, and Zach Neto.

These hitters share a classic modern baseball profile: **huge home-run power paired with high strikeout rates** (typically 22%–33% Ks). Over a 162-game season, swinging hard for power maximizes average runs scored per plate appearance—what the prompt names the **Hitter-Optimized Approach (HOA)**.

- **Why HOA dominates almost all the time:** In the 3rd inning of a tied game with the bases empty, turning a strikeout into an ordinary groundout or popup barely helps, whereas giving up even 1% of home runs costs massive run production. As our data proves, switching unconditionally to a contact-oriented approach across all 2025 games **hurts every single one of the 27 hitters** (`−0.014` to `−0.032 pp WP` per turn).
- **Why one specific moment flips the math:** Suppose it is **Bottom of the 9th, tied score, 1 out, runner on 3rd base**.
  - **Strikeout (`K`):** Terrible! Now there are 2 outs—sacrifice flies and groundouts no longer score the runner, so your team's win probability plunges from ~83% down to ~64%!
  - **Ordinary Contact (`C`):** Amazing! Singles, doubles, triples, sacrifice flies, errors, and many groundouts all score the winning run right now—giving ~88% win probability!
  - **Home Run (`HR`):** 100% win probability—only ~12 percentage points better than ordinary contact, because Run #2 and Run #3 have **zero value** once Run #1 walks the game off!
  - Compare the gap: avoiding a strikeout gains **+19 to +25 pp WP**, while losing a home run only costs **−11 to −13 pp WP**! That means cutting just **0.51 strikeouts** offsets losing **1.00 home run**!
- **The Central Question:** When should one of these 27 hitters switch from **HOA** to a **Win-Conditioned Approach (WCA)**—sacrificing some home-run power to cut strikeouts—which hitters show mechanical capacity to do it, and how fragile is the gain under real-world baseball risks?

---

## Chapter 2 — The Big Picture & Chronological Architecture

Solving this question without hand-waving or hindsight bias requires **eight modular stages** connected in a strict chronological pipeline:

```mermaid
flowchart TD
    S0["Raw Official Data (2015–2025)<br/>Retrosheet (25,191 games) + Statcast (1.53M pitches) + Chadwick (24,672 IDs)"]
    S0 --> S1["Data Reconciliation & Turn-Start Builder<br/>data.py & pitches.py -> 25,188 accepted games, 1,909,015 eligible starts"]
    S1 --> SPLIT["Chronological Split (Zero Future Leakage)<br/>Train: 2015–2023 (1.54M) | Select: 2024 (182,903) | Refit <=2024 | Confirm: 2025 (183,385)"]
    SPLIT --> M1["Stage 1: Natural Hitter Outcome Model<br/>Dirichlet-Multinomial (K=58, A=350.5) + Context Pooling (lambda=300)"]
    SPLIT --> M2["Stage 2: Joint Play Destination Model<br/>Empirical Bayes Complete Branches (1,012 -> 376 cells, strength=20)"]
    SPLIT --> M3["Stage 3: Win Probability Models<br/>Monotone HistGBDT (120 trees) vs. Monotone L2 Logistic (19 features)"]
    M1 & M2 & M3 --> M4["Stage 4: Absorbing Markov Chains<br/>LU Half-Inning Run PMFs + Stationary Extra Innings + 12-Count Foul Loops"]
    M4 --> M5["Stage 5: Linear Event Pricing & Neutral Schedules<br/>Exact Marginal Prices (1e-16) + 24-Cell Legacy / Hist / Uniform Neutral"]
    S1 --> M7["Stage 7: Statcast Bat-Tracking Adjustability<br/>Cross-Fitted B-Spline Overlap Weighting + Empirical Bayes Transfer"]
    M5 & M7 --> M6["Stage 6: Policy, Continuous HiGHS LP & Same-Dose Combined Stress<br/>648 Standardized Matchups + 17,204 Actual 2025 Starts"]
    M1 & M2 & M3 --> M8A["Stage 8A: 200-Draw Paired Game-Block Bootstrap<br/>Joint Refit on Shared Game Weights (Archived 378 Fixed-Dose Bounds)"]
    M7 --> M8B["Stage 8B: Blocked Randomized Practice Pilot<br/>FWL Block-Adjusted ITT Estimator + Monte Carlo Power Simulator"]
    M6 & M8A & M8B --> OUT["Immutable Release: results/strategy-v7/ (44 Hash-Verified Files)<br/>130 Tests | 787 Release Checks | 10-Slide PPTX | Offline HTML Explorer"]
```

### 2.1 Strict Chronological Partitions & Exact Sample Sizes
Every model in `results/model.joblib` was built on a strict forward-in-time schedule (`results/model_validation.json`):

| Partition | Calendar Dates | Games | Eligible Turn Starts | Purpose |
| --- | --- | ---: | ---: | --- |
| **Initial Training** | `2015-04-05` to `2023-10-01` | 20,329 | 1,542,727 | Fit candidate transitions & win models (`2021–2023` for 3-yr HOA) |
| **Validation / Selection** | `2024-03-20` to `2024-09-30` | 2,429 | 182,903 | Select winning model families & hyperparameters (strictly unseen games) |
| **Frozen Refit** | Through `2024-09-30` | 22,758 | 1,725,630 | Refit *winning* architectures (`2022–2024`, `549,834` turns for HOA) → `model.joblib` |
| **Confirmation** | `2025-03-18` to `2025-09-28` | 2,430 | 183,385 *(17,204 cohort)* | Evaluate frozen model out-of-sample on 2025 regular season |

### 2.2 Four Anti-Leakage Firewalls Built Into the Code
1. **Suspended Games (`available_dates`):** If a game starts May 10 and is suspended by rain until August 20, its label (`home_win`) only became known on August 20. Using `max(game_date, completion_date)` guarantees that May turns never leak August outcomes into June training sets.
2. **Pre-Decision Allowlist (`PREDECISION_FIELDS` in `models/core.py`):** Every feature builder filters the DataFrame through a strict allowlist (`inning`, `bottom`, `score_diff`, `outs`, `bases`, `scheduled`, `automatic_runner`, `home_bats_first`, `game_date`, `batter_id`, `pitcher_id`, `bats`, `throws`, `pitcher_quality`). Realized outcomes, final scores, or post-pitch Statcast tracking literally *cannot* enter predictors.
3. **Past-Only Opponent History (`allow_exact_matches=False`):** Pitcher quality on date $t$ aggregates strictly prior calendar days ($< t$), excluding same-day games.
4. **Turn-Start Denominator (No Hindsight Outcome Filtering):** All **17,204** eligible 2025 turns for the 27 hitters remain in the denominator—including turns ending in pitchless intentional walks (7 of the 30 fixed-dose passes!), runner-only 3rd outs, or mid-turn pinch hitters—because a coach decides *before* the turn starts, not after seeing the outcome.

*(Honest disclosure: Because both 2024 and 2025 outputs were examined while iterating on later policy stress suites, `strategy-v7` explicitly stamps its research status as `retrospective_reuse_2024_and_2025` rather than a prospective live trial.)*

---

## Chapter 3 — Data Engineering, Cleaning & Reconciliation (1.91M Turns & 1.42M Pitches)

Before any statistics run, `src/sabr_strategy/data.py`, `src/sabr_strategy/pitches.py`, and `src/sabr_strategy/mechanics/data.py` build a verified, hash-pinned data foundation from three external sources.

### 3.1 Provenance & Exact Reconciliation
1. **Retrosheet Play-by-Play, Game Logs & Raw Event Archives (2015–2025):**
   - Download URLs, HTTP metadata, timestamps, and SHA-256 hashes are pinned in `data/raw/retrosheet/*.json` and `data/input_catalog.json`.
   - Raw event zip archives (`data/raw/retrosheet_rules/`) supply rule flags not always present in CSV plays: scheduled 7- vs. 9-inning length, automatic extra-inning runner flags, mid-turn substitution `NP` records, and pitch-bearing administrative sequences.
   - **Independent Cross-Check:** For every one of the **25,191** regular-season games, we reconstruct the entire game from pitch-by-pitch plays and check whether our summed home score, away score, total outs, home PAs, and away PAs match Retrosheet's official independent game-log box score **to the exact integer**.
   - **Result:** **25,188 games** (**1,909,015 eligible turn starts**) match 100% identically. Exactly **3 games** are quarantined (`accepted = False`):
     - `PIT201609290`: Official tie game (no winner for binary `home_win` target).
     - `BOS201705020`: Source out-count discrepancy between play file and game log.
     - `ANA201904040`: Duplicate/conflicting play keys in source feed.
2. **Chadwick Bureau Player Register (`data/processed/player_crosswalk.csv`):**
   - **24,672** player records mapping Retrosheet IDs (e.g., `cruzo001`) one-to-one to Statcast MLBAM IDs (e.g., `665833`), with git commit and SHA-256 hashes pinned in `data/raw/chadwick/provenance_manifest.json`.
3. **MLB Baseball Savant / Statcast Tracking (2024–2025):**
   - Raw archive: **1,531,043** pitches → filtered strictly to regular season (`game_type == 'R'`) = **1,424,426** pitch opportunities (`79,504` spring training and `27,113` postseason pitches excluded).
   - **League Mechanics Table (`data/processed/mechanics_league.parquet`):** All **1,424,426** regular-season pitch rows (`25` columns, keyed by `game_pk, at_bat_number, pitch_number`) yielding **679,286** context-valid swings across **786 MLB players** (`340,277` in 2024; `339,009` in 2025).
   - **Cohort Pitch Snapshots (`pitches_2024.parquet`, `pitches_2025.parquet`):** All **134,310** regular-season cohort pitch/count records (`64,831` in 2024; `69,479` in 2025), including `642` `automatic_ball` and `18` `automatic_strike` pitch-clock rows (kept in count audits, excluded from swing-mechanics models). Statcast final scores independently cross-verify all **4,859** modern regular-season games!

### 3.2 Crucial Cleaning Decisions (and Why They Prevent Bias)
- **How `build_turns` partitions component plays (`data.py`):** A batting turn starts whenever a new game begins, a new half-inning begins, or the *previous* play completed a plate appearance (`previous_completes = d.completes_pa.shift(1, fill_value=False).astype(bool)`). That keeps intervening stolen bases, wild pitches, balks, and runner-only 3rd outs inside the exact turn they happened in, storing cumulative runs and states of every earlier sub-play in `prior_components_json`.
- **Separating Opportunity vs. Estimation Eligibility:** If Batter A starts a turn, takes 2 pitches, and gets replaced by pinch-hitter Batter B who hits a double, Batter A's turn stays in `eligible_start = True` (so the pre-turn opportunity ledger is never biased), while `hoa_estimation_eligible = False` excludes it from fitting Batter A's hitting probabilities (`14` unattributable turns in 2024; `11` in 2025).
- **Why MLB's "Competitive Swings" Filter Is Deliberately Avoided:** Statcast's public leaderboard filters to "competitive swings" (roughly the top 90% fastest swings per hitter plus fast exit-velocity swings). Because we are investigating **intentional swing shortening and deceleration**, throwing away slower swings would create severe **selection bias**—deleting the very phenomenon we want to measure! Likewise, non-swings ("takes") keep `NaN` (structurally missing) bat tracking rather than being zero-filled.

---

## Chapter 4 — Encoding Exact Baseball Physics in Code (`engine.py`)

Machine-learning models do not naturally understand baseball rules—they will happily predict negative probabilities, 4 baserunners, or runs scoring on a force 3rd out unless you build a strict rulebook around them. `src/sabr_strategy/engine.py` is that rulebook.

### 4.1 Binary Bitmasks for Baserunners (Taught From Scratch)
Instead of storing three separate Boolean columns (`on_first`, `on_second`, `on_third`), we pack all three bases into one integer `bases` from `0` to `7` using **base-2 (binary) digits**:
- 1st base = $2^0 = 1$ (binary `001`)
- 2nd base = $2^1 = 2$ (binary `010`)
- 3rd base = $2^2 = 4$ (binary `100`)

Adding the powers of 2 for occupied bases gives a unique number for every one of the 8 base states:
- Empty = `0` (`000`)
- 1st only = `1` (`001`)
- 2nd only = `2` (`010`) *(the extra-inning automatic runner!)*
- 1st & 2nd = `1 + 2 = 3` (`011`)
- **3rd only = `4` (`100`)**
- **1st & 3rd = `1 + 4 = 5` (`101`)** *(double-play state!)*
- **2nd & 3rd = `2 + 4 = 6` (`110`)**
- Bases loaded = `1 + 2 + 4 = 7` (`111`)

Bitwise operations make rule checks one-liners:
- Is 3rd occupied? `bool(bases & 4)` (e.g., `5 & 4 = 101 & 100 = 100 = 4 → True`).
- Is 1st occupied? `bool(bases & 1)` (needed to check whether a GIDP is legally possible!).
- How many runners are on base? `bases.bit_count()` (e.g., `(6).bit_count() == 2`).

### 4.2 Immutable `State` and `Branch` Objects & Runner Conservation
A **`State`** holds `(inning, bottom, d, outs, bases, scheduled, auto, home_bats_first)`, where `d = home_score - away_score`. A **`Branch`** represents one complete legal outcome of a batting turn:
`(p, runs, outs_after, bases_after, completes_pa, outcome, contact_type, third_out_force, batter_out_before_first, last_play_runs, prior_components)`.

Every single `Branch` must pass `validate_branch(state, branch)` before any calculation touches it:
1. **Exact Probability Check:** $0 \le p \le 1$, finite, and every complete set of branches sums to `1.0` within `MASS_TOLERANCE = 1e-10` (never clipped or silently renormalized!).
2. **Runner Conservation Law:**
   $$\text{Available} = \text{bit\_count}(\text{bases}) + \mathbf{1}(\text{completes\_pa})$$
   $$\text{Allocated} = \text{runs} + (\text{outs\_after} - \text{outs}) + \text{bit\_count}(\text{bases\_after})$$
   - *Example:* 1 out, runners on 1st & 3rd (`bases = 5`, 2 runners), batter completes PA (`+1` → **3 available**). Suppose batter hits a single scoring the runner from 3rd (`runs = 1`), 0 new outs (`outs_after - outs = 0`), leaving runners on 1st & 2nd (`bases_after = 3`, 2 runners). Then $\text{Allocated} = 1 + 0 + 2 = 3 = \text{Available}$! Legal!
   - On *any* play that does not end the half (`outs_after < 3`) and is not a walk-off, `Allocated` must equal `Available` **identically**. (On a 3rd out, stranded runners vanish, so `Allocated <= Available` and `bases_after` must equal `0`.)
3. **Force & Batter-Before-First Third-Out Rule:** If `third_out_force` or `batter_out_before_first` is `True`, then `outs_after` must equal `3` and `last_play_runs` must equal `0`! *(Why track `last_play_runs` separately from `runs`? Because if a runner scored on a wild pitch earlier in the turn and then the batter grounded into a force 3rd out, `runs = 1` is legally credited while `last_play_runs = 0`!)*

### 4.3 Walk-Off Resolution & Exact State Advancement (`resolve_walkoff_branch`, `advance`)
When `state.bottom` is `True` and `state.inning >= state.scheduled`, let `needed = 1 - batting_margin` (for a tied game, `needed = 1`; down by 1, `needed = 2`):
- If an earlier component play in `prior_components` already reached `cumulative >= needed`, `resolve_walkoff_branch` stops the turn right at that earlier play!
- If the final play is **not** a home run and `runs > needed` (e.g., a bases-loaded double when tied), `runs` is capped cleanly at `needed` per official MLB walk-off scoring rules.
- If the final play **is** a `home_run`, all runners + batter stay legally credited (e.g., a walk-off grand slam credits all 4 runs).
- Finally, `advance(state, branch)` moves to the next state:
  - Walk-off? Returns `(None, 1.0 or 0.0, half_ended=True)` — exact terminal win probability!
  - `outs_after < 3`? Updates `d`, `outs`, `bases` inside the same half-inning (`half_ended=False`).
  - `outs_after == 3` in the Top of the 9th+ with the Home team already ahead, OR in the Bottom of the 9th+ with `d != 0`? Game over — exact `1.0` or `0.0`!
  - Otherwise, flips top↔bottom (advancing `inning` after the bottom half), resets `outs = 0`, and sets `bases = 2` if `auto` is enabled and `inning > scheduled` (extra-inning automatic runner on 2nd!) or `bases = 0` otherwise.

---

## Chapter 5 — Stage 1: Natural Hitter Outcomes (Dirichlet–Multinomial Hierarchical Model)

Now we build the first statistical model (`src/sabr_strategy/models/core.py` & `outcomes.py`): **predicting the exact probability of all $K = 58$ exclusive `primary_outcome|contact_type` classes for any hitter in any pre-turn matchup.**

### 5.1 Why Raw Sample Averages Fail
Suppose Oneil Cruz faces a tough right-handed pitcher with 1 out and a runner on 3rd base. Even across 3 full MLB seasons (`2022–2024`), how many times did Cruz bat in *that exact 5-dimensional situation*? Maybe **3 times**! If he happened to hit 1 sacrifice fly, 1 groundout, and 1 strikeout, his raw empirical rates are `33.3% SF, 33.3% GO, 33.3% K, 0% HR, 0% single, 0% walk`! Obviously Cruz does not have a 0% chance of hitting a home run or single!

To get calibrated probabilities everywhere without losing each hitter's unique power/strikeout fingerprint, we use a **hierarchical Dirichlet–Multinomial model** with **multiplicative context tilting**.

### 5.2 Complete Step-by-Step Derivation: From Coin Flips to Dirichlet–Multinomial

#### Step 1 — Start with 2 Outcomes (Coin Flips: Beta–Binomial)
Imagine you have hundreds of baseball hitters, and for simplicity suppose each turn only has **2 outcomes**: Strikeout ($K$) or Not-Strikeout ($\neg K$). Hitter $i$ has an unknown true strikeout probability $p_i \in (0, 1)$, bats $N_i$ times, and records $n_i$ strikeouts.
- **Binomial Likelihood:** Given $p_i$, the chance of seeing $n_i$ strikeouts in $N_i$ tries is:
  $$P(n_i \mid p_i) = \binom{N_i}{n_i}\,p_i^{n_i}(1 - p_i)^{N_i - n_i}$$
- **Beta Prior across the League:** Across all MLB hitters, true strikeout rates vary—most sit between `12%` and `35%`. A smooth probability curve over $(0, 1)$ controlled by two positive numbers $(\alpha_1, \alpha_2)$ (with total strength $A = \alpha_1 + \alpha_2$) is the **Beta distribution**:
  $$\pi(p_i \mid \alpha_1, \alpha_2) = \frac{\Gamma(\alpha_1 + \alpha_2)}{\Gamma(\alpha_1)\Gamma(\alpha_2)}\,p_i^{\alpha_1 - 1}(1 - p_i)^{\alpha_2 - 1}$$
  where $\Gamma(x)$ is the **Gamma function**—the smooth extension of factorial where $\Gamma(n) = (n - 1)!$ (so $\Gamma(1)=1, \Gamma(2)=1, \Gamma(3)=2, \Gamma(4)=6$) and $\Gamma(x+1) = x\,\Gamma(x)$.
  *Check why the front fraction is there:* It is the exact normalizing constant guaranteeing $\int_0^1 \pi(p_i)\,dp_i = 1$, which means for *any* positive numbers $u, v$:
  $$\int_0^1 p^{u - 1}(1 - p)^{v - 1}\,dp = \frac{\Gamma(u)\Gamma(v)}{\Gamma(u + v)}$$
- **Posterior Mean (Shrinking a Hitter's Rate):** Multiply Likelihood × Prior:
  $$p_i^{n_i}(1 - p_i)^{N_i - n_i} \times p_i^{\alpha_1 - 1}(1 - p_i)^{\alpha_2 - 1} = p_i^{(\alpha_1 + n_i) - 1}(1 - p_i)^{(\alpha_2 + N_i - n_i) - 1}$$
  It's just another Beta distribution with updated counts $(\alpha_1 + n_i,\; \alpha_2 + N_i - n_i)$! Its average (posterior expectation) is simply:
  $$\mathbb{E}[p_i \mid n_i] = \frac{n_i + \alpha_1}{N_i + \alpha_1 + \alpha_2}$$
  **Look how intuitive that is:** $\alpha_1$ and $\alpha_2$ act literally like **virtual prior observations**! If a rookie has $N_i = 5$ turns, the prior dominates; if a veteran has $N_i = 1,800$ turns, their own stats dominate!
- **Integrating Out Unknown $p_i$ to Learn $(\alpha_1, \alpha_2)$ From Data:**
  How do we choose $\alpha_1$ and $\alpha_2$ instead of guessing them? Integrate out every hitter's unknown $p_i$ using the exact integral identity above:
  $$P(n_i \mid \alpha_1, \alpha_2) = \int_0^1 P(n_i \mid p_i)\,\pi(p_i \mid \alpha_1, \alpha_2)\,dp_i = \binom{N_i}{n_i} \frac{\Gamma(A)}{\Gamma(\alpha_1)\Gamma(\alpha_2)} \int_0^1 p_i^{(\alpha_1 + n_i) - 1}(1 - p_i)^{(\alpha_2 + N_i - n_i) - 1}\,dp_i$$
  $$= \binom{N_i}{n_i} \cdot \frac{\Gamma(A)}{\Gamma(A + N_i)} \cdot \frac{\Gamma(\alpha_1 + n_i)}{\Gamma(\alpha_1)} \cdot \frac{\Gamma(\alpha_2 + N_i - n_i)}{\Gamma(\alpha_2)}$$

#### Step 2 — Generalize From 2 Outcomes to All $K = 58$ Baseball Outcomes (Dirichlet–Multinomial)
Now replace the 2-outcome coin with a $K$-outcome baseball die ($K = 58$ classes in `2022–2024`!). The Multinomial distribution replaces Binomial, and the **Dirichlet distribution** $\pi(p_i \mid \alpha) = \frac{\Gamma(A)}{\prod_{k=1}^K \Gamma(\alpha_k)} \prod_{k=1}^K p_{ik}^{\alpha_k - 1}$ (with $A = \sum_{k=1}^K \alpha_k$) replaces Beta. By the exact same multivariate integral identity:

$$P(n_i \mid \alpha) = \left(\frac{N_i!}{\prod_{k=1}^{K} n_{ik}!}\right) \cdot \frac{\Gamma(A)}{\Gamma(A + N_i)} \prod_{k=1}^{K} \frac{\Gamma(\alpha_k + n_{ik})}{\Gamma(\alpha_k)}$$

Taking the natural logarithm and summing over **every MLB hitter $i$** in the 3-year training window (`549,834` turns in `2022–2024`), dropping the constant $\log(N_i!/\prod n_{ik}!)$ that doesn't depend on $\alpha$, yields the **exact marginal log-likelihood** in `fit_count_prior` (`models/core.py`):

$$\ell(\alpha) = \sum_{i} \left[\log\Gamma(A) - \log\Gamma(A + N_i) + \sum_{k=1}^{K} \Big(\log\Gamma(\alpha_k + n_{ik}) - \log\Gamma(\alpha_k)\Big)\right]$$

#### Step 3 — Deriving the Exact Analytic Gradient (Every Term!)
Define the **digamma function** $\psi(x) = \frac{d}{dx}\log\Gamma(x)$. Because $A = \alpha_1 + \dots + \alpha_K$, we have $\frac{\partial A}{\partial \alpha_k} = 1$, while for $j \ne k$, $\alpha_j$ does not depend on $\alpha_k$ ($\frac{\partial \alpha_j}{\partial \alpha_k} = 0$). Differentiating $\ell(\alpha)$ with respect to $\alpha_k$:

$$\frac{\partial \ell}{\partial \alpha_k} = \sum_{i} \Big[\psi(A) - \psi(A + N_i) + \psi(\alpha_k + n_{ik}) - \psi(\alpha_k)\Big]$$

To keep every $\alpha_k$ strictly positive inside `[1e-6, 1e6]`, `fit_count_prior` parameterizes $\theta_k = \log \alpha_k$ (so $\alpha_k = e^{\theta_k}$). By the chain rule:

$$\frac{\partial (-\ell)}{\partial \theta_k} = -\alpha_k \frac{\partial \ell}{\partial \alpha_k}$$

Running `L-BFGS-B` on `2022–2024` converges cleanly in **237 iterations** (with **0** parameters hitting boundaries!) to an optimal league prior strength of **$A = \sum_{k=1}^{58} \alpha_k = 350.50$** virtual batting turns! That single data-learned number tells us how strongly MLB hitters differ across detailed outcome/contact profiles: a rookie with 0 turns starts at league average $g_k = \alpha_k / 350.50$; a veteran with 1,750 turns over 3 seasons gets $\frac{1750}{1750 + 350.5} \approx 83.3\%$ weight on their own history!

### 5.3 Strictly Past-Only Pitcher Quality (`PitcherHistory`)
Before any turn on calendar date $t$, we retrieve the opposing pitcher's cumulative counts $(n, n_K, n_{BB}, n_{HR})$ from **strictly prior calendar days ($< t$)** via `pd.merge_asof(..., direction="backward", allow_exact_matches=False)`. Shrinking each rate toward a 200-turn prior `(0.225, 0.085, 0.032)`:

$$\widehat{r}_K = \frac{n_K + 200(0.225)}{n + 200}, \quad \widehat{r}_{BB} = \frac{n_{BB} + 200(0.085)}{n + 200}, \quad \widehat{r}_{HR} = \frac{n_{HR} + 200(0.032)}{n + 200}, \quad Q_p = \widehat{r}_K - \widehat{r}_{BB} - 2\widehat{r}_{HR}$$

- *Example:* A brand-new rookie pitcher ($n=0$) has $Q_p = 0.225 - 0.085 - 2(0.032) = 0.076$ (middle bin). An elite closer with `35% K, 7% BB, 2% HR` over 400 prior batters has $Q_p \approx 0.308 - 0.075 - 2(0.024) = 0.185$ (top quality bin!).
- $Q_p$ is discretized into 5 bins using edges `[0.00, 0.05, 0.10, 0.15]`.

### 5.4 Multiplicative Context Tilting & Worked Numerical Example
Each pre-turn matchup sits in a 5-part context cell $c = (\text{resolved\_bats}, \text{throws}, \text{quality\_bin}, \text{outs}, \text{bases})$. Using our learned Dirichlet prior $\alpha$ (global rate $g_k = \alpha_k / A$):

$$b_{ik} = \frac{n_{ik} + \alpha_k}{N_i + A}, \qquad c_{ck} = \frac{n_{ck} + \alpha_k}{N_c + A}, \qquad t_{ick} = \frac{b_{ik}\,c_{ck} / g_k}{\sum_{h=1}^{K} b_{ih}\,c_{ch} / g_h}, \qquad \widetilde{p}_{ick} = \frac{n_{ick} + \lambda\,t_{ick}}{N_{ic} + \lambda}$$

**Worked Toy Example (Why Dividing by $g_k$ Is Essential!):**
Suppose league-average strikeout rate is $g_K = 22\%$.
- Hitter $i$ (a power-variance slugger) strikes out at $b_{iK} = 33\%$ overall — that is **$1.5\times$** league average ($33/22 = 1.5$).
- Context $c$ (facing an elite pitcher with 1 out and R3) has a league strikeout rate of $c_{cK} = 26.4\%$ — that is **$1.2\times$** league average ($26.4/22 = 1.2$).
- Combining hitter skill ($1.5\times$) and pitcher/context difficulty ($1.2\times$) onto the league baseline ($22\%$) gives:
  $$g_K \times 1.5 \times 1.2 = 22\% \times 1.8 = 39.6\% = \frac{0.33 \times 0.264}{0.22}$$
- Notice what happens if you *forgot* to divide by $g_K$: you would get $0.33 \times 0.264 = 0.087$, crushing rare events and distorting relative odds! Dividing by $g_k$ keeps the ratio **multiplicatively consistent** (like the famous baseball **Log5** method generalized to all 58 classes simultaneously!).
- Finally, if hitter $i$ has $N_{ic} = 6$ real plate appearances in that exact cell, we pool them with strength $\lambda = 300$: $\frac{n_{ick} + 300\,t_{ick}}{6 + 300}$ (so 6 noisy turns nudge the prediction gently by $\sim 2\%$ instead of blowing it up!).
- **Structural Legal Mask (`_legal_target`):** Before returning probabilities, every physically impossible class in that state is multiplied by `0` (for example, `grounded_into_double_play` is `0` whenever `outs == 2` or `(bases & 1) == 0`; `sac_fly` is `0` whenever `outs == 2` or `bases == 0`; `triple_play` is `0` unless `outs == 0` and `bases.bit_count() >= 2`) and the remaining legal probabilities are renormalized to sum cleanly to `1.0`.

### 5.5 2024 Model Selection & 3-Family Prior-Only Calibration
On strictly unseen **2024 validation** (`182,889` attributable turns), four HOA candidates competed:

| HOA Candidate Model | Context Features | Pooling $\lambda$ | 2024 Log Loss | 2024 Brier Score | Selected? |
| --- | --- | ---: | ---: | ---: | --- |
| `platoon_100` | `bats × throws` only | 100 | 2.40164 | 0.87084 | No |
| `context_30` | Full 5-tuple context | 30 | 2.37027 | 0.87066 | No |
| `context_100` | Full 5-tuple context | 100 | 2.34560 | 0.86750 | No |
| **`context_300`** | **Full 5-tuple context** | **300** | **2.33954** | **0.86684** | **Yes (beat next best by `0.00606 > 0.0005`)** |

Refitted through 2024 (`549,834` turns), **`context_300`** confirmed strongly on **2025**: **2.31078** log loss vs. **2.35182** for a cohort count prior (`17,203` cohort turns) and **2.34329** league-wide (`183,374` turns).

**The Late-Game IBB Calibration Discovery (`calibrated_hoa_wrapper` in `policy/stress.py`):**
While `context_300` is well-calibrated overall, its 5-tuple context `(bats, throws, quality, outs, bases)` intentionally omits **inning and score** so cells don't become too tiny. In one hyper-specific situation—**tied bottom 9th+, runner on 3rd, 1 out**—managers issue far more intentional walks (`37` actual IBBs across `164` league turns in 2025 vs. `1.71` predicted by frozen HOA!).

To measure how much this affects our recommendations *without* overfitting to 2025, we fit a compact **10-feature log-linear offset layer strictly on 2024 data** (`results/case/offsets_3_fit_2024.csv`) adjusting three tactical event families—`intentional_walk`, `sac_fly`, and `grounded_into_double_play`—via:

$$p^{\text{cal}}_{ik} = \frac{p_{ik}\,\exp\!\big(X_i^\top \beta_{g(k)}\big)}{\sum_{h=1}^{58} p_{ih}\,\exp\!\big(X_i^\top \beta_{g(h)}\big)}$$

where $X_i$ contains `1` (intercept), `third_occupied`, `first_open`, `outs==1`, `outs==2`, `late_close` (`inning >= 8` & `|score_diff| <= 1`), `last_tied`, `last_tied & third`, `last_tied & first_open`, and `bases_loaded`. Across **7 rolling prior-only seasons (2019–2025)**, this 3-family calibration improved log loss in **7/7 seasons** (both league-wide and cohort) and lifted 2025 tied-last R3 1-out predicted IBBs from **1.71 → 30.50** (preserving every structural zero identically!).

---

## Chapter 6 — Stage 2: Joint Play Destinations (`JointTransitionModel`)

Stage 1 tells us the probability of each of the 58 `primary_outcome|contact_type` classes (for instance, `single|line_drive` or `out|ground_ball`). Stage 2 (`src/sabr_strategy/models/transitions.py`) answers the next question: **given the starting `(outs, bases)` and that exact outcome class, where do the baserunners actually end up and how many runs score?**

### 6.1 Why Predicting Runs, Outs, and Next Bases Separately Would Break Baseball
Suppose it is 1 out with runners on 1st and 3rd (`outs=1, bases=5`) and the batter hits `single|ground_ball`. In real baseball, three different legal endings can occur:
- Ending A (most common): Runner from 3rd scores (`runs=1`), runner from 1st stops at 2nd, batter reaches 1st → `(runs=1, outs_after=1, bases_after=3)`.
- Ending B (aggressive baserunning): Runner from 3rd scores (`runs=1`), runner from 1st sprints all the way to 3rd, batter reaches 1st → `(runs=1, outs_after=1, bases_after=5)`.
- Ending C (throw-out trying for 3rd): Runner from 3rd scores (`runs=1`), runner from 1st is thrown out trying to reach 3rd (`outs_after=2`), batter reaches 1st → `(runs=1, outs_after=2, bases_after=1)`.

If you modeled `P(runs)`, `P(outs_after)`, and `P(bases_after)` as three *separate* models and multiplied them together, you would assign positive probability to physically impossible fantasies like `(runs=1, outs_after=2, bases_after=5)`—creating 4 people out of 3!

`JointTransitionModel` avoids this completely by treating the entire destination signature $j = (\text{runs}, \text{outs\_after}, \text{bases\_after}, \text{completes\_pa}, \text{third\_out\_force}, \text{batter\_out\_before\_first}, \text{last\_play\_runs}, \text{prior\_components})$ as **one single indivisible outcome**.

### 6.2 Empirical-Bayes Destination Shrinkage (With a Worked Example)
Across `2015–2024`, our training set contains **1,725,585 legal plays** (excluding `called_game` weather-shortened endings) covering **1,012 exact `(outs, bases, primary|contact)` cells** grouped inside **376 parent `(outs, bases, primary)` cells**.

For a rare detailed cell—say `(outs=1, bases=6, single|popup)`—we might only have 8 historical examples, whereas its parent `(outs=1, bases=6, single)` has thousands! So we shrink the exact cell's counts $n_{s,k,j}$ toward the parent cell's legal distribution $m_{s,p,j} / \sum_h m_{s,p,h}$ with fixed pseudo-count strength **`20.0`**:

$$P(j \mid s, k) = \frac{n_{s,k,j} + 20 \cdot \dfrac{m_{s,p,j}}{\sum_h m_{s,p,h}}}{\sum_h n_{s,k,h} + 20}$$

**Worked Numerical Example:**
Suppose in `(outs=1, bases=4, single|popup)` we observed only $N_{\text{exact}} = 5$ plays: 4 times the runner on 3rd scored (`runs=1`) and 1 time he held at 3rd (`runs=0`). Meanwhile, in the parent cell `(outs=1, bases=4, single)` across all contact types, the runner scored `96%` of the time and held `4%` of the time.
- Raw noisy estimate: `4 / 5 = 80.0%` scoring.
- Shrunk Empirical-Bayes estimate:
  $$P(\text{runs}=1) = \frac{4 + 20(0.96)}{5 + 20} = \frac{23.2}{25} = 92.8\%, \qquad P(\text{runs}=0) = \frac{1 + 20(0.04)}{5 + 20} = \frac{1.8}{25} = 7.2\%$$
  Notice how smooth and sensible that is: when $N_{\text{exact}} = 500$, the 20 prior pseudo-counts carry less than 4% weight so the exact contact shape dominates; when $N_{\text{exact}} = 5$, the parent prevents wild overfitting!

### 6.3 Legality Filtering, Exact Fallbacks & Out-of-Sample Accuracy
- **Per-query legality filter:** Before combining counts, every candidate signature $j$ is run through `resolve_walkoff_branch(state, b)` and `validate_branch(state, b)`. That way, a walk-off single that ended with 0 runs capped in the 9th inning never pollutes an ordinary 3rd-inning transition law.
- **Zero fabricated fallbacks:** If a cell has no parent empirical history, **only three deterministic baseball rules** are permitted: ordinary `strikeout` (+1 out, bases unchanged unless out #3), `home_run` (all runners + batter score, bases empty), and `walk`/`IBB`/`HBP`/`interference` (forced runner advancement). Every other unsupported cell explicitly raises `UnsupportedTransition`.
- **2025 Confirmation Accuracy (`results/model_validation.json`):** Out of **183,380** test plays in 2025, **183,379** (**99.9995%**) had a supported destination law (only 1 exotic `(0, 1) non_pa|unknown` turn had no historical support), achieving a conditional joint log loss of **0.3243** and a mean predicted-minus-observed run bias of just **`+0.000086` runs per turn** (less than one ten-thousandth of a run!).

---

## Chapter 7 — Stage 3: Score-Monotone Win Probability (`MonotoneWinModel`)

After Stage 1 + Stage 2 move the game from state $s$ to next state $s'$, Stage 3 (`src/sabr_strategy/models/win_probability.py`) asks: **what is the Home team's probability of eventually winning from live state $s'$?**

### 7.1 Grading Probability Predictions: Log Loss & Brier Score (Weather Analogy)
Imagine two weather forecasters predicting rain over 2 days. Day 1 rains (`y = 1`); Day 2 is sunny (`y = 0`).
- Forecaster A predicts `0.80` on Day 1 and `0.10` on Day 2.
- Forecaster B predicts `0.99` on Day 1 and `0.50` on Day 2.

How do we score them fairly so a forecaster can *only* win by reporting honest true probabilities? Using **proper scoring rules**:
1. **Log Loss (Binary Cross-Entropy):**
   $$\text{LogLoss} = -\frac{1}{N}\sum_{i=1}^{N} \Big[y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i)\Big]$$
   - Forecaster A: $-\frac{1}{2}[\log(0.80) + \log(0.90)] = -\frac{1}{2}[-0.2231 - 0.1054] = 0.164$.
   - Forecaster B: $-\frac{1}{2}[\log(0.99) + \log(0.50)] = -\frac{1}{2}[-0.0101 - 0.6931] = 0.352$ (much worse!).
   - What if a cocky model predicts `0.999` and is wrong? $-\log(0.001) = +6.91$ — a massive penalty!
2. **Brier Score (Probability MSE):**
   $$\text{Brier} = \frac{1}{N}\sum_{i=1}^{N} (\hat{p}_i - y_i)^2$$
   - Forecaster A: $\frac{1}{2}[(0.80-1)^2 + (0.10-0)^2] = \frac{1}{2}[0.04 + 0.01] = 0.025$.
   - Lower is better for both!

### 7.2 Exact Terminal Bypass & All 19 Standardized Features (Worked Vector!)
Before any machine-learning model is ever called, `MonotoneWinModel.predict_home` handles **exact baseball endings**:
- Bottom of the 9th+ with the last-batting team already ahead → exact `1.0` (or `0.0`).
- Third out ending the game (Home leads after Top 9th+, or non-tied after Bottom 9th+) → exact `1.0` or `0.0`.
- Third out that *doesn't* end the game → automatically flips to the next half-inning (`outs = 0`, placing the automatic runner on 2nd if entering extras) before evaluating!

For every remaining **live state**, `we_features` builds **19 carefully engineered features** (standardized to mean 0, SD 1 on the training set):

**Worked Example:** Let's compute the exact 19-number raw feature vector for **Bottom of the 9th, Home trailing by 1 (`d = -1`), 1 out, runner on 3rd (`bases = 4`), 9-inning 2025 game with ghost runner**:
- Remaining regulation halves: $R = \max(0, 2(9 - 9) + 2 - 1) = 1$.
- Home is batting, so $H = +1$.
1. `score_diff` = $D = -1.0$ **(monotone +1)**
2. `score_per_time` = $D / \sqrt{R + 1} = -1 / \sqrt{2} = -0.7071$ **(monotone +1)** — *Why $\sqrt{R + 1}$?* Think of future runs scored like flipping coins: if you flip a coin $R$ times, the variance of your net score grows proportionally to $R$, so its **standard deviation (typical swing size)** grows proportionally to $\sqrt{R}$! Dividing the lead $D$ by $\sqrt{R + 1}$ converts "runs ahead" into **standard deviations ahead** (like a $z$-score of the lead!)—capturing cleanly why a 1-run lead in the 9th ($1/\sqrt{2} = 0.71$) is way safer than a 1-run lead in the 2nd ($1/\sqrt{16} = 0.25$)!
3. `signed_log_score` = $\text{sign}(D)\log(1 + |D|) = -\log(2) = -0.6931$ **(monotone +1)** — *Why?* Going from tied to ahead by 1 changes WP enormously; going from ahead by 9 to ahead by 10 barely moves WP from 99.8% to 99.9%. Taking $\log(1+|D|)$ compresses huge blowouts smoothly!
4. `bottom` = `1.0`, `batting_home` = `1.0`
5. `outs` = `1.0`, `batting_outs` = $H \cdot 1 = +1.0$ *(signed interaction: outs hurt Home when Home bats, help Home when Away bats!)*
6. `first, second, third` = `(0, 0, 1)` and `batting_first, batting_second, batting_third` = `(0, 0, +1)` *(signed interactions: a runner on 3rd helps Home when Home bats, hurts Home when Away bats!)*
7. `regulation_halves_remaining` = `1.0`, `extra_depth` = $\log(1 + 0) = 0.0$
8. `scheduled` = `9.0`, `automatic_runner` = `1.0`, `home_bats_first` = `0.0`, `modern_rules` = `1.0` (`year >= 2020`).

### 7.3 Two Score-Monotone Candidate Families & How Gradient-Boosted Trees Work
Why must win probability be **score-monotone**? Because in baseball, scoring a run for the Home team can **never** make the Home team *less* likely to win! An unconstrained ML model can easily memorize a noisy quirk in training data where leading by 4 in the 8th has `96.2%` WP while leading by 5 has `96.0%`—poisoning marginal event prices! Both candidate families prevent this mathematically:

#### Candidate A — Monotone L2 Logistic Regression:
Computes linear score $z_i = \beta_0 + x_i^\top \beta$ and win probability $\hat{p}_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}$, minimizing weighted log loss plus L2 penalty:

$$J(\beta_0, \beta) = \sum_{i=1}^{N} \tilde{w}_i\Big[\log(1 + e^{z_i}) - y_i z_i\Big] + \frac{\lambda}{2W}\sum_{j=1}^{19} \beta_j^2$$

*(Check why $\log(1+e^{z}) - yz$ equals binary log loss! When $y=1$, $-\log\frac{1}{1+e^{-z}} = \log(1+e^{-z}) = \log(1+e^z) - z$; when $y=0$, $-\log\frac{e^{-z}}{1+e^{-z}} = \log(1+e^z)$! Written via `np.logaddexp(0, z)` so $e^z$ never overflows!)*
Its exact gradient is simply $\nabla_{\beta} J = X^\top [\tilde{w} \odot (\sigma(z) - y)] + \frac{\lambda}{W}\beta$, solved via `L-BFGS-B` with hard bounds $\beta_1 \ge 0, \beta_2 \ge 0, \beta_3 \ge 0$! Because all three score features increase monotonically with $D$, having $\beta_1, \beta_2, \beta_3 \ge 0$ guarantees $\frac{\partial \hat{p}}{\partial D} \ge 0$ **everywhere on Earth**!

#### Candidate B — Monotone Histogram Gradient Boosting (`HistGradientBoostingClassifier`):
Logistic regression can only add straight-line effects of each feature unless you hand-code every interaction (like how 1 out + runner on 3rd matters totally differently in a tied 9th than down 5 in the 3rd!). Decision trees learn those interactions automatically:
1. **How a single decision tree works:** It asks a sequence of yes/no questions ("Is `score_per_time <= -0.5`?", "Is `third == 1`?", "Is `regulation_halves_remaining <= 2`?") to sort game states into at most `max_leaf_nodes = 15` buckets, requiring at least `min_samples_leaf = 500` historical turns in every bucket so no leaf overfits a tiny quirk.
2. **How Gradient Boosting chains 120 trees together:**
   - Start with log-odds constant $F_0(x) = \log\!\left(\frac{\bar{y}}{1 - \bar{y}}\right)$.
   - At step $m = 1, 2, \dots, 120$: compute every training turn's current residual error $r_i = y_i - \sigma(F_{m-1}(x_i))$. Fit a shallow regression tree $h_m(x)$ (with L2 leaf penalty `l2_regularization = 1.0`) to predict those residuals, and take a careful 6% step (`learning_rate = 0.06`):
     $$F_m(x) = F_{m-1}(x) + 0.06 \cdot h_m(x)$$
   - Final probability: $\hat{p}(x) = \sigma(F_{120}(x))$.
3. **How `monotonic_cst = [+1, +1, +1, 0, ..., 0]` enforces monotonicity:** Inside every single tree, whenever a node splits on feature 0, 1, or 2 (`score_diff`, `score_per_time`, `signed_log_score`), the tree builder enforces that the predicted value of **every leaf in the right subtree ($\text{higher score}$) must be $\ge$ every leaf in the left subtree ($\text{lower score}$)**! Since a sum of 120 nondecreasing functions is still nondecreasing, and $\sigma(\cdot)$ is strictly increasing, the entire boosted model is mathematically guaranteed score-monotone!

### 7.4 Validation, Calibration & Monotonicity Results
- **2024 Model Selection (`182,903` unseen turns):**
  - Monotone Logistic: Log Loss **`0.47163`**, Brier **`0.15814`**.
  - **Monotone HistGBDT (Selected):** Log Loss **`0.46998`** (beat logistic by `0.00165 > 0.0005`!), Brier **`0.15767`**.
- **2025 Confirmation (`183,385` turns):** Log Loss **`0.46388`**, Brier **`0.15569`**. Across 10 predicted probability deciles (from `3.8%` to `96.4%`), predicted win probabilities track observed 2025 home win rates within `max_bin_error = 2.09 pp` (`3.8%` pred vs `3.6%` obs; `25.4%` vs `25.0%`; `65.4%` vs `65.3%`; `74.8%` vs `75.1%`; `96.4%` vs `97.1%`)!
- **Monotonicity Audit (`win_monotonicity`):** Across **4,800** adjacent score pairs, **0 score reversals** (`largest_score_reversal = 0.0`). *(Separately, on an unconstrained diagnostic check of 3,280 adjacent outs pairs, there are 57 tiny tree-step fluctuations with max size `0.00067` WP, explicitly logged in `model_validation.json`.)*
- **Tree vs. Stationary Continuation Comparison:** Overall on 2025, Tree beats Stationary (`0.46388` vs. `0.46480`), **but** Stationary slightly beats Tree in **late-close games** (`0.39008` vs `0.39207`, $n=24,636$) and **extra innings** (`0.52076` vs `0.52344`, $n=2,366$). That exact empirical finding is why every stress test requires **both** win models to clear our threshold!

---

## Chapter 8 — Stage 4: Absorbing Markov Chains (Half-Innings, Extra Innings & Foul Loops)

This chapter explains the mathematical workhorse inside `src/sabr_strategy/engine.py` and `src/sabr_strategy/policy/counts.py`: solving exact probability distributions over an unbounded number of future events using linear algebra—with **zero simulation noise**.

### 8.1 Worked-By-Hand Toy Baseball Inning (Understanding $(I - Q)m = g$ and $(I - Q_0)f_k$)
Before looking at 24 baseball states, let's solve a tiny **2-state mini-inning** completely by hand so every single matrix symbol clicks permanently!

Suppose a simplified half-inning has only **2 live states** (`State 1`: 1 out, runner on 3rd; `State 2`: 2 outs, runner on 3rd) plus the absorbing **"3rd Out / Half Over"** state:
- From **State 1 (1 out, R3)**:
  - `30%` chance: Strikeout → `0` runs, moves to **State 2** (`Q_0[1,2] = 0.30`).
  - `20%` chance: Single → `1` run, stays in **State 1** (`Q_1[1,1] = 0.20`).
  - `40%` chance: Sacrifice Fly → `1` run, moves to **State 2** (`Q_1[1,2] = 0.40`).
  - `10%` chance: Double Play → `0` runs, **Half Over!** (`a_0[1] = 0.10`).
- From **State 2 (2 outs, R3)**:
  - `25%` chance: Single → `1` run, stays in **State 2** (`Q_1[2,2] = 0.25`).
  - `75%` chance: Out → `0` runs, **Half Over!** (`a_0[2] = 0.75`).

Let's pack those numbers into our exact matrices:

$$Q_0 = \begin{bmatrix} 0 & 0.30 \\ 0 & 0 \end{bmatrix}, \quad Q_1 = \begin{bmatrix} 0.20 & 0.40 \\ 0 & 0.25 \end{bmatrix}, \quad Q = Q_0 + Q_1 = \begin{bmatrix} 0.20 & 0.70 \\ 0 & 0.25 \end{bmatrix}, \quad a_0 = \begin{bmatrix} 0.10 \\ 0.75 \end{bmatrix}, \quad a_1 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$

Immediate expected runs on one turn: $g_1 = 0.20(1) + 0.40(1) = 0.60$, $g_2 = 0.25(1) = 0.25$, so $g = \begin{bmatrix} 0.60 \\ 0.25 \end{bmatrix}$.

#### Step A — Exact Expected Remaining Runs: $(I - Q)m = g$
Why does $m = g + Q m$ hold? Because starting from State 1, your total expected runs $m_1$ equals your immediate expected runs ($0.60$) plus `20%` of $m_1$ (if you land back in State 1) plus `70%` of $m_2$ (if you move to State 2)! Rearranging gives $(I - Q)m = g$:

$$\begin{bmatrix} 0.80 & -0.70 \\ 0 & 0.75 \end{bmatrix} \begin{bmatrix} m_1 \\ m_2 \end{bmatrix} = \begin{bmatrix} 0.60 \\ 0.25 \end{bmatrix}$$
- Row 2: $0.75\,m_2 = 0.25 \implies m_2 = \mathbf{0.3333}$ expected remaining runs!
- Row 1: $0.80\,m_1 - 0.70(0.3333) = 0.60 \implies 0.80\,m_1 = 0.8333 \implies m_1 = \mathbf{1.0417}$ expected remaining runs!

#### Step B — Exact Probability of `0` Runs ($f_0$) and `1` Run ($f_1$): $(I - Q_0)f_k = a_k + \sum_{r=1}^{k} Q_r f_{k-r}$
Look at $I - Q_0 = \begin{bmatrix} 1 & -0.30 \\ 0 & 1 \end{bmatrix}$:
- **For $k = 0$ runs (`(I - Q_0) f_0 = a_0`):** How do you score `0` total runs? Either end immediately with 0 runs ($a_0$), OR score 0 runs and stay alive ($Q_0$) and then score 0 runs afterward ($f_0$):
  - Row 2: $f_0[2] = 0.75$ (75% chance of scoring 0 from State 2).
  - Row 1: $f_0[1] - 0.30(0.75) = 0.10 \implies f_0[1] = 0.10 + 0.225 = \mathbf{0.325}$ (32.5% chance of scoring 0 from State 1!).
- **For $k = 1$ run (`(I - Q_0) f_1 = a_1 + Q_1 f_0`):** First compute the right-hand side $Q_1 f_0 = \begin{bmatrix} 0.20(0.325) + 0.40(0.75) \\ 0.25(0.75) \end{bmatrix} = \begin{bmatrix} 0.365 \\ 0.1875 \end{bmatrix}$:
  - Row 2: $f_1[2] = \mathbf{0.1875}$ (18.75% chance of *exactly* 1 run from State 2).
  - Row 1: $f_1[1] - 0.30(0.1875) = 0.365 \implies f_1[1] = \mathbf{0.42125}$ (42.125% chance of *exactly* 1 run from State 1!).
- **And for $k = 2, 3, \dots, 20$:** You reuse the **exact same matrix $(I - Q_0)$** (factored **once** by `scipy.linalg.lu_factor`!), stepping $k = 0 \to 1 \to 2 \to \dots \to 20$ in microseconds!

### 8.2 Exact Tail Accounting & Walk-Off Score-Augmented States (`HalfInningContinuation`)
In real baseball (all 24 base-out states, emitting up to $r_{\max} = 4$ runs on a grand slam), our solver computes exact buckets $f_0, f_1, \dots, f_{20}$ and preserves the tiny $\ge 21$-run tail **without rounding or guessing a midpoint**:

$$p_{\text{tail}} = 1 - \sum_{k=0}^{20} f_k, \qquad \mu_{\text{tail}} = \mathbb{E}\big[R\cdot\mathbf{1}(R \ge 21)\big] = m - \sum_{k=0}^{20} k\,f_k$$

Because $m$ was solved *exactly* from $(I - Q)m = g$, $\sum_{k=0}^{20} k f_k + \mu_{\text{tail}} = m$ holds identically!

**Walk-Off Censoring:** In the bottom of the 9th (or extras), scoring the go-ahead run ends the half immediately—even with 0 or 1 out! So when `censor_walkoffs=True`, `HalfInningContinuation` expands each live node from `(outs, bases)` to **`(outs, bases, d)`**, marking any transition where `last_margin > 0` as **absorbing**. And to keep the underlying uncensored run kernel uncontaminated, `PreparedJointTransitionData` builds `continuation_counts` **strictly from complete, non-walk-off historical halves** (`third & ~censored`).

### 8.3 Stationary Full-Game Win Probability: Convolution & Infinite Extra Innings (`LeagueWinContinuation`)
To build an independent win-probability baseline that uses **zero machine learning**, `LeagueWinContinuation` combines uncensored half-inning run PMFs in two steps:

1. **Discrete Convolution (`np.convolve`) — Adding Independent Innings:**
   Suppose you roll two 3-sided dice (`0, 1, 2` runs) with probabilities `[0.7, 0.2, 0.1]` in Inning 8 and `[0.7, 0.2, 0.1]` in Inning 9. What is the probability of scoring a total of `2` runs across both innings?
   $$P(R_8 + R_9 = 2) = P(0,2) + P(1,1) + P(2,0) = (0.7)(0.1) + (0.2)(0.2) + (0.1)(0.7) = 0.18$$
   That exact sliding sum—$P(X + Y = s) = \sum_{x=0}^s P(X=x)\,P(Y=s-x)$—is called **discrete convolution** (`np.convolve`). Convolving all remaining regulation halves for Home and Away yields the exact probabilities that at the end of regulation Home has **won** (`won`) or the game is **tied** (`tied`), with tiny unresolved tail `unresolved`.
2. **Exact Infinite Extra-Inning Geometric Series:**
   In one complete extra inning (each half starting with the ghost runner on 2nd if `auto=True`), convolving `extra_top` vs `extra_bottom` gives three numbers: Home wins in this extra inning ($p$), still tied ($t$), or unresolved tail ($u$).
   - **Worked example:** Suppose $p = 0.35$, $t = 0.30$, $u = 0$. What is Home's win probability starting an extra inning?
     - Win in 10th: $0.35$
     - Tie 10th, win 11th: $(0.30)(0.35)$
     - Tie 10th & 11th, win 12th: $(0.30)^2(0.35)$, and so on forever!
     By the high-school geometric series sum $1 + t + t^2 + \dots = \frac{1}{1 - t}$:
     $$W_{\text{extra}} = \sum_{n=0}^{\infty} t^n\,p = \frac{p}{1 - t} = \frac{0.35}{1 - 0.30} = 0.500$$
   - With any tiny unresolved tail $u \ge 0$, `stationary_extra_value` sandwiches the true value rigorously between:
     $$W_{\text{extra}}^{\text{lower}} = \frac{p}{1 - t}, \qquad W_{\text{extra}}^{\text{upper}} = \frac{p + u}{1 - t}$$
   - Combining regulation and extras gives exact total bounds $[\text{won} + \text{tied}\cdot W_{\text{extra}}^{\text{lower}},\; \text{won} + \text{tied}\cdot W_{\text{extra}}^{\text{upper}} + \text{unresolved}]$, throwing an error if the gap ever exceeds `1e-6`!

### 8.4 Exact 12-Count Foul-Loop Solver (`policy/counts.py`)
What happens pitch-by-pitch inside a single plate appearance? There are **12 counts**: `(0,0), (0,1), (0,2), (1,0), ..., (3,2)`. From any count, a pitch produces one of 6 events: `(ball, called_strike, miss, foul, hbp, fair)`.
- **Why naive trees fail:** On `0-2`, `1-2`, `2-2`, or `3-2`, a **foul ball** transitions straight back to the **exact same count** (`q[i, i] += p_foul`). If `p_foul = 0.25`, a batter could foul off 1, 2, 3, or 20 pitches in a row (expected number of pitches on that count before exiting $= 1 + 0.25 + 0.25^2 + \dots = \frac{1}{1 - 0.25} = 1.333$!).
- Packing continuing transitions into a $12 \times 12$ matrix $Q$ (with `p_foul` sitting cleanly on the diagonal for all 2-strike counts!) and terminal transitions (`strikeout, walk, hbp, fair_contact`) into a $12 \times 4$ matrix $R$, the exact terminal probability matrix $A$ satisfies:
  $$A = R + Q\,A \quad\Longleftrightarrow\quad (I - Q)\,A = R \quad\Longrightarrow\quad A = (I - Q)^{-1} R$$
  Solving `np.linalg.solve(np.eye(12) - q, r)` sums every infinite foul loop analytically in a single microsecond!

---

## Chapter 9 — Stage 5: Exact Contact–Power Pricing, Strict Sacrifice & Neutral Schedules

Now we plug Stages 1–4 into `src/sabr_strategy/valuation/prices.py` and `neutral.py` to derive exact contact–power prices—and we will verify the math **by hand on two real Lawrence Butler situations**!

### 9.1 Exact Linear Mass-Transfer Proof (Reconciled to $1.1 \times 10^{-16}$)
Let $p = (p_1, \dots, p_{58})$ be the hitter's natural HOA probabilities and let $V_k$ be the conditional value of outcome class $k$ (whether $V$ is Tree WP, Stationary WP, $P(0)$, $P(1)$, $P(2+)$, expected half runs, or neutral offensive value).

Now define a **mass transfer** removing $dK$ from strikeout probability (class value $V_K$), $dH$ from home runs (class value $V_{HR}$), and $dB$ from walks (class value $V_{BB}$), and placing that exact removed mass into conditional non-HR contact mixtures with expected values $V_{C_K}$, $V_{C_H}$, and $V_{C_B}$. Because the probability vector still sums to 1 and every untouched class cancels identically when subtracting $V_{\text{HOA}}$ from $V_{\text{WCA}}$:

$$\Delta V_{\text{gross}} = \sum_{k=1}^{58} (p_k^{\text{WCA}} - p_k^{\text{HOA}})\,V_k = dK\,\underbrace{(V_{C_K} - V_K)}_{K_{\text{ben}}} \;-\; dH\,\underbrace{(V_{HR} - V_{C_H})}_{H_{\text{cost}}} \;-\; dB\,\underbrace{(V_{BB} - V_{C_B})}_{B_{\text{cost}}}$$

Setting $dB = 0$ and solving $\Delta V_{\text{gross}} > 0$ (when $K_{\text{ben}} > 0$) gives the exact **break-even K-per-HR price**:

$$r^* = \frac{V_{HR} - V_{C_H}}{V_{C_K} - V_K}$$

And under relative percentage shifts ($dK = \alpha p_K$, $dH = \beta p_{HR}$), clearing break-even requires $\frac{\alpha}{\beta} > r^* \cdot \frac{p_{HR}}{p_K}$.

### 9.2 Two Real Worked Calculator Examples (Lawrence Butler, `results/strategy-v7/event_prices.parquet`)

Let's plug the **exact saved numbers** from `results/strategy-v7/event_prices.parquet` into our equation for a **−4 pp K / −1 pp HR (`dK = 0.04, dH = 0.01`) ordinary-contact exchange** (full delivery, $dB = 0$, $c = 0$):

#### Worked Example 1 — Favorable Walk-Off Spot (`ATH202508260:087`: Tied Bottom 10th, 1 out, 2nd & 3rd, RHP)
- Baseline Butler rates: $p_K = 24.20\%$, $p_{HR} = 3.32\%$, $p_{BB} = 8.38\%$, baseline Tree WP = **`83.261%`**.
- Conditional Tree WP values of each outcome:
  - Strikeout: $V_K = \mathbf{0.690197}$ (`69.02%`)
  - Ordinary non-HR contact: $V_C = \mathbf{0.880745}$ (`88.07%`)
  - Home Run: $V_{HR} = \mathbf{1.000000}$ (`100.00%` — walk-off!)
  - Weak contact: $V_{\text{weak}} = \mathbf{0.861572}$ (`86.16%`)
- Marginal prices:
  - $K_{\text{ben}} = 0.880745 - 0.690197 = \mathbf{+0.190548}$
  - $H_{\text{cost}} = 1.000000 - 0.880745 = \mathbf{+0.119255}$
  - **Wait—look at Walk Cost ($B_{\text{cost}}$):** $B_{\text{cost}} = V_{BB} - V_C = \mathbf{-0.055056}$ (**negative!**). Why? Because with 2nd & 3rd and 1 out, a walk loads the bases *without scoring the winning run* (WP $\approx 82.6\%$), whereas putting the ball in play wins immediately far more often (`88.1%`)! So sacrificing a tiny bit of walk probability for contact actually *raises* WP in this specific state!
- Break-even price: $r^* = \frac{0.119255}{0.190548} = \mathbf{0.626\text{ K per HR}}$!
- Plugging in $dK = 0.04, dH = 0.01$:
  $$\Delta W = 0.04(0.190548) - 0.01(0.119255) = 0.0076219 - 0.0011926 = \mathbf{+0.0064293 = +0.643\text{ pp WP}}$$
- Check $P(\text{exactly 1 run})$ using saved coefficients ($K_{P1} = +0.461563$, $H_{P1} = -0.695407$ — notice $H_{P1}$ is *negative* because a home run with 2nd & 3rd scores **3 runs**, reducing $P(\text{exactly 1})$!):
  $$\Delta P(1) = 0.04(0.461563) - 0.01(-0.695407) = 0.018463 + 0.006954 = \mathbf{+0.025417 = +2.54\text{ pp}}$$
- Check Legacy Neutral Offensive Value ($K_{\text{nu}} = +0.289854$, $H_{\text{nu}} = +1.363751$):
  $$\Delta\text{Neutral} = 0.04(0.289854) - 0.01(1.363751) = 0.011594 - 0.013638 = \mathbf{-0.002043\text{ runs/turn} < 0}$$
- **All three strict sacrifice criteria pass!** (WP up `+0.643 pp`, $P(1)$ up `+2.54 pp`, neutral runs down `−0.00204`!)

#### Worked Example 2 — Negative Control (`671732:down_two_last_runner_third:R`: Down 2, Bottom 9th, 1 out, 3rd alone, RHP)
- Baseline Butler WP = **`14.286%`**.
- Conditional Tree WP values:
  - Strikeout: $V_K = \mathbf{0.073926}$ (`7.39%`)
  - Ordinary contact: $V_C = \mathbf{0.133150}$ (`13.32%` — barely better, because 1 run still leaves you losing by 1!)
  - Home Run: $V_{HR} = \mathbf{0.568198}$ (`56.82%` — a 2-run homer ties the game instantly!)
- Marginal prices: $K_{\text{ben}} = \mathbf{+0.059224}$, $H_{\text{cost}} = \mathbf{+0.435048}$ (**nearly 4× larger HR cost!**).
- Break-even price: $r^* = \frac{0.435048}{0.059224} = \mathbf{7.346\text{ K per HR}}$ (impossible to be a winning sacrifice!).
- Plugging in the **exact same** $dK = 0.04, dH = 0.01$:
  $$\Delta W = 0.04(0.059224) - 0.01(0.435048) = 0.002369 - 0.004350 = \mathbf{-0.001982 = -0.198\text{ pp WP (HURTS!)}}$$
  **Yet look at $\Delta P(1)$:**
  $$\Delta P(1) = 0.04(0.362014) - 0.01(-0.564049) = 0.014481 + 0.005640 = \mathbf{+0.020121 = +2.01\text{ pp}}$$
  **Huge takeaway:** Raising $P(\text{exactly 1 run})$ by `+2.01 pp` *loses* win probability (`−0.198 pp`) when you trail by 2! That is why you must evaluate the **entire run distribution** and WP—never optimize $P(1)$ blindly!

### 9.3 Strict Sacrifice Filtering & The Three 24-Cell Neutral Reference Schedules
Why did we filter strict sacrifice **before** maximizing WP (`strict_sacrifice_policy.parquet` vs `conditional_policy.parquet`)? Because in our 54-dose grid, one candidate dose is `−4 pp K / −0.25 pp HR` (a 16:1 ratio that makes neutral offensive value go *up*!). If you maximize WP first across all 54 doses, **1,166** actual 2025 turns clear `+0.30 pp WP`, **but only 2 of those 1,166 winners are genuine sacrifices**—1,164 picked unrealistic "free lunch" doses! Filtering strict sacrifice *before* ranking cleanly isolates the **157** genuine strict-sacrifice turns!

To make sure "neutral value went down" doesn't depend on one arbitrary weighting of baseball states, `valuation/neutral.py` computes **all three neutral reference schedules** across all **24 uncensored `(outs, bases)` cells** (using exact cell run value $\text{RV}(s, k) = \sum_b p_b (\text{runs}_b + E[\text{rem}(s'_b)] - E[\text{rem}(s)])$ and respecting structural zeros with zero silent renormalization):
1. **`legacy_event_weighted`:** Historical empirical event-specific state weights (`results/neutral_run_values.json`).
2. **`common_historical_24`:** Actual MLB 2015–2024 cell frequencies across all 24 cells (league ordinary cutoff **5.472 K/HR**, **442 / 720** open full-era windows).
3. **`common_uniform_24` (Stress):** Equal $1/24$ weight on every base-out state, heavily overweighting rare multi-runner states (league ordinary cutoff **3.769 K/HR**, **320 / 720** open windows).

Across all **6 neutral endpoints** (`{ordinary, ground} × {100%, 75/25, 75/10}` in `neutral_endpoints.csv`):
- **Strict sacrifice** requires $\max(\Delta\text{Neutral}) < -\varepsilon$ across all 6 endpoints under **both** `legacy` and `common_hist` (`144/144` strict 4/1 passes agree 100%!).
- **`general_offensive_improvement_hypothesis`** strictly requires $\min(\Delta\text{Neutral}) \ge -\varepsilon$ across all 6 endpoints under **both** `legacy` and `common_hist` (**0 / 648** rows!).
- The **179** positive-WP rows whose neutral sign flips across contact/delivery endpoints (174 mixed under legacy) or disagrees across references (5 Teoscar Hernandez vs. RHP rows) are classified cleanly as **`neutral_reference_or_contact_sensitive`**.

---

## Chapter 10 — Stage 6: Delivery Uncertainty, Continuous HiGHS LP & Same-Dose Combined Stress

### 10.1 Delivery Mixtures & Adverse Tipping Boundary (`policy/delivery.py`)
Suppose trying WCA has probability $p_d$ of delivering gross gain $g$, probability $p_0$ of changing nothing (`0`), and probability $p_a$ of an **adverse** outcome (losing the HR mass without cutting strikeouts, gross gain $a = -dH\cdot H_{\text{cost}} < 0$), with $p_d + p_0 + p_a = 1$ and attempt cost $c \ge 0$:

$$\mathbb{E}[\Delta W_{\text{net}}] = p_d\,g + p_a\,a - c = (1 - p_0 - p_a)\,g + p_a\,a - c$$

Setting $\mathbb{E}[\Delta W_{\text{net}}] = \tau$ and solving for the maximum tolerable adverse probability $p_a^*$:

$$(1 - p_0)g - p_a(g - a) - c = \tau \quad\Longrightarrow\quad p_a^* = \frac{(1 - p_0)\,g - c - \tau}{g - a}, \qquad p_a \in [0,\; 1 - p_0]$$

**Worked Example:** Using Butler's Aug 26 turn (`g = +0.006429`, `a = -0.001193`, hurdle `tau = 0.003`, `c = 0`), suppose `p_0 = 0.15` (15% null chance):
$$p_a^* = \frac{(0.85)(0.006429) - 0.003}{0.006429 - (-0.001193)} = \frac{0.002465}{0.007622} = \mathbf{32.3\%}$$
So as long as the adverse backfire rate stays below `32.3%` (with 15% null), expected WP clears `+0.30 pp`!

### 10.2 Continuous Linear Programming With SciPy HiGHS (`policy/continuous.py`)
Instead of checking only a handful of grid points, `policy/continuous.py` searches the **entire continuous dose rectangle** $k \in [1\text{ pp}, \min(4\text{ pp}, p_K)]$, $h \in [0.25\text{ pp}, \min(1\text{ pp}, p_{HR})]$ across all **12 endpoints** (`{ordinary, ground} × {tree, stationary} × {100%, 75/25, 75/10}`):

```text
  HR loss (h, pp)
   1.00 +-----------------------*  <-- (4, 1) grid corner
        |         /   FEASIBLE  |
        |        /   POLYGON    |  <-- Right of WP > +0.30 pp line
        |       /  (all 12      |      Above Neutral < 0 line
        |      /    endpoints   |      Inside donor box [1,4] x [0.25,1]
   0.25 +-----*-----------------+
       1.00  min_K             4.00   K drop (k, pp)
```

- **How maximizing the worst of 12 endpoints becomes a Linear Program (Minimax Trick):**
  You cannot directly type `max min(row_1, ..., row_12)` into a linear solver. Instead, introduce one extra continuous variable $z$ representing the worst-case gross WP across all 12 WP rows, and add the 12 linear constraints:
  $$C_{\text{WP}, j}\,\begin{bmatrix} k \\ h \end{bmatrix} - z \ge s_{\text{WP}, j} \quad (j = 1, \dots, 12)$$
  together with the 6 strict $P(1) > 0$ rows and 6 strict $\text{Neutral} < 0$ rows, then ask **HiGHS** (`scipy.optimize.linprog(..., method="highs")`) to **maximize $z$** (minimize $-z$)!
  Because $z$ must be $\le$ *every single one* of the 12 WP endpoints, maximizing $z$ pushes $z$ right up against the tightest (worst) endpoint!
- **Why solving gross $z$ first guarantees exact single-charged cost sweeps:** Because $z$ is computed **gross** (before subtracting attempt cost $c$), sweeping $c \in \{0, 0.05, 0.10\}$ pp simply checks `gross_max_worst_wp - c > threshold + EPS`—charging each cost **once**, never twice, and mathematically guaranteeing that survivor counts can only decrease or stay flat as cost rises (`4 → 4 → 2` on the 4/1 grid; `6 → 5 → 5` continuous)!
- **Independent Shortfall Radius (`independent_shortfall_limit_pct`):** At the `(4, 1)` corner, if the hitter's actual K reduction falls short by fraction $\delta$, how large can $\delta$ get before the tightest of the 24 constraints breaks? Computing the exact margin-to-positive-contribution ratio across all 24 rows reveals instantly that **Adolis Garcia (`TEX202506270:087`)** only tolerates a **`6.6%` shortfall** (`min K > 3.74 pp`, stationary WP binds first!), whereas **Lawrence Butler's** three turns tolerate **`11.8%` to `15.4%`** shortfalls (`min K > 2.81 / 3.16 / 3.39 pp`)!

### 10.3 Same-Dose Joint Extended Stress & Full `bb_loss` Config Coherence (`policy/stress.py`, `case_matrix.py`)
In `run_same_dose_joint_sensitivity(...)`, we take the **31 baseline conditional matchups** and **4 actual 2025 survivors** and reprice them directly under BOTH frozen and 2024 prior-only 3-family calibrated HOA, BOTH tree and stationary continuations, BOTH ordinary and ground contact, all 3 high-delivery mixtures, BOTH `unconditional` ($\text{opp}=1$) and `conditional_nonibb` ($\text{opp} = 1 - p_{\text{IBB}}$) denominators, and simultaneous `(weak_share=0.25, bb_loss=0.005, attempt_cost=0.0005)` stresses at exact doses `2_05` and `4_1`:

$$\Delta_{\text{gross}, M} = \text{opp}\cdot\Big[d\cdot k\,\big((1 - w)K_M + w\,K^{\text{weak}}_M\big) - (d + a)\cdot h\,H_M - d\cdot b\,B_M\Big], \qquad \Delta_{\text{net}, W} = \Delta_{\text{gross}, W} - c$$

- **Strict infeasible-null contract:** If `p_k < opp * k - EPS`, `p_hr < opp * h - EPS`, or `p_bb < opp * b - EPS` (as happens for Matt Olson `621566:tied_last_runner_second_third:R` under `calibrated / unconditional`, where `p_ibb = 89.6%` pushes unconditional `p_hr` below `0.5 pp`!), `feasible` is set to `False` and `min_wp`, `min_p1`, `max_nu` are masked strictly to **`NaN`** (never extrapolated!). Meanwhile under `conditional_nonibb`, `(1 - p_ibb) * h` *is* feasible (`0.104 × 0.01 = 0.00104 < p_hr`), so all 31/31 conditional non-IBB matchups price cleanly with zero spurious `NaN`s!
- **End-to-End `bb_loss` Configuration Coherence:** Even though our benchmark release sets `configs/actions.json::bb_loss = 0.0`, every single WP, run-distribution, state-map, neutral-schedule, and `Action.dose_id` path in `case_matrix.py` and `pipeline.py` incorporates configured `bb_loss` coherently. Verified by an automated end-to-end regression test (`bb_loss = 0.005, attempt_cost = 0.0005`) reconciling full distributions to **`1.73 × 10⁻¹⁷`** and reproducing **Jo Adell's** tied-last 1st & 3rd RHP counterexample (`+0.664698 pp` at `bb=0` → `+0.681994 pp` at `bb=0.005`, because replacing a non-scoring walk with contact adds WP when 3rd base is occupied!).

---

## Chapter 11 — Stage 7: Measuring Swing Adjustability in Statcast (B-Splines, Overlap Weighting & Empirical Bayes)

Even when the 9th-inning math strongly favors trading power for contact, we still need to know **which of the 27 sluggers have actually demonstrated the physical ability to shorten and flatten their swings**. This chapter unpacks every line of `src/sabr_strategy/mechanics/estimate.py`, run across **1,424,426 regular-season pitches** (`679,286` context-valid swings across `786` MLB players in 2024–2025).

### 11.1 What Statcast Bat-Tracking Measures & Coordinate Normalization
High-speed Hawk-Eye cameras track three swing variables on every tracked swing:
- **`bat_speed` (mph):** Speed of the barrel's sweet spot at contact.
- **`swing_length` (feet):** Total 3D distance the barrel travels from swing launch to impact (shorter swings are quicker and more controllable).
- **`attack_angle` (degrees):** Vertical tilt of the bat's path through the hitting zone (positive = uppercut lofting for home runs; smaller/flatter = more level line/ground path).

Before comparing pitches across different batters, `features()` normalizes horizontal and vertical location:

$$\text{relative\_x} = \text{plate\_x} \times \begin{cases} -1 & \text{if left-handed batter} \\ +1 & \text{if right-handed batter} \end{cases}, \qquad \text{relative\_z} = \frac{\text{plate\_z} - \text{sz\_bot}}{\text{sz\_top} - \text{sz\_bot}}$$

Now `relative_x < 0` always means **inside** and `relative_x > 0` always means **outside**, regardless of batter handedness, and `relative_z ∈ [0, 1]` spans from the exact bottom (`0`) to exact top (`1`) of that specific player's strike zone!

### 11.2 Why Raw Two-Strike Comparisons Lie (Confounding Explained With Numbers)
Suppose we label two-strike swings as $A = 1$ and early-count (0–1 strike) swings as $A = 0$. Why can't we just subtract a hitter's average two-strike swing length from their average early-count swing length?

**Concrete Confounding Toy Example:**
Suppose a hitter takes the **exact same swing** regardless of count, *except* that inside fastballs require a `7.0 ft` swing while outside sliders require a `7.8 ft` reach:
- On `0-0` counts ($A=0$), `80%` of swings are on inside fastballs and `20%` on outside sliders → raw average = $0.8(7.0) + 0.2(7.8) = \mathbf{7.16\text{ ft}}$.
- On `0-2` counts ($A=1$), pitchers throw `20%` inside fastballs and `80%` outside sliders → raw average = $0.2(7.0) + 0.8(7.8) = \mathbf{7.64\text{ ft}}$.
- Naive difference = **`+0.48 ft` longer**—even though the hitter made **zero** mechanical change! That illusion caused by pitch mix differing across counts is called **confounding**.

### 11.3 Three De-Confounding Estimators — Especially Cross-Fitted B-Spline Overlap Weighting
To compare two-strike vs. early-count swings on **identical pitches**—controlling for `relative_x`, `relative_z`, `release_speed`, horizontal movement `pfx_x`, vertical movement `pfx_z`, `balls`, `pitch_family`, `stand`, `p_throws`, and `batter`—we compute three estimators side-by-side:
1. **Exact Stratification (`exact`):** Bins all 9 pitch/count variables (using 2024-only quantile edges for speed/movement) and matches strictly inside identical cells ($\ge 2$ tracked swings in both groups).
2. **Coarse Matching (`coarse`):** Matches on 6 core variables (`balls, pitch_family, x_bin, z_bin, stand, p_throws`).
3. **Cross-Fitted B-Spline Propensity Overlap Weighting (`overlap` — Primary Estimator):**
   - **Step A — What is a B-Spline (`SplineTransformer(n_knots=4, degree=2)`)?**
     A plain straight line assumes that moving a pitch 6 inches up always shifts two-strike probability by the exact same amount whether the pitch is at the knees or above the head. Obviously false! A **degree-2 B-spline with 4 knots** splits each numeric variable into smooth overlapping quadratic hills stitched seamlessly at 4 anchor points ("knots"), letting logistic regression bend smoothly around strike-zone edges without memorizing noisy jagged spikes!
   - **Step B — Cross-Fitted Propensity Score $e(X) = P(A = 1 \mid X)$:**
     We fit an L2-regularized logistic model (`C = 1.0`, `solver = "lbfgs"`, `max_iter = 600`, enforcing convergence on every fold!) predicting the probability that a pitch with context $X$ occurred on 2 strikes.
     - On **2024 (`340,277` swings)**, we split games into **3 disjoint game folds** (`fold_iterations = [119, 140, 133]`). Every swing's propensity score $e(X_i)$ comes from a model that **never saw its game**.
     - On **2025 (`339,009` swings)**, we apply the propensity model fitted strictly on 2024 (`full_fit_iterations = 117`).
   - **Step C — Why Overlap Weights Crush Standard Inverse-Probability Weights (IPW):**
     Standard IPW weights two-strike swings by $1/e(X_i)$ and early-count swings by $1/(1-e(X_i))$. Look what happens when a freak pitch has $e(X_i) = 0.01$ (happens 99% on early counts, 1% on 2 strikes):
     - **IPW weight:** $1 / 0.01 = \mathbf{100.0}$! One single freak swing gets **100×** more voting power than a normal swing, blowing up variance!
     - **Overlap Weighting (Li, Morgan & Zaslavsky 2018):**
       $$w_i = \begin{cases} 1 - e(X_i) & \text{if } A_i = 1 \text{ (two strikes)} \\ e(X_i) & \text{if } A_i = 0 \text{ (early count)} \end{cases}$$
       For that same freak pitch ($e(X_i) = 0.01$), its weight is **`0.01`** instead of `100`! Every weight stays smoothly bounded in $[0, 1]$, focusing automatically on the **overlap population** of pitches thrown in *both* counts—and under logistic propensity scores, overlap weights mathematically guarantee **exact mean covariate balance**!

### 11.4 Support Gates & Deriving the Game-Cluster Influence Standard Error
For each hitter and window (`full_year`, `first_half`, `second_half`), we require **all four descriptive support gates**:
1. **Kish Effective Sample Size:** $\text{ESS}_a = \frac{(\sum w_i)^2}{\sum w_i^2} \ge 30$ in both groups. *(Check why this formula works: if 100 swings all have equal weight $w_i = 1$, $\text{ESS} = 100^2 / 100 = 100$; if 1 swing has weight 99 and 99 swings have weight 0.01, $\text{ESS} \approx 1.02$!)*
2. **Tracked Coverage:** $\ge 30\%$ of context-valid swings carry positive weights in both groups.
3. **Independent Games:** $\ge 10$ distinct games.
4. **Covariate Balance:** Maximum absolute Standardized Mean Difference $|\text{SMD}| \le 0.25$ across all 5 numeric pitch variables (plus weighted Kolmogorov–Smirnov CDF gap audited in `distribution_balance_json`).

**Where Does the Game-Cluster Influence Formula in `contrast()` Come From?**
Our weighted mean for group $a \in \{0, 1\}$ is a **ratio** of two sums: $\bar{y}_a = \frac{N_a}{D_a} = \frac{\sum_{i: A_i = a} w_i y_i}{\sum_{i: A_i = a} w_i}$. How much does adding or nudging observation $i$ wiggle $\bar{y}_a$? By the calculus **quotient rule** (first-order Taylor linearization around true $N_a, D_a$):

$$\Delta\!\left(\frac{N_a}{D_a}\right) \approx \frac{\Delta N_a}{D_a} - \frac{N_a}{D_a^2}\Delta D_a = \frac{\Delta N_a - \bar{y}_a\,\Delta D_a}{D_a} = \frac{w_i\,(y_i - \bar{y}_a)}{\sum_{j: A_j = a} w_j}$$

Therefore, for the difference $\hat{\delta} = \bar{y}_1 - \bar{y}_0$, observation $i$'s **influence function** is:

$$\psi_i = \begin{cases} +\dfrac{w_i\,(y_i - \bar{y}_1)}{\sum_{j: A_j = 1} w_j} & (A_i = 1) \\[10pt] -\dfrac{w_i\,(y_i - \bar{y}_0)}{\sum_{j: A_j = 0} w_j} & (A_i = 0) \end{cases}$$

Because swings inside the **same baseball game** are correlated (same umpire, weather, and pitcher!), we sum $\psi_i$ inside each distinct game $g = 1, \dots, G$ to form one independent game score $u_g = \sum_{i \in g} \psi_i$, giving the **game-clustered sandwich standard error**:

$$\widehat{\text{SE}}(\hat{\delta}) = \sqrt{\frac{G}{G - 1}\sum_{g=1}^{G} u_g^2}$$

### 11.5 Normal–Normal Empirical Bayes Transfer — Worked Real Calculation for Oneil Cruz!
To test whether 2024 swing adjustments really predict 2025 adjustments, we fit a **Normal–Normal Empirical Bayes** model strictly on 2024 league hitters ($\text{ESS} \ge 30$):

$$\hat{\mu} = \frac{\sum_j \hat{\delta}_{j,2024} / s_{j,2024}^2}{\sum_j 1 / s_{j,2024}^2}, \qquad \hat{\tau}^2 = \max\!\left(0,\;\frac{1}{J}\sum_{j=1}^{J}\Big[(\hat{\delta}_{j,2024} - \hat{\mu})^2 - s_{j,2024}^2\Big]\right)$$

$$B_j = \frac{\hat{\tau}^2}{\hat{\tau}^2 + s_{j,2024}^2}, \qquad \hat{\delta}^{\text{EB}}_{j,2025} = \hat{\mu} + B_j\,(\hat{\delta}_{j,2024} - \hat{\mu}), \qquad \text{Var}_{\text{pred}, j} = s_{j,2025}^2 + \hat{\tau}^2(1 - B_j)$$

**Real Worked Example — Predicting Oneil Cruz's 2025 `swing_length` Shift From 2024:**
Pulling the exact saved numbers from `results/strategy-v7/mechanics_transfer.csv` and `player_adjustability.csv`:
- 2024 League Prior Mean: $\hat{\mu} = \mathbf{-0.1254\text{ ft}}$ (average MLB hitter shortens swing by ~1.5 inches with 2 strikes).
- 2024 League Between-Player True Variance: $\hat{\tau}^2 = \mathbf{0.020764\text{ ft}^2}$ ($\hat{\tau} \approx 0.144\text{ ft}$).
- Oneil Cruz's 2024 Overlap Estimate: $\hat{\delta}_{\text{Cruz}, 2024} = \mathbf{-0.4896\text{ ft}}$, with game-cluster SE $s_{\text{Cruz}, 2024} = \mathbf{0.0789\text{ ft}}$ ($s^2 = 0.006225$).
- **Shrinkage Weight ($B_{\text{Cruz}}$):**
  $$B_{\text{Cruz}} = \frac{0.020764}{0.020764 + 0.006225} = \frac{0.020764}{0.026989} = \mathbf{0.7694}$$
  Because Cruz had high effective sample size (`min_ess = 315.4`, `max_smd = 0.186`), Empirical Bayes puts **76.9%** weight on Cruz's own 2024 shift and pulls it **23.1%** back toward the league average!
- **Three Competing 2025 Forecasts vs. What Oneil Cruz ACTUALLY Did in 2025 (`-0.3780 ft`):**
  1. **Pooled League Mean:** `-0.1254 ft` → error = **0.2526 ft** (way too timid!)
  2. **Unpooled Personal 2024:** `-0.4896 ft` → error = **0.1116 ft** (overfit to 2024!)
  3. **Empirical Bayes Partially Pooled:** $-0.1254 + 0.7694(-0.4896 - (-0.1254)) = \mathbf{-0.4056\text{ ft}}$ → error = **just 0.0276 ft (a third of an inch!!)**

Across all 27 cohort hitters, Empirical Bayes cuts 2025 prediction MSE relative to a pooled league mean by **−59.9%** (`bat_speed`), **−51.6%** (`swing_length`), and **−26.5%** (`attack_angle`), beating raw unpooled 2024 predictions too (`−16.6%`, `−21.2%`, `−11.3%`)!

---

## Chapter 12 — Stage 8: Paired Game-Block Bootstrap & Randomized Practice Trials

### 12.1 200-Draw Paired Full-Pipeline Game-Block Bootstrap (`bootstrap.py`)
How much sampling uncertainty sits inside our frozen probability models (`model.joblib`)?
- **Why game blocks?** Turns inside the same baseball game share pitchers, ballparks, umpires, and score trajectories. Resampling individual turns pretends 75 turns in the same game are independent! Resampling **whole games** with replacement within each calendar year (`2015–2024`, `SeedSequence(20261217)`, `200` draws, `0` failed draws) preserves within-game correlation completely.
- **Why paired refitting?** In draw $d \in \{1, \dots, 200\}$, the **exact same game weights** jointly refit: (1) Dirichlet–Multinomial prior $\alpha$ and hitter/context counts, (2) past-only pitcher quality history, (3) joint play transitions + uncensored half-inning continuations, and (4) the monotone `HistGradientBoostingClassifier` win model (expanding integer game multiplicities into repeated rows via `np.repeat` so histogram quantile bins and `min_samples_leaf=500` behave identically to a genuine resampled dataset!).
- **Strict Scope Boundary:** Those 200 draws (`results/uncertainty_draws.parquet`, `378,000` rows) cover **strictly the archived 378 standardized queries at the fixed `−2/−0.5 pp` ordinary-contact dose** (`144/378` clear `+0.30 pp` point-wise; `55/378` have paired lower bounds clearing `+0.30 pp`). Expanded 270 queries, `−4/−1 pp` doses, and combined stresses are explicitly tagged as point sensitivities.

### 12.2 Blocked Randomized Practice Pilot: Per-Protocol Bias & Frisch–Waugh–Lovell (`evaluation/practice.py`)
Because observational MLB data cannot measure voluntary coaching delivery (Chapter 15), `evaluation/practice.py` designs a controlled hitting-lab experiment.

#### Why Intention-to-Treat (ITT) Is Non-Negotiable (A 4-Line Counterexample!)
Suppose a team tests a completely **useless** coaching cue whose true effect on fair contact is **0.0%**—every hitter actually makes fair contact `60%` of the time on good-focus pitches and `40%` of the time on tired/distracted pitches (overall `50%`).
- In the **Control group (usual swing)**, we analyze all pitches → **`50%` fair contact**.
- In the **Treatment group (assigned cue)**, suppose hitters **remember to follow the cue only on good-focus pitches** (`60%` fair contact) and **forget the cue on tired pitches** (`40%`).
- If a sloppy analyst throws out non-compliers ("per-protocol analysis"), they compute **`60%` vs `50%` = fake `+10 pp` miracle effect** for a cue that literally did **zero**!
- Keeping **every assigned pitch** (Intention-to-Treat) compares `50%` vs `50%` = **`0.0 pp` unbiased truth**! That is why `evaluation/practice.py::analyze` refuses to drop missing outcomes or filter by compliance!

#### Worked 4-Pitch Toy Example of Frisch–Waugh–Lovell (FWL) Block Residualization
In `assign()`, pitches are randomized 50/50 inside tightly matched blocks of `(player, session, count, pitch_design)`. How does `analyze()` estimate the exact block-fixed-effects treatment slope $\hat{\beta}_{\text{ITT}}$ without inverting huge dummy-variable matrices? By the **Frisch–Waugh–Lovell Theorem**: subtract each block's own average from treatment $x_i$ and outcome $y_i$, then run simple 1-variable regression through the origin!

Watch it work on 2 blocks (Block 1: elite contact hitter; Block 2: high-K hitter):
- **Block 1:** Pitch A ($x=1, y=1$), Pitch B ($x=0, y=0.6$) → block means $\bar{x}_1 = 0.5$, $\bar{y}_1 = 0.8$.
  - Residuals: $\tilde{x} = (+0.5, -0.5)$, $\tilde{y} = (+0.2, -0.2)$.
- **Block 2:** Pitch C ($x=1, y=0.4$), Pitch D ($x=0, y=0.2$) → block means $\bar{x}_2 = 0.5$, $\bar{y}_2 = 0.3$.
  - Residuals: $\tilde{x} = (+0.5, -0.5)$, $\tilde{y} = (+0.1, -0.1)$.
- **FWL Slope:**
  $$\hat{\beta}_{\text{ITT}} = \frac{\sum_i \tilde{x}_i \tilde{y}_i}{\sum_i \tilde{x}_i^2} = \frac{(0.5)(0.2) + (-0.5)(-0.2) + (0.5)(0.1) + (-0.5)(-0.1)}{0.25 + 0.25 + 0.25 + 0.25} = \frac{0.30}{1.00} = \mathbf{+0.30}$$
  Notice that Block 1's effect was `+0.40` (`1.0 - 0.6`), Block 2's effect was `+0.20` (`0.4 - 0.2`), and their exact average is **`+0.30`**—completely wiping out the massive baseline skill gap between Block 1 (`0.8`) and Block 2 (`0.3`)!
- Summing score products $\tilde{x}_i(\tilde{y}_i - \hat{\beta}\tilde{x}_i)$ by independent `(player, session)` cluster $c = 1, \dots, C$ yields the exact session-cluster SE and Student-$t$ 95% CI ($\hat{\beta} \pm t_{0.975, C-1}\,\widehat{\text{SE}}_{\text{cluster}}$).
- **Power Simulation (`practice_power.csv`):** At 200 Monte Carlo replicates across 6 players (40 pitches/session, 75% adherence), detecting a +4 pp delivered per-pitch fair-contact shift takes ~**32 sessions per player (7,680 pitches)** for **80.5% power** (MC SE 0.028; 27.5% power at +2 pp). Live team pilots should assign **complete plate appearances** (not isolated pitches) and run $\ge 2,000$ power replicates to measure joint K, HR, BB, and contact shifts directly.

---

## Chapter 13 — Complete Walkthrough of All Empirical Findings (`strategy-v7`)

Everything below is verified directly against `results/strategy-v7/` (with `results/strategy-v6/` preserved untouched as the prior release fixture).

### 13.1 Historical League Break-Even Prices (1.55M Turns, 2015–2024)
With **1 out and runner on 3rd alone**, break-even K saved per HR sacrificed varies by **>13×**:
- **Bottom 9th, tied:** **0.51** ordinary (`0.48–0.54` 90% CI) · `0.44` fly ball · `0.71` ground ball.
- **Top 9th, tied:** **0.85** ordinary (`0.81–0.89`) · `0.81` fly · `1.08` ground.
- **Top 3rd, tied:** **1.92** ordinary (`1.80–2.05`) · `2.24` fly · `2.24` ground.
- **Bottom 9th, down 1:** **1.97** ordinary (`1.87–2.08`) · `2.10` fly · `2.33` ground.
- **Bottom 9th, down 2:** **6.68** ordinary (`5.83–7.82`) · `17.88` fly · `6.85` ground (**no strict sacrifice window**, above the `5.47` historical neutral cutoff).
- **Double-Play Penalty (Tied B9, 1st & 3rd, 1 out):** `0.50` fly ball vs. `0.69` ordinary vs. **`1.23` ground ball** (nearly double!).

### 13.2 Complete 12-Family Standardized Game-State Map (`state_decision_map.csv`)
Across all **648 standardized matchups** (`27 hitters × L/R × 12 state families`), **321 / 648** clear strict zero break-even (`> 1e-12`) at both proportional doses (`−2/−0.5` and `−4/−1 pp`). Applying the pragmatic `+0.30 pp` decision screen yields **8 / 648** at `−2/−0.5 pp` (`2` repeaters) and **144 / 648** at `−4/−1 pp` (`31` repeaters, `15` combined stress):

| Standardized State Family (54 Matchups Each) | Set | Med WP `−2/−0.5` full (pp) | Strict `−4/−1` all-12 / 54 | Repeaters `−4/−1` / 12 | Combined Stress / 12 | 2025 Comparable Starts (L+R) | Decision Category |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Tied B9, 2nd & 3rd, 1 out | Expanded | **+0.389** | 35 | 7 | **2** | 3 | Primary WCA window |
| Tied B9, 3rd only, 1 out | Archived | **+0.356** | 22 | 4 | **1** | 5 | Primary WCA window |
| Tied B9, 1st & 3rd, 1 out | Archived | **+0.321** | 48 | 12 | **11** | 5 | Primary WCA window |
| Tied T9, 3rd only, 1 out | Expanded | **+0.285** | 21 | 4 | **0** | 0 | Primary WCA window |
| **Down 1 B9, 1st & 3rd, 1 out** | Expanded | **+0.176** | **18** | **4** | **1** | 2 | **Borderline / DP-sensitive exception** |
| Tied T10, 3rd only, 1 out *(auto runner)* | Archived | +0.202 | 0 | 0 | 0 | 6 | Below hurdle *(tree 38 vs stat 0!)* — HOA |
| Down 1 B9, 3rd only, 1 out | Expanded | +0.198 | 0 | 0 | 0 | 2 | Below hurdle — HOA |
| Tied B9, 3rd only, 2 outs | Archived | +0.079 | 0 | 0 | 0 | 3 | Below hurdle — HOA |
| Early control (T3, 3rd, 1 out) | Archived | +0.057 | 0 | 0 | 0 | 20 | Below hurdle — HOA |
| Tied B9, 2nd only, 1 out | Expanded | +0.025 | 0 | 0 | 0 | 6 | Below hurdle — HOA |
| Down 2 B9, 3rd only, 1 out | Archived | **−0.112** | 0 | 0 | 0 | 0 | Negative value — HOA |
| Tied B9, bases empty, 1 out | Archived | **−0.182** | 0 | 0 | 0 | 15 | Negative value — HOA |

*(Sum of hand-specific comparable 2025 starts = **67**. Mutually exclusive conditional classifications across all 648 rows: **31** `consider_wca_conditional`, **136** `practice_test_candidate`, **179** `neutral_reference_or_contact_sensitive`, **194** `small_or_assumption_dependent_benefit`, **108** `maintain_hoa_for_studied_trade`, **0** `general_offensive_improvement_hypothesis`, **0** `insufficient_support`.)*

### 13.3 Complete 27-Hitter Conditional Roster (`player_decision_summary.csv`)
Operational certification stays on **HOA** for all 27 players pending controlled practice assignment; conditional case tiers rank every hitter transparently:

| # | Hitter | Case Tier | Mechanical Grade | `4/1` Base (/24) | Comb. Stress | `2/0.5` (/24) | 2025 Act. (Base/Comb) | 2024 Len / Ang Δ | 2025 Len Δ |
| --: | --- | --- | --- | ---: | ---: | ---: | :---: | :---: | ---: |
| 1 | **Oneil Cruz** | Priority conditional | Repeated + 2025 conf. | 7 | **3** | **1** | 0 / 0 | −0.49 ft / −4.2° | −0.38 ft |
| 2 | **Lawrence Butler** | Priority conditional | Repeated + 2025 conf. | 6 | **3** | 0 | **3 / 1** | −0.24 ft / −2.8° | −0.23 ft |
| 3 | **Matt Olson** | Priority conditional | Repeated + 2025 conf. | 6 | **1** | 0 | 0 / 0 | −0.22 ft / −3.7° | −0.31 ft |
| 4 | **Adolis Garcia** | Priority conditional | Repeated + 2025 conf. | 4 | **2** | **1** | **1 / 0** | −0.32 ft / −2.2° | −0.23 ft |
| 5 | **Teoscar Hernandez** | Priority conditional | Repeated + 2025 conf. | 2 | **2** | 0 | 0 / 0 | −0.25 ft / −2.6° | −0.17 ft |
| 6 | **Ryan McMahon** | Provisional cond. | Repeated, weak 2025 | 6 | **4** | 0 | 0 / 0 | −0.28 ft / −4.1° | −0.05 ft |
| 7 | Pete Alonso | Practice candidate | 2024 full-year only | 7 | — | 0 | 0 / 0 | −0.15 ft / −2.1° | −0.06 ft |
| 8 | Willy Adames | Practice candidate | 2024 full-year only | 7 | — | 0 | 0 / 0 | −0.20 ft / −2.7° | −0.08 ft |
| 9 | Ian Happ | Practice candidate | 2024 full-year only | 5 | — | 0 | 0 / 0 | −0.15 ft / −2.5° | −0.12 ft |
| 10 | Randy Arozarena | Practice candidate | 2024 full-year only | 4 | — | 0 | 0 / 0 | −0.28 ft / −1.0° | −0.23 ft |
| 11 | Brent Rooker | Practice candidate | 2024 full-year only | 3 | — | 0 | 0 / 0 | −0.15 ft / −1.7° | −0.30 ft |
| 12 | Marcell Ozuna | Practice candidate | 2024 full-year only | 2 | — | 0 | 0 / 0 | −0.50 ft / −4.8° | −0.44 ft |
| 13 | Pete Crow-Armstrong | Needs adjustability | No supported shift | 9 | — | 0 | 0 / 0 | **+0.21 ft / +0.2°** | +0.01 ft |
| 14 | Kyle Schwarber | Needs adjustability | No supported shift | 8 | — | 0 | 0 / 0 | **+0.07 ft / −0.4°** | −0.03 ft |
| 15 | James Wood | Needs adjustability | No supported shift | 7 | — | 1 | 0 / 0 | −0.18 ft / −2.8° | −0.08 ft |
| 16 | Jazz Chisholm Jr. | Needs adjustability | No supported shift | 7 | — | 1 | 0 / 0 | −0.11 ft / −2.5° | −0.21 ft |
| 17 | Shea Langeliers | Needs adjustability | No supported shift | 7 | — | 0 | 0 / 0 | −0.15 ft / −1.7° | −0.29 ft |
| 18 | Spencer Torkelson | Needs adjustability | No supported shift | 7 | — | 0 | 0 / 0 | −0.05 ft / −0.8° | −0.11 ft |
| 19 | Christian Walker | Needs adjustability | No supported shift | 6 | — | 1 | 0 / 0 | −0.04 ft / −2.3° | −0.10 ft |
| 20 | Riley Greene | Needs adjustability | No supported shift | 6 | — | 1 | 0 / 0 | −0.11 ft / −1.8° | −0.07 ft |
| 21 | Michael Busch | Needs adjustability | No supported shift | 6 | — | 0 | 0 / 0 | −0.10 ft / −2.4° | −0.07 ft |
| 22 | Rafael Devers | Needs adjustability | No supported shift | 6 | — | 0 | 0 / 0 | −0.34 ft / −2.7° | −0.26 ft |
| 23 | Eugenio Suarez | Needs adjustability | No supported shift | 4 | — | 2 | 0 / 0 | −0.11 ft / −0.9° | −0.04 ft |
| 24 | Elly De La Cruz | Needs adjustability | No supported shift | 3 | — | 0 | 0 / 0 | −0.13 ft / −2.8° | −0.20 ft |
| 25 | Jo Adell | Needs adjustability | No supported shift | 3 | — | 0 | 0 / 0 | −0.30 ft / −2.0° | −0.47 ft |
| 26 | Taylor Ward | Needs adjustability | No supported shift | 3 | — | 0 | 0 / 0 | +0.06 ft / −0.5° | −0.07 ft |
| 27 | Zach Neto | Needs adjustability | No supported shift | 3 | — | 0 | 0 / 0 | −0.11 ft / −3.0° | −0.16 ft |

### 13.4 Actual 2025 Priority Turns, Same-Dose Combined Stress & Low-Dose Practice Targets
- **Actual 2025 funnel (`17,204` turns):** `586` starts with 1 out & R3 → `67` hand-specific comparable template starts → `15` tied bottom 9th+ R3 (`6` pitchless IBBs!) → `157` strict sacrifice turns (full delivery) → `38` among repeaters → `16` ordinary+ground → `12` tree+stationary → **`4`** surviving both 75% delivery mixtures (all at `−4/−1 pp`, implying `14.3%–16.5%` relative K cuts and `22.7%–31.1%` relative HR cuts):
  1. **Lawrence Butler `TBA202506300:068` (Tied T9, 1st & 3rd, 1 out):** Base `+0.394 pp`, min K `>3.39 pp` (`15.4%` shortfall tol.), **sole actual combined-stress survivor at `+0.348 pp`**!
  2. **Lawrence Butler `ATH202509100:079`:** Base `+0.418 pp`, min K `>3.16 pp` (`11.8%` tol.), combined `+0.292 pp` (just under `+0.30 pp`).
  3. **Lawrence Butler `ATH202508260:087`:** Base `+0.470 pp`, min K `>2.81 pp` (`15.0%` tol.), combined `+0.224 pp` (diluted by calibrated `p_ibb = 40.8%`!).
  4. **Adolis Garcia `TEX202506270:087`:** Base `+0.352 pp`, min K **`>3.74 pp`** (`6.6%` tol. — extremely fragile!), fails even `0.5 pp BB + 0.05 pp cost` (`+0.279 pp`), combined `+0.203 pp`.
- **Two Lowest-Dose (`−2/−0.5 pp`) Practice Targets:**
  - **Oneil Cruz vs. RHP** (tied B9, 1st & 3rd, 1 out): `7.9%` rel. K cut / `14.0%` rel. HR cut; `+0.303 pp` base (continuous min K `1.93 pp`), `+0.234 pp` under calibrated non-IBB, `+0.181 pp` all combined (positive throughout!).
  - **Adolis Garcia vs. RHP** (tied B9, 2nd & 3rd, 1 out): `8.8%` rel. K cut / `11.7%` rel. HR cut; `+0.316 pp` base (continuous min K `1.89 pp`), `+0.159 pp` calibrated non-IBB, `+0.110 pp` all combined.
- **Same-Dose `4/1` Stress Progression:** `31` base → `24` (+25% weak) → `25` (+0.5 pp BB & 0.05 pp cost) → `22` (weak+BB+cost) → `30` (cal. uncond; Matt Olson 2nd&3rd RHP infeasible → `NaN`) → `27` (cal. non-IBB) → `20` (cal. non-IBB+weak) → `21` (cal. non-IBB+BB+cost) → **`15`** all combined (`Cruz 3, Butler 3, Olson 1, Garcia 2, Hernandez 2, McMahon 4 [provisional]`).

---

## Chapter 14 — How Everything Was Built (Complete Coding & Engineering Walkthrough)

This chapter explains the actual **software engineering** behind the repository—how the files fit together, why specific tools were chosen, and what happens under the hood when you type a command.

### 14.1 Packaging, Dependencies & Command-Line Entry Points
- **`pyproject.toml` & `requirements.lock`:** `pyproject.toml` declares our installable Python 3.14 package (`sabr-hitter-strategy`, `src/` layout so tests always import the real installed package rather than accidental loose files) and registers the CLI command `sabr-strategy = "sabr_strategy.cli:main"`. `requirements.lock` pins **exact** versions of all 22 dependency packages (`numpy==2.4.2`, `pandas==3.0.1`, `pyarrow==23.0.1`, `scipy==1.17.1`, `scikit-learn==1.8.0`, `joblib==1.5.3`, `matplotlib==3.10.8`, etc.) so running the code on macOS or Ubuntu Linux produces reproducible results!
- **`Makefile` (One-Word Automation):** Wraps every common developer command:
  - `make lint` → runs `ruff check` and `ruff format --check` across `src scripts tests`.
  - `make test` → runs all **130** tests via `python -m unittest discover -s tests -v`.
  - `make reproduce-small` → runs `sabr_strategy.example` (quick synthetic demonstration of delivery boundary + 12-count foul-loop absorption).
  - `make results RUN_ID=local-01` → executes the full immutable conditional analysis pipeline (`cli.py` → `analysis.py::run_analysis`).
  - `make report RUN_ID=strategy-v7` → renders all 7 figures, tables, HTML report, and offline `explorer.html` into isolated `work/reports/strategy-v7/`.
  - `make check` → runs both `validate --run-id strategy-v7` and `sabr_strategy check` (**787** automated checks!).

### 14.2 Tracing One Full Run (`python -m sabr_strategy run --run-id strategy-v7`)
When you launch `run_analysis(root, "strategy-v7")` (`src/sabr_strategy/analysis.py`), here is the exact sequence:
1. **`staged_run(root, run_id)` (`artifacts.py`):** Refuses to overwrite an existing `results/strategy-v7/` directory (`FileExistsError`!). Computes SHA-256 hashes of every file in `configs/`, every scientific `.py` module in `src/`, all frozen inputs (`model.joblib`, `decisions_2025.parquet`, `queries.parquet`, `mechanics_league.parquet`, `results/case/*.csv`), and `requirements.lock`. Creates a hidden temporary staging folder `results/.staging-*`.
2. **`build_mechanics(root, out)` (`mechanics/estimate.py`):** Loads `data/processed/mechanics_league.parquet` (1.42M rows), fits the 3-fold game-grouped B-spline logistic propensity model on 2024 (`340,277` swings) and predicts 2025 (`339,009` swings), runs overlap/coarse/exact estimators + game-cluster SEs + Empirical Bayes transfer, and writes `mechanics_estimates.csv`, `pathway_support.csv`, `mechanics_transfer.csv`, `mechanics_profiles.csv`, `tracking_by_outcome.csv`, and `mechanics_summary.json`.
3. **`build_policy(root, out)` (`policy/pipeline.py`):**
   - Loads `results/model.joblib`, prices all **17,204 actual turns + 648 standardized queries × 3 contact laws = 53,556 rows** (`event_prices.parquet`, `9.7 MB`), and evaluates all **54 candidate doses × 17,852 queries = 964,008 rows** (`candidate_responses.parquet`).
   - **Why Parquet + `zstd` level 9?** Storing `964,008 × 47` columns as CSV takes >300 MB (far above GitHub's 100 MB limit!). Columnar Parquet with `compression="zstd", compression_level=9` compresses repeated query IDs, dose strings, and float columns down to **46 MB** (under GitHub's 50 MB warning!) while loading in <0.5 seconds!
   - Solves conditional policy (`conditional_policy.parquet`), strict-sacrifice-first policy (`strict_sacrifice_policy.parquet`), dual-model joint stress (`joint_stress_*.csv`), and continuous HiGHS LP (`continuous_stress.csv`, `continuous_cost_sensitivity.csv`).
4. **`saved_fixed_response_intervals` & `build_practice_design`:** Transforms the 200-draw archived bootstrap intervals (`fixed_response_intervals.csv`) and runs the blocked practice Monte Carlo power curves (`practice_power.csv`).
5. **`build_case_decision_outputs` (`policy/case_matrix.py`):** Builds `player_adjustability.csv`, `decision_slice_validation.csv`, `neutral_reference_comparison.csv`, `neutral_endpoints.csv`, `contact_quality_stress.csv`, `walk_loss_stress.csv`, `ibb_and_calibration_sensitivity.csv`, `full_distributions_examples.csv`, `case_candidate_joint_stress.csv/.summary.csv`, `case_decision_matrix.parquet/.csv`, `player_decision_summary.csv`, and `state_decision_map.csv`.
6. **Commit Stage (`artifacts.py`):** Verifies zero inputs or source files changed mid-run, computes SHA-256 hashes of all **44** generated output files, writes `manifest.json` + `data_dictionary.json` atomically, and renames `.staging-*` → `results/strategy-v7` in one atomic filesystem operation!

### 14.3 Interactive Explorer (`explorer.html`) & Programmatic PowerPoint (`build_presentation.py`)
- **Zero-Server Offline Explorer (`visualization/explorer.py` + `explorer.html`):** Packs all 648 standardized + 17,204 actual turns (with `ordinary`, `air`, and `ground` marginal prices) and 81 mechanical support records into a single compact JSON object injected directly into `const DATA=__DATA__;` inside `explorer.html`. Opening `work/reports/strategy-v7/explorer.html` in any browser lets a user interactively test any `(k, hr, p0, pa, cost, threshold)` combination and export JSON snapshots with zero backend server!
- **Programmatic 10-Slide Competition PowerPoint (`scripts/build_presentation.py`):** Rather than hand-typing slides in PowerPoint (where numbers inevitably go stale when a model updates!), `build_presentation.py` reads **100% live tables from `results/strategy-v7/`**, draws crisp 220-DPI Matplotlib charts straight into RAM (`io.BytesIO`, leaving zero temp image clutter!), and builds native 16:9 `python-pptx` tables, cards, KPI banners, and speaker notes into `docs/SABR_Hitter_Strategy_Presentation.pptx`—run cleanly via `uvx --with python-pptx --with matplotlib --with pandas python scripts/build_presentation.py` so `requirements.lock` stays completely untouched!

### 14.4 Testing, Release Verification & GitHub Actions CI
- **130 Automated Unit & Contract Tests (`tests/`):** Every module has dedicated unit tests checking edge cases (for instance, forcing a walk-off error on component #1 of a 2-component turn, feeding `threshold = 0` into the continuous LP, changing `bb_loss = 0.005` + `attempt_cost = 0.0005` end-to-end, deliberately tampering with 1 byte of a copied CSV to confirm `verify_run` catches it, and opening `docs/SABR_Hitter_Strategy_Presentation.pptx` with stdlib `zipfile` to verify all 27 hitter names and `strategy-v7` exist with zero stale `strategy-v6` text!).
- **787 Release Checks (`release.py` + `evaluation/release.py`):** Independently re-derives every decision row, neutral min/max, hand-specific exposure count, same-dose stress summary, markdown link, balanced code fence, and file SHA-256 hash across the entire repository.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** On every push to `main`, GitHub boots a fresh `ubuntu-latest` VM with Python 3.14, Node 22 (for JS tests on `explorer.html`), and `requirements.lock`, and verifies `make lint`, all `130` tests, `make reproduce-small`, `validate --run-id strategy-v7`, and `sabr-strategy check` end-to-end!

---

## Chapter 15 — Scientific Limits, Honest Boundaries & Tough-Question Q&A Playbook

### 15.1 Why Observational MLB Data Cannot Prove Causal Delivery
Think of the project as answering two fundamentally different questions:
1. **The Valuation Question (Proven Rigorously):** *If* a hitter exchanges $k$ strikeouts for $h$ home runs, how much does that raise Win Probability in each game state?
2. **The Causal Delivery Question (Unidentifiable From Public Data):** *When a coach tells a hitter* to shorten up on 0–0 in the 9th inning, what joint change in `(K, HR, BB, contact quality)` actually occurs?

Four concrete barriers prevent public Retrosheet/Statcast data from proving Question 2:
1. **Unobserved coaching intent:** Public data never tells us whether a slower swing was a deliberate contact adjustment, getting fooled by an offspeed pitch, or fatigue.
2. **Count confounding:** Comparing 2-strike swings to early-count swings reveals real mechanical capacity (`−60% / −52% / −26%` MSE transfer), **but** on 2 strikes pitchers sequence differently, hitters expand the zone, and fouls keep the PA alive—so count is not a clean instrumental variable or randomized coaching cue.
3. **Mechanics transfer, observational contact gains do not:** Our own audit proved that while swing length and bat speed repeat strongly from 2024 to 2025, individual fair-contact shifts had near-zero carryover (`r = 0.093`, worse than predicting league average), and matched one-strike passes overlapped at pure chance (`2/27` broad, `0/27` tight).
4. **Unmeasured delivery & adverse probabilities:** How often a hitter executes cleanly vs. reverts to habit (`p_0`) vs. loses power without cutting Ks (`p_a`) can only be treated as explicit sensitivity assumptions until measured in a randomized pilot.

*(Secondary honest boundaries: 2025 is a retrospective research evaluation because both 2024 and 2025 were inspected during iteration; and on the 165-start 2025 tied-last R3 1-out replay check, frozen replay predicted `66.3%` scoring vs. `57.6%` observed—motivating our dual-model and calibrated IBB stresses.)*

### 15.2 Tough-Judge Q&A Playbook (6 Likely Questions & Crisp Answers)
1. ***"If operational certification stays on HOA everywhere, did you just tell us 'never switch'?"***
   **No!** We cleanly separate **conditional case recommendations** from **causal game certification**. We identify the exact high-leverage windows (tied late R3 <2 outs + narrower down-one 1st & 3rd exception), the exact 5 confirmed repeaters + 1 provisional hitter (`31` baseline / `15` combined-stress matchups), and the 2 lowest-dose practice targets (`Cruz`, `Garcia`)—and we hand the club the exact randomized practice protocol to verify delivery before live deployment.
2. ***"Why did Oneil Cruz and Matt Olson have zero actual 2025 survivors if they are top candidates?"***
   Because real-game exposure in one season is tiny schedule luck: across 17,204 cohort starts, all 27 hitters combined saw only **15** tied bottom-9th+ R3 1-out starts (6 of which were pitchless IBBs!). Evaluating all **648** standardized matchups separates true player-state suitability from one-season schedule randomness.
3. ***"Isn't −4 pp K / −1 pp HR too big an adjustment to ask of a hitter?"***
   It is demanding (`14%–17%` relative K cut and `23%–31%` relative HR cut)—which is why we report relative shares transparently, check continuous LP shortfall limits (`Garcia` breaks below `3.74 pp`), and highlight **Cruz** and **Garcia's** half-size `−2 / −0.5 pp` matchups (`7.9%–8.8%` rel. K cut) as the cleanest starting practice targets!
4. ***"What if the opposing manager just intentionally walks the batter?"***
   That's a huge real-world risk: 6 of 15 tied-last R3 cohort starts were pitchless IBBs, and frozen HOA underpredicted late IBBs (`1.71` vs `37` observed). Our 2024 prior-only 3-family calibration lifts predicted IBBs to `30.50`, and repricing directly under `conditional_nonibb` (`1 − p_ibb`) + weak contact + walk loss + attempt cost narrows `31 → 15` standardized survivors and `4 → 1` actual survivor (`Butler TBA202506300:068`, `+0.348 pp`).
5. ***"Why use both a Gradient-Boosted Tree and a Stationary Markov win model?"***
   Tree wins overall (`0.46388` vs `0.46480` log loss), but stationary slightly edges tree in late-close (`0.39008` vs `0.39207`) and extra innings (`0.52076` vs `0.52344`)—and in extra-inning T10 queries, 38/54 clear `+0.30 pp` under tree vs. 0/54 under stationary! Requiring **both** models to agree eliminates model-specific artifacts.
6. ***"Can you multiply per-turn WP gains by opportunities to estimate 'Season Wins Added'?"***
   **Never!** Per-turn WP gains are local conditional valuations, not empirically delivered causal effects or additive season wins across changing rosters, opponent reactions (like more IBBs), and correlated game states.

---

## Chapter 16 — Plain-English Glossary of Every Term

| Term | Plain-English Definition |
| --- | --- |
| **Absorbing Markov Chain** | A step-by-step random board game with terminal "trap" states (3rd out, walk-off, strikeout); solved exactly using linear algebra $(I - Q)x = b$. |
| **Adverse Execution ($p_a$)** | Trying WCA and having it backfire: losing home-run power *without* cutting strikeouts. |
| **Atomic Write** | Writing a file to a temporary `.tmp` path first and renaming it in one instant OS step so crashes never leave half-written corrupted files. |
| **Bitmask** | Encoding multiple on/off switches inside the binary digits of one integer (`1B=1, 2B=2, 3B=4`, so `5 = 101₂` means 1st & 3rd occupied). |
| **Brier Score** | Average squared error $\frac{1}{N}\sum(\hat{p}_i - y_i)^2$ grading probability predictions against `0`/`1` outcomes; lower is better. |
| **B-Spline** | A smooth curved function built by stitching simple polynomial pieces together at "knots" so a linear model can bend without jagged overfitting. |
| **CI (Continuous Integration)** | Automated testing on a clean remote server (GitHub Actions `ubuntu-latest`) on every code push. |
| **Conditional Probability $P(A \mid B)$** | Probability of $A$ looking *only* inside cases where $B$ happened. |
| **Confounding** | An outside factor (like pitch mix or count) influencing both the compared groups and the outcome, creating a misleading raw difference. |
| **Convolution (`np.convolve`)** | Computing the exact probability distribution of the sum of two independent random variables (like runs in Inning 8 + runs in Inning 9). |
| **Cross-Fitting** | Splitting games into folds so each observation's nuisance prediction (propensity score) comes from a model that never trained on its game. |
| **Data Leakage** | Accidentally letting future information enter a model's inputs, creating fake accuracy. |
| **Digamma Function $\psi(x)$** | Derivative of $\log\Gamma(x)$, used to compute the exact gradient of the Dirichlet–Multinomial likelihood. |
| **Dirichlet–Multinomial** | Hierarchical probability model over count tables that automatically learns a league-wide prior strength ($A = 350.50$) for blending small individual samples with league averages. |
| **Effective Sample Size (ESS)** | Kish's measure $(\sum w_i)^2 / \sum w_i^2$ of how many equally weighted observations a weighted sample is effectively worth. |
| **Empirical Bayes (Partial Pooling)** | Estimating a prior distribution from the whole population, then shrinking noisy individual estimates toward the population mean proportionally to their sampling error. |
| **Expected Value $\mathbb{E}[X]$** | Probability-weighted average of every possible outcome. |
| **Force Third-Out Rule** | Baseball rule stating no run counts if the 3rd out of the inning is a force out or the batter is retired before reaching 1st base. |
| **Frisch–Waugh–Lovell (FWL)** | Linear-algebra theorem showing that subtracting block averages from both $X$ and $Y$ before simple regression gives the exact same slope as fitting a separate intercept per block. |
| **Gamma Function $\Gamma(x)$** | Smooth generalization of factorial where $\Gamma(n) = (n - 1)!$ for positive integers. |
| **GIDP** | Grounded Into Double Play—a ground ball with a runner on 1st and $<2$ outs that produces two outs on one play. |
| **Gradient** | Multi-dimensional vector of partial derivatives pointing in the direction a function increases fastest. |
| **Gradient Boosted Trees (HistGBDT)** | Ensemble ML model that adds shallow decision trees sequentially (`120` trees), each fixing the residual errors left by previous trees. |
| **HOA (Hitter-Optimized Approach)** | A slugger's default season-long swing strategy designed to maximize expected runs over 162 games. |
| **Influence Function $\psi_i$** | First-order approximation of how much observation $i$ moves an estimator; summed by game to compute game-clustered standard errors. |
| **Intention-to-Treat (ITT)** | Analyzing a randomized experiment strictly by *assigned* group (retaining all misses, takes, and non-compliers) to avoid selection bias. |
| **L-BFGS-B** | Quasi-Newton optimization algorithm using gradients and approximate curvature to minimize smooth functions inside box bounds. |
| **Linear Programming (HiGHS LP)** | Finding the exact minimum or maximum of a linear function inside a convex polygon defined by linear inequalities. |
| **Log Loss (Cross-Entropy)** | Proper scoring rule $-\frac{1}{N}\sum[y_i\log\hat{p}_i + (1-y_i)\log(1-\hat{p}_i)]$; heavily punishes confident wrong predictions; lower is better. |
| **LU Factorization** | Factoring matrix $A$ into lower/upper triangular matrices once so $A x = b$ can be solved rapidly for many right-hand sides. |
| **Monotonicity Constraint** | Hard rule preventing a model's prediction from decreasing when a key input (like score lead) increases. |
| **Neutral Run Value** | Average runs added by an event over a normal full season, ignoring late-game score leverage. |
| **Overlap Weighting** | Propensity weighting ($1 - e(X)$ vs $e(X)$) bounded in $[0, 1]$ that focuses on shared covariate support and achieves exact mean balance. |
| **Paired Game-Block Bootstrap** | Resampling whole baseball games with replacement and refitting every modeling stage jointly on the same game multiplicities (`200` draws). |
| **Parquet (`zstd`)** | Compressed columnar binary table format preserving exact data types while shrinking disk size by ~6× compared to CSV. |
| **Percentage Points (`pp`)** | Direct subtraction between two percentages (`83.90% - 83.26% = +0.64 pp`). |
| **Pitchless IBB** | An intentional walk awarded automatically without throwing a pitch. |
| **Propensity Score $e(X)$** | Predicted probability of being in the treatment/comparison group (here, 2-strike count) given pitch context $X$. |
| **Sacrifice Fly (`SF`)** | A deep fly-ball out with $<2$ outs that allows a baserunner (usually on 3rd) to tag up and score. |
| **SHA-256 Hash** | Cryptographic 64-character fingerprint of a file's exact bytes used to guarantee immutability and detect tampering. |
| **Sigmoid Function $\sigma(z)$** | Smooth S-curve $\frac{1}{1+e^{-z}}$ mapping any real number $(-\infty, +\infty)$ into a probability $(0, 1)$. |
| **Strict One-Run Sacrifice** | An adjustment simultaneously raising Win Probability, raising $P(\text{exactly 1 remaining half run})$, and lowering season-long neutral run value. |
| **Walk-Off** | Winning run scored by the team batting last in the final (or extra) inning, ending the game immediately. |
| **WCA (Win-Conditioned Approach)** | Temporarily trading home-run power for fewer strikeouts to maximize Win Probability in a specific late-game situation. |
