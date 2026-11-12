# AIPW with TabPFN nuisances, with and without cross-fitting: simulation log

*Session 1: 2026-11-11, first Mac. Session 2: 2026-11-11/12, second Mac (Apple M4 Pro),
see §9 for what was added. Fuyu + Claude (claude-opus-5-5). Supports the ICML draft
"Double Machine Learning without Cross-Fitting Using TabPFN".*

The full write-up is **`doc/simulation.pdf`** (10 pages, n = 500–8000, including standard
errors and the bootstrap pilot; updated in session 2). The paper-ready material from session 2 is **`doc/icml_simulation_section.tex`** (the
simulation section for the paper) and **`doc/findings_table.pdf`** (full results table,
n = 500–8000). This file is the handoff note: what was done, what was found, how to rerun
it, and what is still open (§7, §8).

---

## 1. Question and bottom line

**Question.** Theorems 4.2–4.3 of the paper claim that if TabPFN is replace-one stable with
α > 1/2 (Condition 1), the AIPW estimator of the ATE needs no cross-fitting. Then
√n(θ̂ − θ₀) → N(0, σ²) with σ² = E m(O; θ₀, g₀)².

**Findings** (n = 500 to 8000, 200 replications per n):

1. **The estimator without cross-fitting is good.** With TabPFN nuisances fit and
   predicted on the full sample, √n·bias is within Monte Carlo error of 0 at every n, the
   same as the oracle. √n·SD equals the oracle's, the estimates are normal (Shapiro–Wilk
   p ≥ 0.30), and in each replication the estimate is practically the same as the 5-fold
   cross-fitted one (correlation 0.977 → 0.995 as n grows). It is 2–4× faster.
2. **The in-sample standard error is too small, but converges slowly.** The plug-in
   influence-function SE, sd(φ̂)/√n from in-sample nuisances, relative to the oracle SE on
   the same data: **0.71, 0.77, 0.85, 0.91, 0.96** at n = 500 … 8000. The shortfall decays
   at about n^−0.7, close to the stability rate α̂. Wald coverage is 85.5–89% for
   n ≤ 2000, 92.5% at n = 4000 and 96% at n = 8000. (Session 2 confirmed the guess that
   it converges; see §9.)
3. **Hybrid fix for small n.** Full-sample point estimate + SE from 5-fold cross-fitted
   nuisances: coverage 94.0–96.0% at every n.
4. **The naive nonparametric bootstrap is invalid for TabPFN without cross-fitting**
   (session 2 pilot, 2 replications at n = 4000, B = 200). A bootstrap resample has ~63% of
   its rows duplicated; TabPFN memorises duplicated rows (own-label leakage Tₙ ≈ 11.7 on
   resamples vs 0.4–1.3 on the original data). The bootstrap distribution is shifted down
   by 3–4 Monte Carlo SDs and is 1.2–1.6× too wide. Percentile and basic CIs missed θ₀ in
   both replications.
5. **Random-forest contrast (memorises, not stable).** Without cross-fitting it is
   biased at every n (√n·bias −0.28 to −0.61), its SE is about 0.4–0.5× the truth, and Wald
   coverage is 50–69%. Its Tₙ grows exactly like √n (2.6 → 10.4 from n = 500 to 8000).
   TabPFN's is 0.6–0.9 and falls to 0.38 by n = 8000.
6. **Condition 1 is plausible but not established.** TabPFN's replace-one supremum change
   decays at α̂ ≈ 0.60 (mean) / 0.82 (median) for μ̂ and 0.48 / 0.94 for π̂. Random forest
   gives α̂ ≈ 0. The TabPFN changes are heavy-tailed (worst swap ≈ 8× the mean at n = 4000),
   and the largest change is at the replaced point itself. Uniform-in-l stability with
   α = 1 (the value the paper cites from Nagler) is **not** shown.

**Why the estimate survives but the SE does not.** In-sample, TabPFN pulls μ̂(Aᵢ,Lᵢ)
slightly toward Yᵢ, by δᵢ ≈ c(Yᵢ − μ₀).
- **In θ̂** this enters linearly, as δᵢ(1 − A/π) terms. These have mean 0 given (A, L),
  so there is no first-order bias.
- **In σ̂²** it enters squared: (Y − μ̂)² ≈ (1 − c)²(Y − μ₀)². Pulling π̂ toward A shrinks
  the IPW weights in the same way. So σ̂² is biased downward, by an amount that shrinks
  only as fast as the in-sample self-fit does (≈ n^−0.7 here).
- **In the bootstrap** the self-fit is much stronger, because duplicated rows are
  memorised, and it no longer averages out of θ̂*.

Theorem 4.3 is about θ̂ and is supported. The paper needs a separate variance-estimation
remark: the plug-in σ̂² is consistent but slow; use a cross-fitted SE at small n; do not
use the naive bootstrap.

---

## 2. Files

| Path | What |
|---|---|
| `aipw_sim.py` | DGP, learners, AIPW, Monte Carlo loop. Appends one row per (n, rep, arm) to `results/aipw_sim.csv` (or `--out`); **resumable** (skips done rows). |
| `bootstrap.py` | *(session 2)* Whole-procedure nonparametric bootstrap of the no-CF estimator (§7). One row per (learner, n, rep) in `results/bootstrap.csv`; all draws in `results/boot_draws/*.npz`; resumable, checkpoints every 20 draws. |
| `stability.py` | Replace-one experiment for Condition 1 → `results/stability.csv`. |
| `summarize.py` | *(updated in session 2)* Reads all `results/aipw_sim*.csv` (n = 500–8000). Tables: `summary.csv`, `summary_table.tex`, `se_summary.csv` (incl. `hybrid`), `se_paired.csv`, `se_table.tex`, `bootstrap_table.tex`. Figures: `aipw_sim.pdf`, `qq_tabpfn_full.pdf`, `se.pdf`, `stability.pdf`. Stdout in `summary_stdout.txt`. |
| `make_findings_table.py` | *(updated in session 2)* Reads **all** `results/aipw_sim*.csv` and writes `results/findings_table.tex` (table*, five stacked panels: √n·bias ± MC half-width, √n·SD, SE/SD, Wald coverage, Tₙ) + preview `doc/findings_table.pdf`. Uses latexmk, or tectonic if latexmk is missing. |
| `requirements.txt` | Exact package versions. |
| `doc/icml_simulation_section.tex` | *(session 2)* Simulation section for the paper: design, compact table (`tab:sim`, √n·bias and √n·SD, n = 500–8000), point estimation, stability, variance estimation. |
| `doc/findings_table.pdf` | Full results table (appendix candidate). |
| `doc/simulation.tex/.pdf` | Full write-up; `\input`s `results_text.tex`, `results_stability.tex` and tables in `results/`. Session 2 added n = 8000, §7 "Standard errors" (SE table and figure, bootstrap pilot table) and updated the reproduce section. |
| `results/aipw_sim.csv` | Raw, n = 500–4000: 4000 rows = 4 n × 200 reps × 5 arms. Columns `n, rep, seed, arm, est, se, theta0, pi_mse, mu_mse, resid_cov (=Tₙ), secs`. |
| `results/aipw_sim_n8000.csv` | *(session 2)* Raw, n = 8000: 1000 rows = 200 reps × 5 arms. Same columns. |
| `results/bootstrap.csv` | *(session 2)* Bootstrap pilot, 2 rows. Columns `learner, n, rep, seed, B, est, se_if, tn, se_boot, mean_boot, norm_lo/hi, pct_lo/hi, basic_lo/hi, tn_boot_mean, dup_share, theta0, secs`. |
| `results/boot_draws/` | *(session 2)* `tabpfn_n4000_rep{0,1}.npz`: `theta_star, tn_star, dup_share` per draw. |
| `results/summary.csv`, `se_summary.csv`, `se_paired.csv` | Per (arm, n) summaries, n = 500–8000 (`se_summary` incl. `hybrid`; `se_paired`: per-replication SE ratios). |
| `results/stability.csv` | Per (learner, n, dataset, swap): `sup_mu, grid_sup_mu, sup_pi, mean_mu, mean_pi`. |
| `results/run_*.log` | Run logs (`run_main`, `run_stability`, `run_bootstrap`, `run_n8000`, `run_n8000_rf`). |

---

## 3. Setup on a new Mac

```bash
cd <repo>/sim
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import torch; print(torch.backends.mps.is_available())"   # want True
```

- **Token.** TabPFN weights are licence-gated; without a token the first fit fails with
  `TabPFNLicenseError`. `aipw_sim.load_env()` uses the `TABPFN_TOKEN` environment variable
  if set, otherwise `sim/.env`, otherwise **`<repo>/.env`** (added in session 2; that is
  where the token lives on the second Mac), otherwise the old path on the first Mac. Both
  `.env` locations are gitignored. Key: https://ux.priorlabs.ai/account (accept the licence
  on the Licenses tab first).
- **Device.** Chosen automatically (MPS if available, else CPU). Override with
  `TABPFN_DEVICE=cpu|mps|cuda`. TabPFN refuses CPU above about 5000 rows unless
  `TABPFN_ALLOW_CPU_LARGE_DATASET=1`. n = 8000 on MPS worked without memory problems.
- **LaTeX.** The second Mac has no TeX Live; `tectonic` (Homebrew) is installed and is used
  by `make_findings_table.py`.
- **Determinism.** Refitting on identical data with the same `random_state` gives
  identical predictions, also across the two Macs: session 2 reproduced session-1
  `tabpfn_full` estimates exactly (e.g. n = 500 rep 0: 0.188995; n = 4000 rep 0: 0.163050).
- **Long runs.** Wrap in `caffeinate -i -m -s`.

---

## 4. Design

**Data-generating process.** L ~ N(0, I₄);
- π₀(L) = expit(−0.2 + 0.5L₁ − 0.4L₂ + 0.3L₁L₃ + 0.4 sin(πL₄/2))
- μ₀(a,L) = expit(−0.4 + 0.8a + 0.7L₁ − 0.5L₂² + 0.6L₃ + 0.4aL₄ + 0.3L₂L₃)
- A ~ Bern(π₀), Y ~ Bern(μ₀(A,L))

True ATE θ₀ = 0.15435 (4×10⁶ Monte Carlo draws). The naive difference in means is about
0.221. The 1st–99th percentiles of π₀ are 0.11–0.85. P(A=1) ≈ 0.46, P(Y=1) ≈ 0.41.

**Estimator.** AIPW, θ̂ = ℙₙφ̂, with π̂ clipped to [0.01, 0.99] in every arm.
- μ̂(a,L) is one classifier of Y on (L, A), predicted at A = 1 and A = 0. This is
  μ̂ₙ(X, A, 𝒟ₙ) in the paper.
- π̂(L) is a classifier of A on L.
- The IF SE is sd(φ̂)/√n.

**Arms** (all run on the same data set in each replication, seed `20261111 + 1000n + rep`):

| arm | nuisances |
|---|---|
| `oracle` | true μ₀, π₀ |
| `tabpfn_full` | TabPFNClassifier, fit and predicted on all n rows (**no cross-fitting**) |
| `tabpfn_cf` | TabPFN, 5-fold cross-fitting (DML2: one average over all rows) |
| `rf_full` | sklearn RandomForestClassifier (200 trees, min_samples_leaf=1), no cross-fitting |
| `rf_cf` | same RF, 5-fold cross-fitting |

**TabPFN settings.** v9.2.0, `n_estimators=2`, default preprocessing, fixed
`random_state`, on MPS.

**Monte Carlo.** n ∈ {500, 1000, 2000, 4000, 8000}, R = 200 per n.

**Diagnostics.**
- Own-label leakage Tₙ = √n ℙₙ[(Y − μ₀(A,L))(μ̂(A,L) − μ₀(A,L))]. If μ̂ is fit with row i,
  E Tₙ = O(n^{1/2 − α}), so this is the empirical-process term that stability is supposed
  to kill.
- Stability: n ∈ {250, …, 4000}, 4 data sets × 5 replaced rows. Replace one row with an
  independent draw, refit, and record the supremum change over 2000 grid points plus the
  two swapped points.

**Timings** (Apple M4 Pro, MPS; seconds per replication, both nuisances):

| n | TabPFN no-CF | TabPFN 5-fold CF | RF no-CF | RF CF |
|---|---|---|---|---|
| 500 | 1.1 | 4.0 | 0.3 | 1.3 |
| 1000 | 1.7 | 5.4 | 0.5 | 1.9 |
| 2000 | 3.3 | 8.8 | 0.8 | 3.0 |
| 4000 | 8.3 | 18.7 | 1.6 | 5.7 |
| 8000 | 19.9 | 41.4 | 3.5 | 12.3 |

n = 8000: TabPFN arms 3 h 25 min (GPU), RF arms 5 min (12 CPU workers).

---

## 5. Results

The full table with all five panels is `doc/findings_table.pdf`. Summary:

**√n × bias** (95% MC half-width ≈ 0.12–0.14, 0.15–0.20 for RF CF; * = excludes 0)

| Method | 500 | 1000 | 2000 | 4000 | 8000 |
|---|---|---|---|---|---|
| Oracle | +0.01 | −0.12 | +0.04 | +0.03 | −0.03 |
| **TabPFN no-CF** | **−0.01** | **−0.11** | **+0.04** | **+0.01** | **−0.03** |
| TabPFN 5-fold CF | +0.02 | −0.11 | +0.03 | +0.01 | −0.02 |
| RF no-CF | −0.52* | −0.61* | −0.37* | −0.31* | −0.28* |
| RF 5-fold CF | +0.30* | +0.06 | +0.22* | +0.11 | +0.12 |

**√n × Monte Carlo SD**

| Method | 500 | 1000 | 2000 | 4000 | 8000 |
|---|---|---|---|---|---|
| Oracle | 0.97 | 0.95 | 0.99 | 0.95 | 0.86 |
| **TabPFN no-CF** | **0.92** | **0.92** | **0.99** | **0.93** | **0.85** |
| TabPFN 5-fold CF | 0.94 | 0.93 | 0.99 | 0.94 | 0.86 |
| RF no-CF | 0.91 | 0.98 | 1.10 | 1.00 | 0.90 |
| RF 5-fold CF | 1.48 | 1.26 | 1.32 | 1.20 | 1.12 |

> **Caveat for n = 8000.** The Monte Carlo SD of this batch of 200 data sets is low *by
> chance for every method, the oracle included* (oracle √n·SD 0.86 vs 0.95–0.99 elsewhere).
> The SD from R = 200 has ≈ 5% Monte Carlo error. So every SE/SD ratio at n = 8000 is
> inflated by ≈ 10%. Use the paired SE ratios below to judge the in-sample SE.

**Standard errors: mean SE ÷ Monte Carlo SD / 95% Wald coverage**

| Method | 500 | 1000 | 2000 | 4000 | 8000 |
|---|---|---|---|---|---|
| Oracle | 1.00 / 95.0% | 1.00 / 96.0% | 0.95 / 93.5% | 1.01 / 95.0% | 1.11 / 97.0% |
| TabPFN no-CF, in-sample IF SE | 0.75 / 89.0% | 0.79 / 85.5% | 0.81 / 88.5% | 0.93 / 92.5% | 1.07 / 96.0% |
| Hybrid: no-CF θ̂ + cross-fitted IF SE | 1.03 / 95.5% | 1.01 / 95.0% | 0.95 / 94.0% | 1.01 / 95.5% | 1.12 / 96.0% |
| TabPFN 5-fold CF | 1.01 / 95.5% | 1.01 / 95.5% | 0.95 / 93.5% | 1.01 / 95.5% | 1.10 / 97.0% |
| RF no-CF | 0.42 / 50.5% | 0.42 / 52.5% | 0.40 / 55.5% | 0.45 / 68.0% | 0.52 / 68.5% |
| RF 5-fold CF | 0.97 / 94.0% | 1.08 / 96.5% | 0.99 / 94.5% | 1.05 / 96.0% | 1.11 / 97.0% |

**Paired SE ratios (same data set, per replication, then averaged; ± 95% CI)** — the
precise way to see the in-sample SE shrinkage, free of the Monte Carlo SD noise:

| n | in-sample SE ÷ cross-fitted SE | in-sample SE ÷ oracle SE |
|---|---|---|
| 500 | 0.726 ± 0.012 | 0.714 ± 0.012 |
| 1000 | 0.780 ± 0.011 | 0.769 ± 0.012 |
| 2000 | 0.854 ± 0.009 | 0.848 ± 0.009 |
| 4000 | 0.919 ± 0.006 | 0.910 ± 0.006 |
| 8000 | 0.957 ± 0.003 | 0.957 ± 0.004 |

Log–log slope of the shortfall (1 − ratio) against n: ≈ −0.68. In all 200 replications
at n = 4000 the in-sample SE was smaller than the cross-fitted SE on the same data.

**Normality of θ̂.** Coverage of θ̂ ± 1.96·(Monte Carlo SD) is 94.5–96% for TabPFN
(both arms) and the oracle. Shapiro–Wilk p for TabPFN no-CF is 0.30–0.87.

**Paired TabPFN no-CF vs CF.** Correlation 0.977 / 0.986 / 0.991 / 0.993 / 0.995; mean
difference ≤ 0.0013 (≤ 3% of an SD); RMSE ratio 0.98–1.00.

**Leakage Tₙ** (n = 500 … 8000): TabPFN no-CF 0.87 / 0.91 / 0.83 / 0.59 / 0.38;
RF no-CF 2.61 / 3.69 / 5.21 / 7.37 / 10.42 (×4.0 over a 16× increase in n, i.e. √n);
cross-fitted arms ≈ 0.

**Stability (Condition 1), fitted α̂ from log–log slope over n = 250…4000:**

| | μ̂ mean | μ̂ median | π̂ mean | π̂ median |
|---|---|---|---|---|
| TabPFN | 0.60 | 0.82 | 0.48 | 0.94 |
| Random forest | 0.05 | 0.06 | 0.00 | 0.02 |

- **Outliers.** The low TabPFN π̂ mean comes from a few swaps at n = 2000 where π̂ moved
  by 0.19–0.38 at one point, while the average change over the grid was about 10⁻³.
- **Where the change sits.** For μ̂, the supremum was at the swapped point in 90–100% of
  swaps.

**Bootstrap pilot (TabPFN no-CF, n = 4000, B = 200, 2 replications; MC SD = 0.0148,
θ₀ = 0.1543):**

| | rep 0 | rep 1 |
|---|---|---|
| θ̂ | 0.1631 | 0.1556 |
| in-sample IF SE | 0.0145 | 0.0134 |
| bootstrap SE (÷ MC SD) | 0.0233 (1.58) | 0.0181 (1.22) |
| mean(θ̂*) − θ̂ | −0.065 | −0.043 |
| normal CI | [0.117, 0.209] ✓ | [0.120, 0.191] ✓ |
| percentile CI | [0.054, 0.142] ✗ | [0.078, 0.150] ✗ |
| basic CI | [0.184, 0.273] ✗ | [0.161, 0.233] ✗ |
| Tₙ on data / mean Tₙ* on resamples | 0.39 / 11.67 | 1.28 / 11.73 |
| share of resampled rows duplicated | 0.63 | 0.63 |

The normal CI covers only because it is too wide. 24.6 min per replication (7.4 s per
refit).

---

## 6. Reproduce

```bash
cd sim
# main study, n = 500-4000 (~2 h GPU)
caffeinate -i -m -s .venv/bin/python aipw_sim.py --n 500 1000 2000 4000 --reps 200 --ens 2 --K 5
# n = 8000, all arms, separate file (~3.5 h GPU + 5 min CPU)
caffeinate -i -m -s .venv/bin/python aipw_sim.py --n 8000 --reps 200 --ens 2 --K 5 --out results/aipw_sim_n8000.csv
# stability (~25 min)
caffeinate -i -m -s .venv/bin/python stability.py --n 250 500 1000 2000 4000 --datasets 4 --swaps 5
# bootstrap pilot (~50 min GPU)
caffeinate -i -m -s .venv/bin/python bootstrap.py --n 4000 --reps 2 --B 200
# tables
.venv/bin/python summarize.py            # tables/figures, all n
.venv/bin/python make_findings_table.py  # doc/findings_table.pdf, all n
cd doc && latexmk -pdf simulation.tex    # or: tectonic simulation.tex
```

- **Output file.** `aipw_sim.py` writes `results/aipw_sim.csv` by default. Use
  `--out results/<new>.csv` to avoid appending to a finished file. `make_findings_table.py`
  picks up every `results/aipw_sim*.csv`, so keep new runs in files with that prefix only
  if they belong in the table.
- **Run order.** CPU arms (oracle, RF) run in parallel first, then TabPFN arms serially on
  the GPU.
- **Partial runs.** `--arms tabpfn_full` runs a single arm.
- **Logs.** Pipe through `grep --line-buffered` (or run `python -u`), otherwise progress
  lines only appear at the end.

---

## 7. Variance estimation: status and open items

**Done.**
- In-sample IF SE: biased downward, converges at ≈ n^−0.7 (§5 paired ratios).
- Hybrid cross-fitted SE: nominal at every n.
- Naive nonparametric bootstrap (refit TabPFN on each resample): **invalid**, pilot of 2
  replications at n = 4000 (§5). The mechanism (memorising duplicated rows, Tₙ* ≈ 11.7) is
  the same in both replications, so more replications are not needed to make the
  qualitative point.

**Open, if a resampling method is wanted in the paper:**
- **Subsampling without replacement** (m-out-of-n, e.g. m = n/2, rescale the spread by
  √(m/n)). No duplicates, so no memorisation; each refit is also cheaper. Suggested pilot:
  `bootstrap.py` with a `--subsample m` option, n = 1000 (where the in-sample SE is worst,
  ≈ 2 s per fit) and n = 4000, 10 replications, B = 200.
- **Bayesian / weighted bootstrap**: TabPFN takes no sample weights, so not directly.
- Otherwise recommend the hybrid cross-fitted SE (already validated).

**Other optional runs.**
- The n = 8000 batch has a low Monte Carlo SD by chance; 200 more replications at
  n = 8000 (`--reps 400`, resumes from 200) would tighten SE/SD there (~3.5 h GPU).
- Stability experiment at n = 8000 (not run).

---

## 8. Paper-side notes

**Simulation section (session 2).** `doc/icml_simulation_section.tex` is ready to paste
after "DML without Cross-Fitting" (or `\input` it). It references labels already in the
draft: `sec:setup`, `condition:stability`, `lemma:stab_2_equiv`, `theorem:dml`. Its table
(`tab:sim`) is a `table*` with √n·bias and √n·SD only, n = 500–8000 (as requested: no
coverage, no hybrid row). The variance paragraph states the convergence result and
recommends a cross-fitted SE for small/moderate n. It still ends with a `\todo` for the
bootstrap — decide whether to replace it with one sentence ("the naive bootstrap is
invalid because TabPFN memorises duplicated rows") or drop it. `results/findings_table.tex`
(`tab:findings`, five panels) is the appendix candidate; it needs only booktabs,
amsmath and amssymb.

**Draft conflicts with the new section.**
- `\draftnote` still says "No numerical results are asserted."
- Contribution 4 says "Section 5"; with current numbering the simulation is Section 4 —
  use `\ref{sec:simulation}`.
- Theorem 4.3 cites `Condition~\ref{condition:dml}`, which doesn't exist.

**Carried over from session 1.**
- Theorem 4.3 (distribution of θ̂) is supported. Add a variance-estimation remark: the
  plug-in σ̂² = ℙₙ m(O; θ̂, ĝ)² is consistent only if ℙₙ{m(ĝ) − m(g₀)}² → 0. Stability
  gives that asymptotically, but in finite samples the in-sample self-fit biases σ̂²
  downward (now quantified: 29% too small at n = 500, 4% at n = 8000).
- **Condition 1 as stated** requires a uniform bound over all l and x. The data are more
  consistent with the moment version in Lemma 4.1 (Chen, Syrgkanis & Austern 2022).
  Empirical α is 0.6–0.9, not 1.
- **Longitudinal cross-fitting paragraph** (intro): to fit μ̂₀ on a fold you need
  pseudo-outcomes μ̂₁ on that fold. Getting them in-sample puts the rows in TabPFN's
  context; getting them from the other fold leaks that fold's Y. A rigorous fix needs
  nested splits at each time point. Use `listings` with `\scriptsize` for the code, and
  delete the stray triple-backtick block in the draft.
- **Draft fixes noticed:**
  - μ₁ must condition on A₀ = a₀.
  - Lemma `lem:attention` / eq `head-bound` are referenced in Appendix A but not defined.
  - The paper spells it "TabFPN" throughout; should be "TabPFN".

---

## 9. Session 2 log (second Mac, 2026-11-11 22:10 → 2026-11-12)

1. **Environment.** Created `sim/.venv` with uv (Python 3.13.15) and installed
   `requirements.txt` exactly (torch 2.15.0 with MPS, tabpfn 9.2.0, …). Token placed in
   `<repo>/.env`; `aipw_sim.load_env()` now also looks there.
2. **`bootstrap.py` written** (spec from the old §7) and smoke-tested at n = 500, B = 3:
   reproduced the session-1 estimate and Tₙ for rep 0 exactly.
3. **Bootstrap pilot**, n = 4000, B = 200, 2 replications (~50 min): bootstrap invalid,
   see §5 and §7.
4. **n = 8000 run**, all five arms, 200 replications, `results/aipw_sim_n8000.csv`.
   Motivation: test the guess that the in-sample SE converges to the MC SD as n grows.
   Result: yes, in-sample SE ÷ oracle SE = 0.957 at n = 8000 (0.910 at 4000); coverage
   96%. Point estimate still matches the oracle. RF no-CF still biased (−0.28*), Tₙ = 10.4.
5. **Simulation section for the paper** (`doc/icml_simulation_section.tex`), iterated:
   short; table without coverage or hybrid; widened to `table*`; n = 8000 column added;
   forest n = 8000 filled in; variance paragraph rewritten around the convergence result.
6. **`make_findings_table.py`** rewritten: reads all raw CSVs, five stacked panels
   (adds SE/SD and Wald coverage), n = 500–8000, tectonic fallback. Rebuilt
   `doc/findings_table.pdf` and checked the render.
7. **`summarize.py` and `doc/simulation.pdf` updated** to n = 500–8000, with a new
   "Standard errors" section (SE/SD and coverage table incl. hybrid, paired SE ratios,
   `se.pdf` figure, bootstrap pilot table). Compiled with tectonic.
8. **Committed and pushed** to `origin/main`.
