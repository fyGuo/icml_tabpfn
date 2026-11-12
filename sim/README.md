# AIPW with TabPFN nuisances, with and without cross-fitting: simulation log

*Work of 2026-11-11 (Fuyu + Claude, claude-opus-5-5). Supports the ICML draft
"Double Machine Learning without Cross-Fitting Using TabPFN"
(`../tabpfn_dml_icml_overleaf (2).pdf`).*

The full write-up with figures is **`doc/simulation.pdf`** (7 pages). This file is the
handoff note: what was done, what was found, how to rerun it, and the **open bootstrap
question** to pick up on another Mac (§7).

---

## 1. Question and bottom line

**Question.** Theorems 4.2–4.3 of the paper claim that if TabPFN is replace-one stable with
α > 1/2 (Condition 1), the AIPW estimator of the ATE needs no cross-fitting. Then
√n(θ̂ − θ₀) → N(0, σ²) with σ² = E m(O; θ₀, g₀)².

**Findings** (n = 500 to 4000, 200 replications per n):

1. **The estimator without cross-fitting is good.** With TabPFN nuisances fit and
   predicted on the full sample, √n·bias is within Monte Carlo error of 0, the same as the
   oracle. √n·SD equals the oracle's, the estimates are normal, and θ̂ ± 1.96·(Monte Carlo
   SD) covers 94.5–95.5% of the time. In each replication the estimate is practically the
   same as the 5-fold cross-fitted one (correlation 0.98–0.99), and it is 2–4× faster.
2. **The in-sample standard error is the problem.** The plug-in influence-function SE,
   sd(φ̂)/√n computed from in-sample nuisances, is 7–25% too small (SE/SD 0.75 → 0.93 as n
   goes 500 → 4000). Wald coverage is 85.5–92.5%.
3. **Hybrid fix.** Use the full-sample point estimate with an SE computed from 5-fold
   cross-fitted nuisances. SE/SD is 0.95–1.03 and coverage is 94.0–95.5% at every n.
   This is checked on the existing runs, since every method was run on the same data.
4. **Random-forest contrast (memorises, not stable).** Without cross-fitting it is
   biased at every n (√n·bias −0.31 to −0.61), its SE is about 0.4× the truth, and Wald
   coverage is 50–68%. Its own-label leakage Tₙ grows like √n (2.6 → 7.4). TabPFN's is
   0.6–0.9 and falls by n = 4000.
5. **Condition 1 is plausible but not established.** TabPFN's replace-one supremum change
   decays at α̂ ≈ 0.60 (mean) / 0.82 (median) for μ̂ and 0.48 / 0.94 for π̂. Random forest
   gives α̂ ≈ 0. The TabPFN changes are heavy-tailed (worst swap ≈ 8× the mean at n = 4000),
   and the largest change is at the replaced point itself. Uniform-in-l
   stability with α = 1 (the value the paper cites from Nagler) is **not** shown.

**Why the estimate survives but the SE does not.** In-sample, TabPFN pulls μ̂(Aᵢ,Lᵢ)
slightly toward Yᵢ, by δᵢ ≈ c(Yᵢ − μ₀).
- **In θ̂** this enters linearly, as δᵢ(1 − A/π) terms. These have mean 0 given (A, L),
  so there is no first-order bias.
- **In σ̂²** it enters squared: (Y − μ̂)² ≈ (1 − c)²(Y − μ₀)². Pulling π̂ toward A shrinks
  the IPW weights in the same way. So σ̂² is biased downward, by an amount that shrinks
  only as fast as the in-sample self-fit does.

Theorem 4.3 is about θ̂ and is supported. The paper needs a separate variance-estimation
result: either a bootstrap, the hybrid cross-fitted SE, or a proof that the plug-in σ̂² is
consistent.

---

## 2. Files

| Path | What |
|---|---|
| `aipw_sim.py` | DGP, learners, AIPW, Monte Carlo loop. Appends one row per (n, rep, arm) to `results/aipw_sim.csv`; **resumable** (skips done rows). |
| `stability.py` | Replace-one experiment for Condition 1 → `results/stability.csv`. |
| `summarize.py` | Tables (`summary.csv`, `summary_table.tex`) and figures (`aipw_sim.pdf`, `qq_tabpfn_full.pdf`, `stability.pdf`). |
| `make_findings_table.py` | Paper-ready `results/findings_table.tex` (table* with √n·bias ± MC half-width, √n·SD, Tₙ) + preview `doc/findings_table.pdf`. |
| `requirements.txt` | Exact package versions. |
| `doc/simulation.tex/.pdf` | Full write-up; `\input`s `results_text.tex`, `results_stability.tex`, and the files in `results/`. |
| `results/aipw_sim.csv` | Raw: 4000 rows = 4 n × 200 reps × 5 arms. Columns `n, rep, seed, arm, est, se, theta0, pi_mse, mu_mse, resid_cov (=Tₙ), secs`. |
| `results/summary.csv` | Per (arm, n): bias, MC SE, √n·bias, SD, √n·SD, mean SE, SE/SD, RMSE, coverage (MC-SD), IF-SE coverage, skew, kurtosis, Shapiro p, Tₙ, nuisance MSEs, secs. |
| `results/se_summary.csv` | Per (arm, n): empirical SD, mean IF SE, ratio, Wald coverage, **including the `hybrid` row**. |
| `results/stability.csv` | Per (learner, n, dataset, swap): `sup_mu, grid_sup_mu, sup_pi, mean_mu, mean_pi`. |
| `results/run_main.log`, `run_stability.log` | Run logs. |

Earlier, related experiment (transportability DGP, super learner vs TabPFN):
`/Users/fuyuguo/Collab_Sinclair/CausalTransPrediction/logit_tv/tabpfn_exp/` (see its `NOTES.md`).

---

## 3. Setup on a new Mac

```bash
cd <copy of ICML_tabPFN>/sim
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# TabPFN weights are licence-gated. Put the token in sim/.env (gitignore it, never commit):
echo 'TABPFN_TOKEN=<your token>' > .env
python -c "import torch; print(torch.backends.mps.is_available())"   # want True
```

- **Token.** `aipw_sim.load_env()` uses the `TABPFN_TOKEN` environment variable if set,
  otherwise `sim/.env`, otherwise the old path on the first Mac.
- **Device.** Chosen automatically (MPS if available, else CPU). Override with
  `TABPFN_DEVICE=cpu|mps|cuda`. TabPFN refuses CPU above about 5000 rows unless
  `TABPFN_ALLOW_CPU_LARGE_DATASET=1`, and is much slower there anyway.
- **Determinism.** Refitting on identical data with the same `random_state` gave
  identical predictions (max difference 0).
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

**TabPFN settings.** `n_estimators=2` (ensemble size), default preprocessing, fixed
`random_state`, on MPS. In the earlier experiment, ensemble sizes 2 and 8 agreed to three
decimals.

**Monte Carlo.** n ∈ {500, 1000, 2000, 4000}, R = 200 per n.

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

The full main run took about 2 h of GPU time plus about 7 min of CPU.

---

## 5. Results

**√n × bias** (±: 95% MC half-width ≈ 0.13; * = excludes 0)

| Method | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|
| Oracle | +0.01 | −0.12 | +0.04 | +0.03 |
| **TabPFN no-CF** | **−0.01** | **−0.11** | **+0.04** | **+0.01** |
| TabPFN 5-fold CF | +0.02 | −0.11 | +0.03 | +0.01 |
| RF no-CF | −0.52* | −0.61* | −0.37* | −0.31* |
| RF 5-fold CF | +0.30* | +0.06 | +0.22* | +0.11 |

**√n × Monte Carlo SD**

| Method | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|
| Oracle | 0.97 | 0.95 | 0.99 | 0.95 |
| **TabPFN no-CF** | **0.92** | **0.92** | **0.99** | **0.93** |
| TabPFN 5-fold CF | 0.94 | 0.93 | 0.99 | 0.94 |
| RF no-CF | 0.91 | 0.98 | 1.10 | 1.00 |
| RF 5-fold CF | 1.48 | 1.26 | 1.32 | 1.20 |

**Standard errors: mean SE ÷ Monte Carlo SD, and 95% Wald coverage**

| Method | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|
| Oracle | 1.00 / 95.0% | 1.00 / 96.0% | 0.95 / 93.5% | 1.01 / 95.0% |
| TabPFN no-CF, in-sample IF SE | 0.75 / 89.0% | 0.79 / 85.5% | 0.81 / 88.5% | 0.93 / 92.5% |
| **Hybrid: no-CF θ̂ + cross-fitted IF SE** | **1.03 / 95.5%** | **1.01 / 95.0%** | **0.95 / 94.0%** | **1.01 / 95.5%** |
| TabPFN 5-fold CF | 1.01 / 95.5% | 1.01 / 95.5% | 0.95 / 93.5% | 1.01 / 95.5% |
| RF no-CF | 0.42 / 50.5% | 0.42 / 52.5% | 0.40 / 55.5% | 0.45 / 68.0% |
| RF 5-fold CF | 0.97 / 94.0% | 1.08 / 96.5% | 0.99 / 94.5% | 1.05 / 96.0% |

**Normality of θ̂.** Coverage of θ̂ ± 1.96·(Monte Carlo SD) is 94.5–95.5% for TabPFN
(both arms) and the oracle, and 90.5–94% for RF no-CF because of its bias. Shapiro–Wilk p
for TabPFN no-CF is 0.30–0.87.

**Paired TabPFN no-CF vs CF.** Correlation 0.977 / 0.986 / 0.991 / 0.993; mean
difference ≤ 0.0013 (≤ 3% of an SD); RMSE ratio 0.98–1.00.

**Leakage Tₙ:** TabPFN no-CF 0.87 / 0.91 / 0.83 / 0.59; RF no-CF 2.61 / 3.69 / 5.21 / 7.37;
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

---

## 6. Reproduce

```bash
cd sim
caffeinate -i -m -s python aipw_sim.py --n 500 1000 2000 4000 --reps 200 --ens 2 --K 5   # ~2 h
caffeinate -i -m -s python stability.py --n 250 500 1000 2000 4000 --datasets 4 --swaps 5 # ~25 min
python summarize.py
python make_findings_table.py
cd doc && latexmk -pdf simulation.tex
```

- **Output file.** `aipw_sim.py` writes `results/aipw_sim.csv` by default. Use
  `--out results/<new>.csv` to avoid appending to the finished file.
- **Run order.** CPU arms (oracle, RF) run in parallel first, then TabPFN arms serially on
  the GPU.
- **Partial runs.** `--arms tabpfn_full` runs a single arm.

---

## 7. OPEN: can the bootstrap fix the SE? (to do on the other Mac)

**Goal.** In each replication, estimate SE(θ̂) and a 95% CI for the **no-CF TabPFN**
estimator by the nonparametric bootstrap with **B = 200**, at **n = 4000**. Then check
SE_boot / SD_MC and coverage, and compare with the in-sample IF SE (0.93 / 92.5%) and the
hybrid (1.01 / 95.5%).

**Procedure for one replication** (data 𝒟ₙ, seed as in `aipw_sim.py` so the datasets match
the existing results):
1. θ̂ = AIPW with TabPFN fit and predicted on 𝒟ₙ. This equals `tabpfn_full` in
   `aipw_sim.csv` for the same (n, rep).
2. For b = 1..B: draw 𝒟ₙ* by sampling n rows with replacement. **Refit both** π̂ and μ̂ on
   𝒟ₙ*, predict on 𝒟ₙ*, compute θ̂*_b by AIPW on 𝒟ₙ*. The whole procedure is
   bootstrapped, not just φ̂: a multiplier bootstrap of φ̂ just reproduces the too-small
   IF SE.
3. Record SE_boot = sd(θ̂*), the normal CI θ̂ ± 1.96·SE_boot, the percentile CI (2.5%,
   97.5% quantiles of θ̂*), and optionally the basic CI 2θ̂ − quantiles.
4. Save one row per replication: (n, rep, seed, est, se_if, se_boot, pct_lo, pct_hi,
   mean_boot, secs). Saving all θ̂*_b separately (e.g. npz) lets you redo the CI later.
   Make it resumable like `aipw_sim.py`.

**Cost.** One no-CF TabPFN fit at n = 4000 takes about 8 s on the M4 Pro, so B = 200 is
about 27 min per replication.

| R | GPU time (no-CF arm only) | MC SE of coverage |
|---|---|---|
| 50 | ~22 h | ~3.1 pts |
| 100 | ~45 h | ~2.2 pts |
| 200 | ~90 h | ~1.5 pts |

Bootstrapping the cross-fitted arm costs about 2.3× more. The oracle and RF arms are
cheap on CPU and can run in parallel. RF no-CF bootstrap is about 5 min per replication on
one core, a useful contrast.

**Suggested plan.** Pilot R = 10 to check timing and wiring. Then R = 50–100 at n = 4000.
If it looks promising, also run n = 1000, where the IF SE fails most (ratio 0.79): about
2 s per fit, so about 7 min per replication.

**Caveat to watch.** A bootstrap sample contains duplicated rows (about 37% of rows
appear 2+ times). TabPFN sees the duplicates in its context, which may *strengthen* the
in-sample self-fit, so the bootstrap distribution may be too narrow as well. Things to look
for and record:
- SE_boot / SD_MC. Below 1 would mean the bootstrap inherits the problem.
- Mean of θ̂* − θ̂ (bootstrap bias).
- Whether Tₙ on bootstrap samples is larger than on the original data.

**Possible alternatives if the plain bootstrap fails:**
- m-out-of-n bootstrap or subsampling without replacement: no duplicates, but needs a
  rescaling by √(m/n).
- A Bayesian or weighted bootstrap: TabPFN has no sample weights, so this would mean
  resampling without exact duplicates.
- The hybrid cross-fitted SE (already shown to work: §5).

**Speed-ups to consider:**
- A CUDA GPU is much faster than MPS for TabPFN.
- `n_estimators=1` (check against 2 on a few replications).
- Predict μ̂ at A = 1 and A = 0 in a single call (already done).

---

## 8. Paper-side notes from this session

- Theorem 4.3 (distribution of θ̂) is supported. **Add a variance-estimation remark**:
  the plug-in σ̂² = ℙₙ m(O; θ̂, ĝ)² is consistent only if ℙₙ{m(ĝ) − m(g₀)}² → 0. Stability
  gives that asymptotically, but in finite samples the in-sample self-fit biases σ̂²
  downward. Recommend the bootstrap (pending §7) or the hybrid cross-fitted SE.
- **Condition 1 as stated** requires a uniform bound over all l and x. The data are more
  consistent with the moment version in Lemma 4.1 (Chen, Syrgkanis & Austern 2022).
  Empirical α is 0.6–0.9, not 1.
- **Longitudinal cross-fitting paragraph** (intro): rewritten in this session with a Python
  demo. To fit μ̂₀ on a fold you need pseudo-outcomes μ̂₁ on that fold. Getting them
  in-sample puts the rows in TabPFN's context; getting them from the other fold leaks that
  fold's Y. A rigorous fix needs nested splits at each time point. Use `listings` with
  `\scriptsize` for the code, and delete the stray triple-backtick block in the draft.
- **Draft fixes noticed:**
  - μ₁ must condition on A₀ = a₀.
  - Theorem 4.3 references `Condition~\ref{condition:dml}`, which doesn't exist.
  - Lemma `lem:attention` / eq `head-bound` are referenced in Appendix A but not defined.
  - The paper spells it "TabFPN" throughout; should be "TabPFN".
