# Training our own histogram transformer (plan)

*Opened 2026-12-14 (Fuyu + Claude). Status: **plan only, nothing implemented or run.** The
user will go through the points one by one. Later sessions log progress as new dated
sections at the end of this file.*

Sources:
- Our paper draft: `../tabpfn_dml_icml_overleaf (8).pdf` ("Double Machine Learning without
  Cross-Fitting Using TabPFN"), §2.3–2.4, Thm 2, App. A.
- Ching, Popescu, Smith, Ma, Underwood & Samworth (2026), ICML, `../2026Ching.pdf`. Code:
  https://github.com/tianyima2000/ICL_LocPol (not yet cloned).

Why train our own: in TabPFN-3.5 the number of output buckets is fixed at 5000 by the
checkpoint (see `../lp_vs_tabpfn/README.md`, 2026-12-14). Merging buckets after prediction
does not test what a model *trained* with K bins does. With our own model, K is a genuine
training choice.

---

## 1. What we would train

### 1.1 Our architecture (paper §2.4, Fig. 2)

- K equal-width bins on [0, 1]: I_k = [(k−1)/K, k/K).
- Branch k sees the context with Y_i replaced by the bin indicator B_ik = 1{Y_i ∈ I_k}:
  D_n^[k] = ((S_i, B_ik))_{i ≤ n}.
- Each branch is a Ching scalar transformer:
  - embedding as in Def. 2;
  - L blocks of linear attention U + UQ(UK)ᵀUV, each followed by a ReLU FFN with skip
    connection (Defs. 3–4);
  - readout of a scalar v_k.
- v_k is clipped to [a₀/K, b₀/K]. Then p̂_k = ṽ_k / Σ_j ṽ_j, and the density is
  f̂_K(y | s) = K Σ_k 1{y ∈ I_k} p̂_k(s).
- Training minimises the empirical cross-entropy (3) over Γ context–query sequences.

### 1.2 What Ching et al. actually trained (§5)

| item | value |
|---|---|
| attention | linear, single head |
| width / FFN width / blocks | d_e = 256, d_ffn = 1024, L = 12 |
| optimiser | AdamW, weight decay 1e-3, cosine LR schedule, 50,000 steps |
| batch | 40 random Fourier functions × 16 sequences = 640 sequences per step |
| task | d = 3, α = 3, σ = 0.01, n ∈ {15, 20, 25, 30, 35} |
| hardware | one A100 (80 GB), about 2.25 h |
| comparator | local cubic + ridge, h and ridge by 5-fold CV; the transformer beats it (Fig. 7) |

Their theory needs only d_e = 2d + 2D + 5 and L = O(log n). The trained model is much
larger than the construction requires.

---

## 2. Points from reading the paper that shape the design

**Point 1. One set of weights can serve every branch.**
- Lemma 6 constructs *one* θ_k that does not depend on the bin index or on K. The model
  class in §2.4, by contrast, gives each branch its own parameters.
- Implementation: run one transformer on K copies of the context. That is just a batch
  dimension, and the parameter count drops by a factor of K.
- Theory to check: with shared weights, the covering entropy H_{Γ,n,K} in Lemma 11 should
  no longer grow like K (perhaps only like log K). That would weaken the requirement on Γ
  in Thm 2 by about a factor of K.
- [ ] Decide: shared or separate weights in the paper's model class?

**Point 2. Clipping blocks the gradient.**
- Wherever v_k is clipped, its gradient is zero, so training can get stuck.
- Smooth version with the same bounds: v_k = a₀/K + (b₀ − a₀)/K · sigmoid(z_k). Outputs stay
  in the bounded simplex Q_K, so Lemmas 7–10 go through unchanged.
- [ ] Check: does the paper need the hard clip anywhere, or is any bounded readout enough?

**Point 3. The simulation prior must satisfy Condition 1.**
- Condition 1 needs c_y ≤ f₀(y | s) ≤ C_y on [0, 1], with f₀ Hölder in (s, y). Y = m(X) +
  Gaussian noise violates this.
- Proposed prior:
  - Y | S = s ~ (1 − λ)·Uniform[0, 1] + λ·TN(m(s), τ², [0, 1]), with TN a normal
    truncated to [0, 1];
  - m is a random Fourier series of smoothness β, as in `../lp_vs_tabpfn/dgp.py`, scaled
    into about [0.2, 0.8];
  - λ = 0.7 and τ = 0.1 as starting values.
- f₀ is known in closed form, so the density error ∫(f̂ − f₀)² dy and the mean error are
  exact.
- [ ] Decide: the prior, and the values of λ and τ.

**Point 4. The mean probably does not lose rate, although the density does.**
- The LP comparator (A.11) is linear in the response. Its implied mean is
  Σ_k mid_k · p_h,k(s), which is exactly an LP fit to Y rounded to its bin midpoint.
- For a smooth f₀(· | s), E[mid(Y) − Y | s] = O(K⁻²). So the mean of the comparator attains
  the usual rate n^(−2β/(2β+d)) once K is moderate.
- So Prop. 1 (mean error ≤ density error) holds but is loose for the mean. The slower rate
  r_n in Thm 2 is a density rate.
- Expected picture:
  - density error is U-shaped in K, with optimum K ≍ n^(1/(2β+d+1)) for β ≤ 1 and
    K ≍ n^(β/(3β+d)) for β > 1 (Table 2);
  - mean error is flat in K once K passes a small value.
- [ ] Check: does this change how Contribution 1 is worded? Should the paper add a mean-rate
  result alongside the density rate?

**Point 5. Theory's K is tiny next to TabPFN's 5000.**
- Example: d = 4, β = 1, n = 8000 gives K ≍ 8000^(1/7) ≈ 4.
- TabPFN has no density problem with 5000 buckets, presumably because its bucket
  probabilities are smoothed across neighbours by what it learned in pretraining.
- Our bins are estimated as separate branches with no such smoothing, so large K should
  hurt them more.
- [ ] Discuss: is that the contrast the paper wants to draw?

---

## 3. Phases

### Phase 0: reproduce Ching on this machine

- Machine: Apple M4 Pro, 48 GB, PyTorch 2.15 with the GPU backend (MPS) in
  `../sim/.venv`.
- Clone their repository into `train_tf/ICL_LocPol/`. Run it at reduced size first (fewer
  steps, smaller width), time it, then scale up.
- Pass check: the transformer trained with squared loss matches or beats a CV-tuned local
  polynomial, as in their Fig. 7.
- Deliverable: a timing table (seconds per step against width, depth, n and batch size).
  This decides whether a laptop is enough.

### Phase 1: build the histogram transformer

- Shared-weight K-branch model, bounded sigmoid readout (Point 2), cross-entropy loss, and
  the mixture prior (Point 3).
- n drawn at random per batch, so one model covers a range of n, as TabPFN does. Also
  check whether a model trained at a single n does better.
- Starting scale:
  - d ∈ {1, 2}, β ∈ {1, 2}, n = 25–400;
  - width 64, 6–8 blocks (theory needs only about 11 at d = 1).
- Pass check: at fixed K, density error falls with n and is close to the LP bin
  comparator (A.11) at its best bandwidth.

### Phase 2: the K experiment (main result)

- Sweep K ∈ {2, 4, 8, 16, 32, 64}, with one model per K, evaluated at
  n ∈ {25, 50, 100, 200, 400}.
- Outcomes, for each (K, n):
  - density error ∫(f̂ − f₀)²;
  - mean error ‖μ̂ − μ₀‖²;
  - each averaged over many test tasks, with Monte Carlo SEs.
- Comparisons:
  1. the LP bin comparator (A.11) at its best and at CV-chosen bandwidth;
  2. LP on Y directly (mean only);
  3. a Ching transformer trained with squared loss on the same prior (mean only);
  4. TabPFN-3.5, with its 5000 buckets summed into our K bins (density and mean).
- What to look for:
  - the U-shape in K at each n, which should be clearest at small n;
  - the drift of the optimal K with n, which theory says is slow (for d = 1, β = 2,
    K ≍ n^(2/7), about 3 → 11 as n goes from 50 to 5000), so it may be hard to see;
  - the slope of mean error in n against n^(−2β/(2β+d)), versus density error against r_n.

### Phase 3: shared versus separate weights, and the amount of pretraining Γ

- Separate weights cost K times as many parameters, and the Γ term in Thm 2 scales with K.
- Vary the number of training steps (Γ = steps × batch) for K ∈ {4, 32}, with both
  weight versions.
- This links to the Γ condition in Thm 2 and to the check under Point 1.

### Phase 4: stability and AIPW without cross-fitting

- Replace-one stability of the trained model: change one context row and record the
  change in predictions. Compare with the LP's closed-form value.
- Use the trained model as the nuisance learner in the `../sim/` AIPW pipeline, with and
  without cross-fitting. This supplies the empirical side of the paper's planned stability
  section (Contribution 2).
- The paper focuses on bounded continuous Y; `../sim/` has binary Y. With K = 2 the
  histogram model is a binary classifier, so it applies there directly.

---

## 4. Decisions for the user

- [ ] **D1. Branch weights.** Shared or separate? Recommendation: shared as the main model
  (it matches Lemma 6 and is much cheaper), separate as the Phase 3 comparison.
- [ ] **D2. Attention.** Recommendation: linear attention for fidelity to the theory, plus a
  softmax-attention variant to stand in for TabPFN.
- [ ] **D3. Scope.** Recommendation: d ≤ 2 and n ≤ 400 to start. Higher d mostly costs more
  pretraining.
- [ ] **D4. Compute.** Is a GPU cluster available? If not, Phase 0 timing decides how far the
  laptop gets us.
- [ ] **D5. Prior.** The mixture prior in Point 3, and the values of λ and τ.
- [ ] **D6. Paper.** Points 1 and 4 may change the model class and the wording of Contribution
  1. Both should be checked against the proofs before the results are written up.

---

### 2026-12-14: prior C for f₀(y | s) written up (`prior.py`, `doc/prior_C.pdf`)

- Point 3 is now proposed as **prior C**, with prior A kept as the location-only control:
  f₀(y | s) ∝ exp{G·tanh(Σⱼ cⱼ(s) √2 cos(πjy) / G)}, where each cⱼ(s) is a random Fourier
  series of smoothness β (as in `../lp_vs_tabpfn/dgp.py`), scaled by ρ·j^(−γ).
- Defaults: J = 8, γ = 1.5, ρ = 0.8, G = 1.5. Condition 1 holds with c_y = e^(−2G) and
  C_y = e^(2G). The observed range over 100 tasks (d = 1) is 0.13–3.19.
- Targets come from a 6401-point y grid: bin probabilities for any K dividing 6400, the mean,
  and the density error. Sampling is by rejection from U[0, 1], accepting about 27% of
  proposals.
- Sampler check: 400k draws at one s in each of 4 tasks match the exact bin probabilities
  (max |z| 2.55 over 64 bins).
- The NumPy sampler is too slow at d = 4 (25 s per 640 × 400 batch); port it to torch
  before pretraining.
- Rebuild: `../sim/.venv/bin/python make_prior_doc.py` (figures in `doc/figs/`, numbers in
  `doc/prior_numbers.tex`, compiled with tectonic).
- Open choices are listed in §8 of the PDF.

### 2026-12-16: Step 1 of prior C is now a random wavelet series (`wavelets.py`, `prior.py`)

- Decision (Fuyu): generate the Hölder-β functions mⱼ(s) as in Liu, Mukherjee, Newey &
  Robins (arXiv 1705.07577, App. E.1), replacing the random Fourier series. Copies of that
  paper and of McGrath & Mukherjee (arXiv 2212.14857, App. K.1, the tent-function version)
  are in `../refs/`.
- Construction: periodised tensor-product db6 wavelets on [0, 1]^d. Every level-j
  coefficient is ±2^(−j(β+d/2)), with only the sign random. So the B^β_∞∞ norm is the same for
  every draw, which is Hölder-β for non-integer β < 2.19 (Hölder–Zygmund at integer β).
  The coarse layer at level j₀ includes scaling functions. Then mⱼ is centred and scaled to
  ∫mⱼ² = 1, exactly, from the coefficients.
- Levels: j₀ = 2, 1, 0, 0 and jmax = 12, 6, 4, 3 for d = 1–4 (8–16 coarse signs, 4096
  finest cells). With j₀ = 2 the broadest features have width ≈ 1/4 in every task; open.
- `wavelets.py` builds db6 from scratch (spectral factorisation + cascade; PyWavelets is not
  in the venv). The filter matches PyWavelets' db6 to 5e-13, and the periodised basis is
  orthonormal to 4e-7.
- Checks (in the PDF): the fitted exponent of sup second differences is 0.44/0.87/1.24/1.51
  for β = 0.5/1/1.5/2 at the default levels, and 0.47/0.95/1.40/1.74 with jmax = 17. So it
  tends to β, but sits below β at visible scales for β ≥ 1.5. db8 gave nearly the same
  values (checked by hand, not in the PDF). The sampler check at 4M draws: max |z| 3.09 over
  64 bins, χ² per task 12–18 on 15 df.
- Speed (NumPy): 0.9 s per 640 × 400 batch at d = 1, 7.5 s at d = 2. The cost grows like
  11^d per level, so d ≥ 3 needs the torch port or grid tabulation. The sampler now computes
  cⱼ(s) once per row rather than once per rejection round.
- `doc/prior_C.pdf` was rebuilt (new Fig. 1 shows m₁ for three tasks). Prior A now uses the
  Step 1 function. `../lp_vs_tabpfn/dgp.py` (the regression DGP) is unchanged.

### 2026-12-16 (later): prior C in PyTorch, PyWavelets, β ∈ {1, 2}

- Decisions (Fuyu):
  - use PyWavelets for the db6 tables;
  - use PyTorch, since training will be in torch;
  - β ∈ {1, 2}: Hölder–Zygmund at integer β is fine.
- j₀ (coarsest level) is still open; Fuyu will answer.
- `wavelets.py` (own db6 cascade) was removed. `pywavelets==1.10.0` is installed in
  `../sim/.venv` and added to `../sim/requirements.txt`. The table level is 16; its error
  against the exact cascade shrinks 4× per 2 levels.
- `prior.py` is now torch:
  - `PriorC(d, β, device, dtype).draw(T, generator)` gives T tasks at once, as a `Tasks`
    object with `.coef/.density/.mean/.bin_probs/.sample(n)`, all of shape (T, n, ...);
  - `DensityTask(d, β, rep)` is the seeded single task, NumPy in and out, float64 on the CPU,
    with the same signs as before.
- Evaluation: coarse levels (2^j ≤ 64) merge all wavelet types into one tensor with axes over
  (φ shifts, ψ shifts) and contract it with chained `bmm`; finer levels gather the 11 active
  shifts.
- Checks:
  - c_j matches the earlier NumPy version to about 1e-4 (table difference);
  - float32 on MPS matches float64 on the CPU to 4e-6;
  - ∫c_j = 0 and RMS = amp_j to 2e-6;
  - the MPS sampler at 4M and 16M draws shows no bias (χ² on 15 df did not grow with N).
- Speed on MPS, one batch of 40 tasks × 6400 rows (Ching's 640 × 400), float32: 0.15, 0.21,
  0.36 and 0.88 s for d = 1, 2, 3, 4. Ching's whole training step was about 0.16 s, so
  d ≥ 3 may need sampling to overlap with training (e.g. a background worker).
- Later the same day, Fuyu kept the default levels (j₀ = 2, 1, 0, 0; jmax = 12, 6, 4, 3 for
  d = 1–4). The sampler is now considered ready for pretraining. `doc/prior_C.pdf` was updated
  to match: j₀ is marked decided, and figure placement and page breaks are fixed. The open
  choices in §8 are J, γ, ρ and G; β fixed or drawn per task; ρ and γ drawn per task; and the
  design density.
- All prior C choices are now settled (Fuyu, 2026-12-16):
  - J = 8, γ = 1.5, ρ = 0.8, G = 1.5 as proposed;
  - β ∈ {1, 2}, fixed within a pretraining run (one model per β);
  - ρ and γ fixed, not drawn per task;
  - design S ~ U[0, 1]^d.
  §8 of `doc/prior_C.pdf` is now "Decisions". This settles D5 (prior C is the main prior;
  prior A is the location-only control).

---

## 5. Experiment 1 (plan, 2026-12-16): K = 20 separate transformers, β = 2, d = 1, n = 2500

*Status: plan only. Section 5.1 is Fuyu's plan as stated. Sections 5.2–5.4 are Claude's check
of it against the paper draft (§2.3–2.4, Conditions 1–3, Thm 2) and Ching et al.*

### 5.1 The plan

1. **Prior C**, with β = 2 and d = 1 fixed (one pretraining run). Context size n = 2500.
2. **Pretraining data, drawn once and then fixed.**
   - Γ = n log³(en) tasks.
   - Each task gets a fresh f₀, a context D_n = {(S_i, Y_i)}, i ≤ n, and a query
     (S_{n+1}, Y_{n+1}). All S are U[0, 1].
   - The same fixed data trains every branch, in every epoch.
3. **K = 20 bins, with 20 separately parametrised Ching-style branches**, trained *jointly*
   (decision E1).
   - Branch k sees D_n^[k] = {(S_i, 1{Y_i ∈ I_k})} and the query S_{n+1}.
   - It outputs v_k, an estimate of p_{0,k}(S_{n+1}).
4. **Combine as in the paper (Fig. 2):** clip v_k to [a₀/K, b₀/K], normalise
   p̂_k = ṽ_k / Σ_j ṽ_j, and set f̂_K(y | s) = K Σ_k p̂_k 1{y ∈ I_k}.
5. **Loss and clip (decided 2026-12-16, E1 and E2).**
   - Train all 20 branches together by the joint empirical cross-entropy (3): the paper's
     estimator, covered by Thm 2.
   - The clip sits inside the model as a smooth bounded readout,
     ṽ_k = a₀/K + (b₀ − a₀)/K · sigmoid(z_k), with [a₀, b₀] = [0.04, 21].
   - Under prior C, c_y = e^(−3) ≈ 0.0498 and C_y = e³ ≈ 20.1, so Condition 2
     (a₀ < min(c_y, 1), b₀ > max(C_y, 1)) holds.
   - Initialise the readout bias at z = logit((1 − a₀)/(b₀ − a₀)) ≈ −3.04, so that training
     starts from ṽ_k = 1/K, the uniform density.

### 5.2 The numbers

| quantity | value |
|---|---|
| log³(en) at n = 2500 | 687 |
| Γ = n log³(en) | **1.72 M tasks** |
| Thm 2 requires Γ ≥ C_Γ K r_n⁻¹ log³(en) (K = 20, r_n = n^(−4/7) = 0.0114) | 1.20 M × C_Γ, so the plan meets it if C_Γ ≤ 1.4 |
| theory's K ≍ n^(β/(3β+d)) = n^(2/7) | 9.4 (× an unknown constant); K = 20 is fine, and 20 divides 6400, so the targets are exact |
| theory's h ≍ n^(−1/7) | 0.33 (× a constant; only for the LP comparator) |
| data on disk, float32 (S, Y) × (n + 1) rows | 34 GB (1.5 TB free) |
| data generation, MPS (0.15 s per 256k rows) | ≈ 45 min |
| widths the theory prescribes (p = 1, D = 2) | d_e⁽⁰⁾ = 11, d_ffn⁽⁰⁾ = 270, L = ⌈log(en)⌉ = 9 |

Training cost is per branch, for one pass over the 4.3 × 10⁹ tokens. The 4 TFLOP/s for this
laptop's GPU is a rough guess, to be measured in a pilot:

| model (d_e, d_ffn, L) | FLOPs per branch-epoch | per branch | all 20 branches |
|---|---|---|---|
| Ching's trained size (256, 1024, 12) | 2.6 × 10¹⁷ | ≈ 18 h | ≈ 15 days |
| middle (64, 256, 8) | 1.1 × 10¹⁶ | ≈ 0.8 h | ≈ 0.6 days |
| theory size (11, 270, 9) | 1.5 × 10¹⁵ | ≈ 0.1 h | ≈ 0.1 days |

### 5.3 Problems found

**P1. Separate training does not match the paper's loss. RESOLVED (E1): train jointly
with (3).** The discussion is kept below for the record.
- Thm 2 and Condition 3 are about the minimiser of the *joint* cross-entropy (3). Its loss
  for bin k is −log(ṽ_k / Σ_j ṽ_j), which couples all K branches through the normaliser.
  So the branches cannot be trained one at a time with loss (3).
- To train them separately, each branch needs its own loss. The natural one is Ching's
  squared loss on the indicator: Σ_γ {1(Y^γ_{n+1} ∈ I_k) − v_k(D_n^[k],γ, S^γ_{n+1})}².
  Its target is E[1(Y ∈ I_k) | S = s] = p_{0,k}(s), so each branch is exactly Ching's
  in-context regression with a Hölder-β regression function. The paper already motivates
  the branches this way (§2.4).
- Theory for that version:
  - Ching's theorem applies to each branch. It needs only Γ ≳ n^(2β/(2β+d)) log³n
    ≈ 0.36 M, which 1.72 M covers. One caveat: Ching assume the noise ε comes from one fixed
    distribution, whereas here B − p is Bernoulli and depends on the task.
  - Clipping into an interval that contains p_{0,k}, then normalising, is Lipschitz. So
    K‖p̂ − p₀‖² ≲ K Σ_k (v_k − p_{0,k})², which gives a short new lemma in place of
    Lemmas 7–11.
  - This changes Thm 2 and Condition 3 in the paper; it is not covered as they stand.
- Practical point: train on K·1(Y ∈ I_k), not on 1(Y ∈ I_k). The target is then the
  bin-average density (about 1), not about 0.05, which is better scaled for optimisation,
  and the clip becomes [a₀, b₀] directly.
- The alternative is to keep the paper's estimator: one model with K = 20 separately
  parametrised branches, trained jointly with (3). It is still one training run, with the
  branches as a batch dimension.

**P2. Where to put the clip. RESOLVED (E2): a smooth bounded readout inside the model,
[a₀, b₀] = [0.04, 21].** The options are kept below for the record.
- What it must do:
  - keep ṽ_k > 0, so that the normaliser and the log in (3) are defined;
  - satisfy Condition 2: a₀ < min(c_y, 1) and b₀ > max(C_y, 1).
- Under prior C (G = 1.5), c_y = e^(−3) ≈ 0.0498 and C_y = e³ ≈ 20.1 are *guaranteed*.
  So a₀ = 0.04 and b₀ = 21 (density scale, i.e. v_k ∈ [a₀/K, b₀/K]) always contain the
  truth.
- With squared-loss branches (P1), recommended:
  - train unclipped;
  - clip once, at prediction, before normalising.
  - Why: projecting onto an interval that contains the true value never increases the
    error, so the clip can only help. The clip can be studied *after* training without
    retraining: compare [0.04, 21] with tighter, data-based clips such as [0.1, 4] (the
    observed range of f₀ over 100 tasks is [0.12, 3.24]), and report how often each one
    binds.
- With joint cross-entropy, the clip has to be inside the model during training. A hard
  clip then has zero gradient where it binds (Point 2), so use the smooth version
  ṽ = a₀/K + (b₀ − a₀)/K · sigmoid(z), which has the same bounds.

**P3. Compute: Ching's model size is out of reach on this laptop.**
- At Ching's size (256, 1024, 12), one pass over the data is about 15 GPU-days for the 20
  branches.
- Activations for one batch of 640 sequences × 2501 tokens would be about 98 GB, against
  48 GB of memory.
- The theory size (11, 270, 9) or a middle size (64, 256, 8) costs hours, not weeks.
- Theory-sized widths are faithful to the theorem but may be hard to train, given that
  Ching trained a much larger model. This needs a pilot run.

**P3 measured (2026-12-16).**
- Setup: Apple M4 Pro GPU (MPS); a benchmark model with K = 20 linear-attention branches in
  one module (branch as a batch dimension), the smooth readout and the joint cross-entropy;
  n = 2500, full training steps (forward + backward + AdamW).
- Script: scratchpad `bench_tf.py`, to move into `train_tf/` when training is built.

| model (d_e, d_ffn, L) | batch | s / step | sequences / s | one pass over 1.72 M | GPU memory |
|---|---|---|---|---|---|
| theory (11, 270, 9) | 16 | 1.19 | 13.4 | 36 h | 12 GB |
| theory (11, 270, 9) | 64 | 6.0 | 10.6 | 45 h | 46 GB |
| middle (64, 256, 8) | 16 | 0.91 | 17.6 | **27 h** | 18 GB |
| middle (64, 256, 8) | 32 | 1.81 | 17.7 | 27 h | 39 GB |
| middle, bf16 autocast | 16 | 1.01 | 15.8 | 30 h | 17 GB |
| Ching (256, 1024, 12) | 2 | 1.55 | 1.3 | 370 h (15 days) | 16 GB |

- The middle model runs at about 2 TFLOP/s; the guess in 5.2 was 4.
- The theory-sized model is *slower* than the middle one: 11-wide matrices use the GPU
  badly.
- bf16 does not help on MPS.
- So on this laptop one pass over Γ = 1.72 M at n = 2500 takes about a day at best. Several
  passes take about a week, and Ching's size is out of reach.

**P4. n = 2500 is far beyond what Ching trained (n ≤ 35).**
- Linear attention sums over all n context rows, so its output grows like n. Divide the
  attention by n, or the effective learning rate changes with n. Ching's code needs
  checking for this.
- Whether these models learn the local-polynomial behaviour in context at n = 2500 is not
  known. Pilot first at a small Γ (e.g. 20k tasks) to check that training works and to
  measure time per step.

**P5. "Fix the pretraining data."**
- The theory's estimator is an ERM over a fixed set of Γ sequences, so several epochs over
  the same data is right. Ching instead drew fresh data every step (32 M sequences in all).
- With fixed data, watch for overfitting on held-out tasks.
- Two ways to fix the data:
  - store it: 34 GB, simple, and it keeps Y continuous so other K can be used later;
  - store only per-task seeds and regenerate identically: cheap on disk, about 45 min per
    regeneration.
- One query per task (as in Ching) uses only 1 of the 2501 labelled rows per sequence.
  Several queries per context would add label information at almost no compute cost, but
  they are not independent sequences in the theory's sense. That is an option, not part of
  the plan.

**P6. Smaller points.**
- Evaluation needs to be defined: fresh test tasks and test queries; density ISE split as
  in Lemma 3 (K‖p̂ − p₀‖² plus binning error, both exact under prior C); the mean error; and
  the LP bin comparator (A.11) at its best bandwidth. To show a trade-off in K, more than
  one K is needed eventually; this run gives only K = 20.
- Paper typo: in Def. 2 the first row of the embedding pads with 0_{d_e−K−d−1}, but the
  other rows pad with 0_{d_e−d−2}.
- The 20 separate branches can be trained in one process as batched weights
  (`torch.func.stack_module_state` + `vmap`), on the same data loader.

### 5.4 Decisions needed

- [x] **E1. Loss.** Joint cross-entropy (3) over all 20 branches: the paper's estimator.
  The branches are separately parametrised and run in one model, with the branch as a
  batch dimension.
- [x] **E2. Clip.** A smooth bounded readout ṽ_k = a₀/K + (b₀ − a₀)/K · sigmoid(z_k) inside
  the model, with [a₀, b₀] = [0.04, 21] and the bias initialised at the uniform density.
- [ ] **E3. Model size.** Theory (11, 270, 9), middle (64, 256, 8), or Ching (256, 1024, 12)?
- [ ] **E4. Compute.** This laptop (feasible for theory or middle size), or a GPU cluster
  (needed for Ching's size)?
- [ ] **E5. Data.** Store on disk (34 GB), or store seeds and regenerate?
- [ ] **E6. Pilot.** A small-Γ run (e.g. 20k tasks, n = 2500) before the 1.72 M run, to time
  it and check that training works.

### 5.5 Decision (2026-12-16): pilot at n = 2500, Γ = 20,000 tasks

- **Data:** 20k tasks × 2501 rows, about 0.4 GB in float32. Drawn once and stored.
- **Time:** one pass takes about 19 min with the middle model (17.6 sequences/s, measured).
- **Caveat:** Γ = 20k gives only 20k labelled queries for about 7 M parameters (20 branches).
  The pilot tests whether training works and how long it takes; it is not a final accuracy
  result.

### 5.6 Structure of each branch (proposed for the pilot; middle size)

Branch k = 1, …, 20 has its own parameters. All branches see the same S and differ only in
the label column.

1. **Input:** n + 1 = 2501 rows. Context row i is (S_i, 1{Y_i ∈ I_k}). The query row is
   (S_{n+1}, 0) with a query flag.
2. **Embedding (Ching Def. 2.4, fixed, no parameters):** row i ↦ (s_i, label_i, 0, …, 0,
   flag_i) ∈ R^64, with flag = 1 on the query row only.
3. **L = 8 blocks**, each Block = FFN ∘ Attn (Ching Defs. 2.1–2.3):
   - Attn: U ← U + (1/n) · UQ (UK)ᵀ UV. This is single-head *linear* attention: no
     softmax, no layer norm. Q, K, V are 64 × 64.
   - FFN: U ← U + ReLU(U W₁ + b₁) W₂ + b₂, applied to each row, with W₁ 64 × 256 and
     W₂ 256 × 64.
4. **Readout:** z_k = U[query row, label slot], the entry Ching reads (Read, Def. 2.4).
   Then ṽ_k = a₀/K + (b₀ − a₀)/K · sigmoid(z_k), with [a₀, b₀] = [0.04, 21] (E2).
5. **Combine (joint across branches):** p̂_k = ṽ_k / Σ_j ṽ_j, and the loss is
   −log p̂_{bin(Y_{n+1})} (eq. (3), E1).
6. **Size:** 45,376 parameters per block, 363k per branch, 7.26 M in all.
7. **Optimiser (Ching):** AdamW, weight decay 1e-3, cosine learning-rate schedule. The
   learning rate is not given in Ching's paper (check their code) and needs a short tuning
   run.

Departures from Ching's definitions, to confirm:
- **(a) The 1/n in attention.** Ching's Attn is Z + ZQ(ZK)ᵀZV, with no scaling. At n = 2500
  the sum over rows makes this term about 2500 times larger than its inputs. 1/n only
  rescales V, so the function class is unchanged; only the parameter bound B changes.
- **(b) Uniform start.** Initialise b₂ of the last block, at the readout coordinate, to
  logit((1 − a₀)/(b₀ − a₀)) ≈ −3.04, so that training starts at ṽ_k = 1/K. This needs no
  extra parameter.
- **(c) The timing benchmark differs slightly** (a learned 3 → 64 embedding, no b₂, query
  row excluded from keys). The compute cost is the same; the pilot follows the list above.

### 5.7 Decision (2026-12-16): growing Γ by retraining on all data so far (option (b))

- Data comes in chunks of 20k tasks (chunk j drawn from seed j and stored).
- At stage j, start from model M_{j−1} and train on *all* chunks 1..j until the held-out
  loss levels off. This approximates the empirical risk minimiser for Γ_j = 20k·j, the
  estimator in Thm 2.
- For now only stage 1 is run (Γ = 20k), with the theory-width model and a 64-wide check
  model. Ching's large size is not run.

### 5.8 Test set generated (2026-12-16): `data/test.pt`

- `make_data.py test` writes 10,000 tasks from prior C (β = 2, d = 1, n = 2500), seed
  9_000_001, generated in float64 on the CPU in 27 s. The file is 0.46 GB.
  `train_tf/data/` is git-ignored, since every dataset is reproducible from its seed.
- Contents:
  - S, Y: (10000, 2501), float32. Rows 1..2500 are the context; row 2501 is the query.
  - f0_query: f₀(· | S_query) on the 6401-point y grid, so any K that divides 6400 can be
    evaluated later.
  - p0_query_K20 (exact bin probabilities) and mu0_query.
- Checks:
  - Σp₀ = 1 to 4e-16 and ∫f₀ = 1 to 2e-9.
  - Query bins against the mean of p₀: χ² = 8.5 on 19 df.
  - Y_query − μ₀ has mean 0.0001 (s.e. 0.0026).
  - Regenerating from the seed gives identical data.
- **The ceiling for training.** The cross-entropy of the true p₀ at K = 20 is 2.834 nats,
  against log 20 = 2.996 for the uniform guess. A trained model's test cross-entropy
  should land between the two, and the whole learnable gain is 0.16 nats.
- Training chunk j: `make_data.py train j` (20k tasks, seed 1_000_000 + j, no targets).

### 5.9 How Ching et al. train and stop (read from their code, 2026-12-16)

Source: `ICL_locpol.py` in github.com/tianyima2000/ICL_LocPol (main branch), read through
the web. It is not cloned.

- **No early stopping and no checkpoint selection.**
  - A fixed budget of 50,000 steps.
  - The learning rate is 3e-4: linear warm-up over 2,000 steps, then cosine decay to 0 at
    step 50,000.
  - The final model is the one reported.
- **Fresh data at every step:** 40 functions × 16 sequences, never reused, so overfitting
  cannot happen.
- **Validation:** a new validation batch is drawn every 20 steps and only *logged*; it is
  never used for a decision.
- **Other settings:**
  - AdamW, weight decay 1e-3, gradient-norm clipping at 1.0.
  - Checkpoints every 5,000 steps, with model, optimiser and RNG state.
  - A **curriculum**: d = 1 for steps 0–499 (β = 3.5), then d = 2, then d = 3; n = 16 at
    first, with longer sequences added in stages up to n = 36 from step 20,000.
- **The code's model differs from the paper's Definitions 2.1–2.4:**
  - pre-LayerNorm blocks;
  - GELU instead of ReLU in the FFN;
  - a learned linear embedding (5 inputs → 256) instead of the fixed one;
  - a learned linear readout at the query row instead of reading entry (n+1, d+1);
  - attention scaled by 1/√d_head = 1/16, with no 1/n.
  - The paper's definitions are a theory device; the trained model is a standard pre-LN
    transformer with linear attention.
- **What this means for us:**
  - Because our Γ is fixed, overfitting *is* possible, unlike for Ching.
  - The estimator in Thm 2 is the ERM, so a theory-faithful run trains to a fixed budget
    long enough that the training loss levels off (cosine to 0), like Ching. Early
    stopping would add regularisation that is not in the theory.
  - The validation set is then for diagnosis (detecting over- or under-fitting), not for
    choosing a stopping point.
  - Open: whether our branches follow the paper's definitions (no LayerNorm, ReLU, fixed
    embedding) or Ching's code (pre-LN, GELU, learned embedding and readout). The code's
    choices are probably what make training work in practice.

### 5.10 Decisions (2026-12-16): at most 10 epochs; validation set `data/val.pt`

- **Epoch cap:** at most 10 epochs per training stage.
- **Validation set:** `make_data.py val` writes 2,000 fresh tasks (seed 8_000_001) from the
  same prior, with exact targets (p₀ at K = 20, f₀ on the y grid, μ₀). It is 0.09 GB, takes
  5 s, and shares no tasks with the test set. On it, the cross-entropy of the true p₀ is
  2.823, against 2.996 for the uniform guess.
- **Metric:**
  - Primary: KL(p₀ ‖ p̂) at the validation queries, computed from the exact p₀ rather than
    the one sampled Y_query.
  - Also logged: K‖p̂ − p₀‖², |μ̂ − μ₀|², and the one-sample cross-entropy (comparable with
    the training loss).
- **Why this metric** (measured on the test set with a stand-in estimator):

  | metric | SD per task | SE at 2,000 tasks | SE of a paired difference |
  |---|---|---|---|
  | one-sample cross-entropy | 0.27 | 0.006 | 0.0006 |
  | KL(p₀ ‖ p̂) | 0.031 | 0.0007 | 0.0001 |

  Scoring against the exact target is about 3.4× less noisy, and comparing epochs on the
  same tasks is about 10× less noisy again.
- **Use:**
  - Evaluate after every epoch, and keep the checkpoint with the lowest validation KL
    (over epochs 1..10) as the stage's model.
  - The test set is used once per final model.
  - The same validation set is kept for all later stages (Γ = 40k, 60k, …), so the models
    are compared on identical tasks.

### 5.11 Decisions (2026-12-16): the paper's architecture, width 11

- **Branches follow the paper's Definitions 2–4** (and Ching's paper Defs. 2.1–2.4), not
  Ching's code:
  - the fixed embedding (s, label, 0, …, 0, query flag);
  - linear attention U + (1/n) UQ(UK)ᵀUV, with no LayerNorm;
  - a ReLU FFN with biases;
  - readout of entry (query row, label slot);
  - then the smooth bounded clip, normalisation, and the joint cross-entropy.
- **Width from our paper's rule p = max{1, ⌈β⌉ − 1} = 1:** D = 2, d_e = 11, d_ffn = 270,
  L = ⌈log(en)⌉ = 9 blocks: 6,584 parameters per block, 59k per branch, 1.19 M for all 20.
- Still to note in the paper: Ching's results assume degree p = ⌈α⌉ (≥ α); our p = 1 at
  β = 2 needs a justification (see the chat of 2026-12-16).
- The 64-wide check model is optional; it was not requested.

### 5.12 Pilot launched (2026-12-16): `runs/pilot_w11`

- **Code:**
  - `model.py`: the paper's K-branch transformer at width 11, 1,185,120 parameters.
  - `train.py`: joint cross-entropy; AdamW (lr 1e-3, untuned; weight decay 1e-3);
    gradient clipping 1.0; 500 warm-up steps, then cosine to 0 over 10 epochs.
  - `plot_training.py`: training curves.
- **Data:** chunk 1 (20k tasks), batch 16, so 1,250 steps per epoch and 12,500 in all.
- **Measured timing (MPS):**
  - 1.18 s per step, i.e. 25 min per epoch and 4.1 h of training;
  - about 8.5 s per 500-task validation check (every 250 steps) and about 35 s per
    full-validation pass (each epoch);
  - **about 4.3 h in all.**
- **Initial state:** near-uniform (bin probabilities 0.040–0.060); validation KL 0.177
  = KL(p₀ ‖ uniform).
- **Running command:** `../sim/.venv/bin/python train.py --name pilot_w11 --chunks 1`,
  with stdout in `runs_pilot_w11_stdout.txt`.
- **Curves at any time:** `../sim/.venv/bin/python plot_training.py pilot_w11` →
  `runs/pilot_w11/curves.png`.

### 5.13 First pilot diverged; pre-LayerNorm added (2026-12-16)

- **What happened:** `runs/pilot_w11` (the paper's architecture, no LayerNorm, lr 1e-3)
  stopped at step 245 of 12,500 with a non-finite loss. The training cross-entropy had
  stayed at about 3.0 (the uniform level, log 20 = 2.996), then became erratic once the
  learning rate passed about 3e-4 during warm-up.
- **Cause, reproduced at n = 500:**
  - The largest activation grows with depth and with training: 4.4 after block 9 at
    step 100, and 3.6 / 6.6 after blocks 8 / 9 at step 200.
  - The run then fails at step 263. A rerun at lr 3e-4 also failed, at step 474.
  - The linear attention U + (1/n)·UQ(UK)ᵀUV is cubic in U, so without a normalisation
    the growth feeds on itself.
- **Decision (Fuyu):** add pre-LayerNorm to every block, as in Ching et al.'s
  `ICL_locpol.py`:
  - the attention reads LN₁(U) and the FFN reads LN₂(U);
  - each LayerNorm has its own gain and bias per branch and block, initialised to 1 and 0;
  - the residual stream itself is not normalised;
  - everything else is unchanged: the fixed embedding, ReLU, the 1/n average, reading
    entry (query, label), the smooth clip and the joint cross-entropy.
- **Parameters:** 1,185,120 + 4·9·20·11 = 1,193,040.
- **For the paper:** the trained model is the paper's class plus LayerNorm. Theorem 2's
  approximation construction (no LayerNorm) is not literally the class being trained.
  Ching et al. have the same gap between their theory and their code.

### 5.14 Short checks with LayerNorm; 64 query rows per task (2026-12-16)

- **LayerNorm short checks** (n = 500, batch 16, one query per task, 1,500 steps): both
  runs were stable, but neither learned.

  | lr | outcome |
  |---|---|
  | 1e-3 | validation KL 0.29 → 0.43, then exactly uniform (0.175) from step 600; gradient norm 0.01 |
  | 3e-4 | validation KL 0.20–0.30, ending at 0.174 (uniform); gradient norm 0.14 |

- **Diagnosis:**
  - 16 query labels per step is too weak a signal: the possible gain over the uniform
    guess is about 0.17 nats per query, about the same size as the batch noise.
  - The output has a flat trap: if every branch's readout saturates high, p̂ is exactly
    uniform and the gradient vanishes.
  - Ching gets 640 labelled sequences per step, but their contexts have 16–36 rows.
    Ours have 2,500, so 640 tasks per step would take about 47 s per step (about 160 h).
- **Decision (Fuyu): 64 query rows per training task.**
  - `make_data.py train j` now draws n + 64 rows: rows 1..2500 are the context, rows
    2501..2564 are queries. The chunk is 0.41 GB; Γ still counts tasks (20k).
  - The test and validation sets keep one query per task.
  - In `model.py`, keys and values come from the n context rows only, so each query is
    processed exactly as the single query of the paper's estimator. Checked: predictions
    agree to 6e-17 with running each query on its own.
  - Small departure: Definition 3 also lets the one query row enter the key/value sum (a
    1/n term). Here it does not.
  - In `train.py`, the loss is the cross-entropy averaged over 16 tasks × 64 queries,
    i.e. 1,024 labels per step. It is unbiased for the same population risk as (3), with
    much less noise.

### 5.15 First full pilot stopped at epoch 2; relaunched with K = 10 and starting weights 0.3 (2026-12-16)

- **`runs/pilot_w11`** (K = 20, Q/K/V start SD 0.1, lr 3e-4, 64 queries per task;
  1.50 s per step, i.e. 31 min per epoch):
  - flat at the uniform output (training CE = log 20) for about 1,500 steps, then a
    small, slow gain;
  - full-validation KL 0.1698 at epoch 1 and 0.1642 at epoch 2, against 0.1675 for
    uniform; stalled again after step 2,000;
  - stopped by decision (Fuyu); `best.pt` is epoch 2.
- **LP comparator** (`eval_lp.py`, Appendix A.3, local linear, clipped and
  renormalised), test KL against the 20-bin truth:

  | | h = 0.327 (Theorem 2) | tuned h |
  |---|---|---|
  | K = 20 | 0.084 | 0.049 (h = 0.15) |
  | K = 10 | 0.076 | **0.029** (h = 0.1) |

  For K = 10, each probability is split evenly over its two 20-bin halves. K = 10 is
  better on every metric, consistent with Theorem 2's K ≍ n^(2/7) ≈ 9.4. Full grid in
  `results/lp_K10_K20.csv`.
- **Decision (Fuyu): K = 10 and Q/K/V starting SD 0.3** (about 1/√d_e, the usual
  default), without short checks.
  - Why: the attention's dependence on the context is a product of three matrices, so a
    small start gives a long plateau, with escape time roughly proportional to 1/(start
    size).
  - `train.py` has new options `--K` and `--qkv-std`.
  - Validation metrics are always scored against the 20-bin truth, with coarse
    probabilities split evenly; 'ce' is at the model's own K.
- **Run:** `runs/pilot_K10_w03` (lr 3e-4, 10 epochs, the same chunk 1); live figure at
  `runs/pilot_K10_w03/curves.png`.

### 5.16 Pilot `runs/pilot_K10_v0` finished; test set; five fixed densities (2026-12-16)

- **Run:** K = 10; Q and K start at SD 0.3, V at 0 (so the attention adds nothing at the
  start); lr 3e-4; 10 epochs on chunk 1 (20k tasks, 64 queries each).
  - 0.69 s per step; 2.57 h in all.
  - No collapse: an earlier run with V also at 0.3, `runs/pilot_K10_w03`, saturated every
    readout (z between 11 and 28) and output exactly uniform, so it was stopped.
- **Full-validation KL by epoch:** 0.1667, 0.1587, 0.1421, 0.1163, 0.1039, 0.0865, 0.0792,
  0.0750, 0.0709, **0.0697**. The best is epoch 10, which is `best.pt`.
- **Test set** (10,000 tasks; `eval_test.py` → `runs/pilot_K10_v0/test_eval.csv` and
  `test_curves.png`). Only epochs 7–10 were saved (copied as they finished); `train.py`
  now keeps every epoch.

  | test set | KL | density MSE | mean MSE |
  |---|---|---|---|
  | transformer, epoch 10 | **0.0699** | 0.137 | 0.0034 |
  | LP K=10, h = 0.327 (Thm 2) | 0.0762 | 0.147 | 0.0082 |
  | LP K=10, h = 0.1 (tuned on validation) | 0.0293 | 0.056 | 0.0011 |
  | uniform | 0.1674 | 0.337 | 0.0208 |

- **Five fixed densities** (`fixed_tasks.py`; data `data/fixed_tasks.pt`, seed
  7_000_001):
  - Design: 50 replications per density, each with 2,500 context rows and 2,500 query
    rows; exact targets at every query.
  - Results: `results/fixed_compare_pilot_K10_v0.{csv,png}`. Table entries are the mean
    KL over 50 replications, with transformer wins out of 50 in brackets.

    | f₀ | transformer | LP h = 0.327 (Thm 2) | LP h = 0.1 (prior-tuned) | LP h* tuned for this f₀ |
    |---|---|---|---|---|
    | 1 | 0.0713 | 0.0534 (0/50) | 0.0269 (0/50) | 0.0266 (h* = 0.11) |
    | 2 | 0.0554 | 0.0802 (50/50) | 0.0310 (0/50) | 0.0310 (0.10) |
    | 3 | 0.0755 | 0.0760 (29/50) | 0.0285 (0/50) | 0.0285 (0.10) |
    | 4 | 0.0616 | 0.0738 (50/50) | 0.0286 (0/50) | 0.0286 (0.10) |
    | 5 | 0.0731 | 0.0760 (44/50) | 0.0290 (0/50) | 0.0290 (0.10) |

  - Paired standard errors are about 0.0005.
  - On the MSE of the mean, the transformer beats the Theorem-2 LP in 50/50 replications
    for every density, and loses to the tuned LP in 50/50.
  - The best h per density, on a grid refined in steps of 0.01 near 0.1, is 0.10–0.11, so
    per-density tuning barely improves on the prior-tuned h.

### 5.17 The large job: about 1.2M tasks, one pass (planned 2026-12-16; not yet launched)

- **Budget (Fuyu):** 16 h on this Mac (Apple M4 Pro, 48 GB shared memory, MPS).
  - Measured cost: 0.70 s per step of 16 tasks, i.e. 0.045 s per task-use, so about 15 h
    buys about 1.2M task-uses.
- **Decision: about 1.2M distinct tasks, each seen once.** Same number of gradient steps
  as fewer tasks over more epochs, but more distinct tasks (Γ ≈ 70% of the theory's
  1.72M). Warm start from `runs/pilot_K10_v0/best.pt`.
- **Data:** chunks 1..60 (chunk j has seed 1,000,000 + j, 20k tasks, 64 queries per task),
  4.1 GB per 200k, so 24.6 GB in all on disk.
  - Chunks 2..60 are generated by `run_large.sh data`: 7 single-threaded processes, about
    2.3 min per chunk each, about 25 min in all.
- **Memory:** `train.py` now memory-maps the chunks and reads each batch (16 tasks,
  0.3 MB) when needed, so memory stays at about 8 GB (7.6 GB measured for a training
  step), whatever Γ is.
- **Checkpoints:** a full validation and a checkpoint every 5,000 steps
  (`stepNNNNNN.pt`), keeping `best.pt` by validation KL. If the run dies, it continues
  from `last.pt` (`run_large.sh resume`).
  - Tested on a short run: memory-mapped batches are identical to the loaded data; speed
    unchanged (0.70 s per step); the warm start begins at the pilot's level (full
    validation KL 0.070); resuming continues the step count and appends to the same logs.
- **Run:**

  | item | value |
  |---|---|
  | run name | `runs/tf_n2500_s87500` |
  | steps (1.2M / 16) | 75,000 |
  | learning rate | 3e-4, 500-step warm-up, cosine to 0 |
  | validation | 500-task subset every 500 steps |
  | estimated time | about 14.6 h of steps + about 20 min of validation ≈ 15 h; with data generation, about 15.5 h |

  - If the margin to 16 h looks too thin, `LAST=56 ./run_large.sh ...` (1.12M tasks)
    saves about 1 h.
- **Afterwards (`run_large.sh post`):** test-set curves for every checkpoint
  (`eval_test.py`), the same five fixed densities (`fixed_tasks.py`), and the final
  training figure.
- **Files:** `run_large.sh`; `train.py` (new options `--chunk-range`, `--ckpt-every`,
  `--resume`; memory-mapped `ChunkStore`); `plot_training.py` and `eval_test.py`
  (handle step checkpoints and warm starts).

### 5.18 Why the pilot flattened after step 10,000; learning-rate floor for the large job (2026-12-16)

- **The pilot's plateau after step 10,000 comes from the cosine schedule, not from using
  up the data:**
  - The learning rate is 10% of peak at step 10,000 and 0 at 12,500.
  - Training and validation CE flatten together; their gap stays within ±0.01 (−0.010 at
    epoch 6, +0.002 at epoch 10).
  - Training CE (2.206) stays far above the true-f₀ floor (2.119), so the model was not
    memorising.
- **Decision (Fuyu): learning-rate floor of 10%** for the large job.
  - `train.py --lr-floor 0.1`: the cosine decays to 3e-5 instead of 0 (default 0, so the
    pilot's behaviour is unchanged). Set in `run_large.sh`.
  - Schedule over 75,000 steps: 50% of peak at step 37,500, 10% at the end.

### 5.19 LP with h chosen by 5-fold CV on each data set (2026-12-16)

- **Decision (Fuyu):** the comparator should choose h from its own data, as a real analysis
  would, not from the true targets. `fixed_tasks.py lpcv` → `results/fixed_lp_cv.csv`.
  - Split the 2,500 context rows into 5 random folds; for each h on the grid, fit on 4 folds
    and score the held-out fold by log-loss at the observed bin; pick the h with the lowest
    5-fold average; refit on all 2,500 rows and predict the 2,500 queries.
  - The figure `results/fixed_compare_pilot_K10_v0.pdf` now shows TF, LP h = 0.327 and LP-CV.
    The prior-tuned h = 0.1 and the oracle h* columns were dropped.
- **Result:** CV chooses ĥ between 0.09 and 0.14 (median 0.10–0.12 by density), i.e. about
  the oracle value, and LP-CV performs like the oracle LP (KL 0.027–0.031, density MSE
  0.052–0.060, mean MSE 0.0010–0.0015). The pilot TF loses to LP-CV in 50/50 replications for
  every density and every metric.

### 5.20 Large-job results (finished 2026-12-17, 12:50)

- **Run:** `runs/tf_n2500_s87500`: 75,000 steps over 1.2M fresh tasks (one pass), warm
  start from the pilot, 15.0 h of training, no errors. `best.pt` = the final step (75,000).
- **Full-validation KL by hourly checkpoint:** 0.0697 (start) → 0.0693, 0.0562, 0.0537,
  0.0462, 0.0459, 0.0442, 0.0412, 0.0395, 0.0383, 0.0364, 0.0355, 0.0339, 0.0317, 0.0306,
  **0.0291**. A re-warm bump to 0.090 (subset) in the first 1,000 steps; recovered by step
  5,000. Still falling at the end.
- **Test set (10k tasks), final:** KL 0.0286, density MSE 0.057, mean MSE 0.0011. LP K = 10,
  h = 0.1 (prior-tuned) on test: 0.0293 / 0.056 / 0.0011.
- **Five fixed densities vs LP with 5-fold CV ĥ** (`results/fixed_compare_tf_n2500_s87500.pdf`).
  Means over 50 replications; "TF wins" = number of the 50 replications where TF is better.

  | metric | f₀ #1 | #2 | #3 | #4 | #5 |
  |---|---|---|---|---|---|
  | KL, TF / LP-CV | 0.0287 / 0.0270 | 0.0314 / 0.0315 | 0.0285 / 0.0289 | **0.0257** / 0.0290 | 0.0303 / 0.0292 |
  | KL, TF wins | 13 | 24 | 27 | 43 | 18 |
  | density MSE, TF / LP-CV | 0.057 / 0.052 | 0.064 / 0.060 | 0.056 / 0.056 | **0.052** / 0.056 | 0.061 / 0.057 |
  | density MSE, TF wins | 8 | 13 | 23 | 39 | 14 |
  | mean MSE, TF / LP-CV | **0.0009** / 0.0010 | **0.0014** / 0.0015 | **0.0009** / 0.0012 | **0.0009** / 0.0013 | 0.0015 / 0.0011 |
  | mean MSE, TF wins | 38 | 35 | 44 | 45 | 5 |

  - Paired SE of the KL difference: 0.0003–0.0005.
  - TF beats LP with the Theorem-2 bandwidth (h = 0.327) in 50/50 replications on every
    density and every metric.
- **Reading:** the transformer now matches LP-CV. It is better on the mean in 4 of 5
  densities, tied or mixed on KL (better on #4, tied on #2 and #3, worse on #1 and #5), and
  slightly worse on density MSE in 3 of 5. Neither estimator dominates.

### 5.21 The large model at other context sizes n = 500 and 10,000 (2026-12-17)

- **Design (Fuyu):** the same five fixed f₀ (checked: identical density grids), 50 fresh
  replications at each n with n context rows and 2,500 query rows. Estimators: the large
  model's `best.pt` (trained at n = 2,500, unchanged), LP-CV (5-fold CV on the replication's
  own n rows, grid 0.05–0.5), LP at Theorem 2's h = n^(−1/7) (0.412 at 500, 0.268 at 10,000).
  Script `fixed_tasks_n.py`; figures `results/fixed_compare_tf_n2500_s87500_n{500,10000}.pdf`
  and `…_by_n.pdf` (ratio transformer / LP-CV against n).
- **Means over the five f₀:**

  | n | estimator | KL | density MSE | mean MSE |
  |---|---|---|---|---|
  | 500 | **transformer** | **0.0655** | **0.131** | **0.0022** |
  | 500 | LP-CV (ĥ median 0.20, range 0.14–0.5) | 0.0940 | 0.174 | 0.0053 |
  | 500 | LP, h = 0.412 | 0.1107 | 0.214 | 0.0095 |
  | 2,500 | transformer | 0.0289 | 0.058 | 0.0011 |
  | 2,500 | LP-CV (ĥ ≈ 0.11) | 0.0291 | 0.056 | 0.0012 |
  | 10,000 | transformer | 0.0213 | 0.043 | 0.0009 |
  | 10,000 | **LP-CV (ĥ = 0.075)** | **0.0118** | **0.024** | **0.0005** |
  | 10,000 | LP, h = 0.268 | 0.0539 | 0.106 | 0.0059 |

  - n = 500: the transformer beats LP-CV in 48–50 of 50 replications on every f₀ and metric.
  - n = 10,000: LP-CV beats the transformer in 50/50 on every f₀ and metric.
  - Transformer beats Theorem-2 LP at every n.
- **Reading:** the transformer improves with n but much more slowly than LP-CV beyond its
  training size (KL 0.0655 → 0.0289 → 0.0213 vs LP-CV 0.094 → 0.029 → 0.012). Consistent
  with smoothing learned at n = 2,500 and largely fixed in the weights. At n = 500 that
  still beats LP-CV, whose ĥ is noisy there (0.14–0.5 across replications); at n = 10,000
  the transformer does not smooth less, as LP-CV does (ĥ = 0.075). Pretraining on a range
  of n would be the fix.
- **Rate of the mean, f₀ #1** (`plot_rate.py`, `results/rate_mean_tf_n2500_s87500_f1.pdf`):
  log–log slopes of (μ̂ − μ₀)² over n = 500, 2,500, 10,000 (per segment in brackets):
  LP-CV −0.90 (−0.99, −0.78), close to the β = 2 regression rate −4/5; transformer −0.32
  (−0.44, −0.17), flattening above the training n; Theorem-2 LP −0.14 (−0.14, −0.15),
  bias-dominated at h = 0.41–0.27. Binning floor for the mean at K = 10: 1.3e-6, negligible.
- **Out-of-the-box TabPFN-3.5, f₀ #1, mean only** (`tabpfn_mean.py` → `results/fixed_tabpfn_mean_f1.csv`;
  tabpfn 9.2.0, checkpoint tabpfn-v3.5-20260909, default settings, MPS; `TabPFNRegressor`
  fit S → Y on the n context rows, `predict(output_type="mean")` at the 2,500 queries).

  | n | TabPFN-3.5 | our transformer | LP-CV | TabPFN better than ours (of 50) |
  |---|---|---|---|---|
  | 500 | 2.39e-3 | **1.78e-3** | 5.11e-3 | 9 (MSE ratio 1.34) |
  | 2,500 | **7.63e-4** | 8.73e-4 | 1.04e-3 | 37 (ratio 0.87) |
  | 10,000 | **2.88e-4** | 6.86e-4 | 3.51e-4 | 50 (ratio 0.42) |

  - Slope: TabPFN −0.71 (−0.71, −0.70).
  - TabPFN beats LP-CV at every n (48, 47 and 43 of 50).
- **LP for the mean directly, f₀ #1** (`lp_mean.py` → `results/fixed_lp_mean_f1_n{n}.csv`):
  - Method: local-linear regression of Y on S with kernel (1 − |v|)²₊; h by 5-fold CV on
    held-out squared error (grid 0.03–0.5, 20 geometric values); refit on all n.
  - CV ĥ median: 0.114 (n = 500), 0.063 (2,500), 0.047 (10,000). Grid edge 0.03 chosen in
    1 of 50 replications.
  - MSE: 2.01e-3, 5.71e-4, 1.99e-4; slope −0.77 (−0.78, −0.76), close to −4/5.
  - Best of all methods at n = 2,500 and 10,000. At n = 500 our transformer is lower
    (1.78e-3; the direct LP is better in 22 of 50 replications).
  - Against ours: MSE ratio 1.13, 0.65 and 0.29 at n = 500, 2,500 and 10,000.
  - Against TabPFN-3.5: ratio 0.84, 0.75 and 0.69 (better in 42, 46 and 49 of 50).
  - Against LP via bin probabilities: better in 50/50 at every n.

### 5.22 Model names, and a summary of results so far (2026-12-17)

- **Naming (Fuyu):** `tf_n<context rows>_s<total training steps>`. The step count is
  cumulative, warm starts included, so a model continued from another has the larger number.
  Every step has batch 16 tasks × 64 queries.

  | name | folder | what | tasks seen |
  |---|---|---|---|
  | `tf_n2500_s12500` | `runs/pilot_K10_v0` (folder kept: later runs' `init` paths point to it) | pilot: 10 epochs over 20k tasks | 20k × 10 |
  | **`tf_n2500_s87500`** | `runs/tf_n2500_s87500` (launched as `large_K10_1p2M`) | warm start from the pilot + 75,000 steps over 1.2M fresh tasks | + 1.2M × 1 |

  - Both: K = 10, width 11, 9 blocks, d_ffn 270, pre-LayerNorm, n = 2,500.
  - `run_large.sh` now requires `NAME=...` to be set.

- **Results of `tf_n2500_s87500`** (details in §5.20–5.21):

  | test | result |
  |---|---|
  | validation / test KL (all prior C) | 0.0291 / 0.0286; tuned LP K = 10, h = 0.1: 0.0297 / 0.0293 |
  | 5 fixed f₀, n = 2,500, vs LP-CV via bin probabilities | tie: KL mixed, mean MSE better on 4 of 5, density MSE slightly worse on 3 of 5 |
  | 5 fixed f₀, n = 500 | better than LP-CV in 48–50 of 50 on every f₀ and metric |
  | 5 fixed f₀, n = 10,000 | worse than LP-CV in 50/50; smoothing fixed at the training n |
  | rate of the mean MSE, f₀ #1, n = 500 → 10,000 | slope −0.32 (−0.44, then −0.17); LP-CV via bins −0.90; Theorem-2 LP −0.14 |

  Mean MSE against other estimators (f₀ #1, n = 500 / 2,500 / 10,000):

  | estimator | n = 500 | 2,500 | 10,000 | slope |
  |---|---|---|---|---|
  | **`tf_n2500_s87500`** | **1.78e-3** | 8.73e-4 | 6.86e-4 | −0.32 |
  | LP for the mean directly, 5-fold CV ĥ | 2.01e-3 | **5.71e-4** | **1.99e-4** | −0.77 |
  | TabPFN-3.5, out of the box | 2.39e-3 | 7.63e-4 | 2.88e-4 | −0.71 |
  | LP via bin probabilities, 5-fold CV ĥ | 5.11e-3 | 1.04e-3 | 3.51e-4 | −0.90 |
  | LP via bin probabilities, Theorem-2 h | 5.98e-3 | 4.79e-3 | 3.88e-3 | −0.14 |

- **Main takeaways:**
  - Trained on 1.2M fresh tasks at n = 2,500, our transformer matches the CV-tuned
    histogram LP at the training n, without tuning a bandwidth per data set.
  - It is the best of all methods for the mean at n = 500.
  - Its smoothing does not adapt to larger n.
  - For the mean alone, purpose-built regressors (direct LP, TabPFN) are better at n ≥ 2,500.
- **Next (planned):** a larger model. Options: pretrain on a range of n, wider model, more
  fresh tasks from `tf_n2500_s87500` with a lower peak learning rate.
- **Files for the figures above:**
  - `runs/tf_n2500_s87500/{curves,test_curves}.pdf`
  - `results/fixed_compare_tf_n2500_s87500{,_n500,_n10000,_by_n}.pdf`
  - `results/rate_mean_tf_n2500_s87500_f1.pdf`
