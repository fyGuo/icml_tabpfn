"""Nonparametric bootstrap SE / CI for the no-cross-fitting AIPW estimator (README §7).

Per replication (same seed and data as aipw_sim.py, so `est` equals the tabpfn_full /
rf_full row of results/aipw_sim.csv for that (n, rep)):
  1. theta_hat = AIPW with nuisances fit and predicted on all n rows.
  2. For b = 1..B: resample n rows with replacement, REFIT pi and mu on the resample,
     predict on the resample, theta*_b = AIPW on the resample. (Whole-procedure bootstrap;
     a multiplier bootstrap of phi_hat would just reproduce the too-small IF SE.)
  3. SE_boot = sd(theta*), normal / percentile / basic 95% CIs.

Also recorded: own-label leakage T_n on the original data and on each resample, and the
share of duplicated rows in each resample (duplicates may strengthen TabPFN's self-fit).

Output: one row per (learner, n, rep) in --out (CSV), plus results/boot_draws/*.npz with
all theta*_b and T_n*_b. Resumable: finished reps are skipped and a rep in progress is
checkpointed every --ckpt draws.

  python bootstrap.py --n 4000 --reps 2 --B 200                 # TabPFN pilot
  python bootstrap.py --learner rf --n 4000 --reps 50 --B 200   # RF contrast (CPU)
"""
import argparse
import csv
import time
import warnings
from pathlib import Path

import numpy as np

import aipw_sim as S

HERE = Path(__file__).resolve().parent
FIELDS = ["learner", "n", "rep", "seed", "B", "est", "se_if", "tn", "se_boot", "mean_boot",
          "norm_lo", "norm_hi", "pct_lo", "pct_hi", "basic_lo", "basic_hi", "tn_boot_mean",
          "dup_share", "theta0", "secs"]


def fit_aipw(learner, L, A, Y, seed, ens):
    """No-CF nuisances on (L, A, Y); returns (est, se_if, T_n)."""
    pi_h, mu1, mu0 = S.nuisances(learner, L, A, Y, False, 1, seed, ens)
    est, se = S.aipw(A, Y, pi_h, mu1, mu0)
    mu_h = np.where(A == 1, mu1, mu0)
    mu_t = np.where(A == 1, S.true_mu(1, L), S.true_mu(0, L))
    tn = np.sqrt(len(Y)) * np.mean((Y - mu_t) * (mu_h - mu_t))
    return est, se, tn


def run_rep(learner, n, rep, seed, B, ens, draws_dir, ckpt):
    warnings.filterwarnings("ignore")
    L, A, Y = S.simulate(n, np.random.default_rng(seed))
    t0 = time.time()
    est, se_if, tn = fit_aipw(learner, L, A, Y, seed, ens)

    path = draws_dir / f"{learner}_n{n}_rep{rep}.npz"
    th, tns, dup = np.full(B, np.nan), np.full(B, np.nan), np.full(B, np.nan)
    if path.exists():                       # resume a partially finished rep
        z = np.load(path)
        k = min(B, len(z["theta_star"]))
        th[:k], tns[:k], dup[:k] = z["theta_star"][:k], z["tn_star"][:k], z["dup_share"][:k]
    save = lambda: np.savez(path, theta_star=th, tn_star=tns, dup_share=dup, est=est,
                            se_if=se_if, tn=tn)
    for b in range(B):
        if not np.isnan(th[b]):
            continue
        idx = np.random.default_rng([seed, b]).integers(0, n, n)
        th[b], _, tns[b] = fit_aipw(learner, L[idx], A[idx], Y[idx], seed, ens)
        counts = np.bincount(idx, minlength=n)
        dup[b] = np.mean(counts[idx] > 1)    # share of resampled rows that are duplicates
        if (b + 1) % ckpt == 0:
            save()
            print(f"    {learner} n={n} rep={rep} b={b+1}/{B} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    save()

    se_b = th.std(ddof=1)
    q_lo, q_hi = np.quantile(th, [0.025, 0.975])
    return dict(learner=learner, n=n, rep=rep, seed=seed, B=B, est=est, se_if=se_if, tn=tn,
                se_boot=se_b, mean_boot=th.mean(),
                norm_lo=est - 1.96 * se_b, norm_hi=est + 1.96 * se_b,
                pct_lo=q_lo, pct_hi=q_hi, basic_lo=2 * est - q_hi, basic_hi=2 * est - q_lo,
                tn_boot_mean=tns.mean(), dup_share=dup.mean(), theta0=S.THETA0,
                secs=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", choices=["tabpfn", "rf"], default="tabpfn")
    ap.add_argument("--n", type=int, nargs="+", default=[4000])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--rep0", type=int, default=0, help="first rep index")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--ens", type=int, default=2, help="TabPFN n_estimators")
    ap.add_argument("--ckpt", type=int, default=20, help="checkpoint every this many draws")
    ap.add_argument("--seed0", type=int, default=20261111)
    ap.add_argument("--out", default="results/bootstrap.csv")
    args = ap.parse_args()
    S.load_env()
    S.THETA0 = S.true_ate()
    out = HERE / args.out
    draws_dir = out.parent / "boot_draws"
    draws_dir.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        with out.open() as f:
            done = {(r["learner"], int(r["n"]), int(r["rep"]), int(r["B"]))
                    for r in csv.DictReader(f)}
    for n in args.n:
        for rep in range(args.rep0, args.rep0 + args.reps):
            if (args.learner, n, rep, args.B) in done:
                continue
            row = run_rep(args.learner, n, rep, args.seed0 + 1000 * n + rep, args.B,
                          args.ens, draws_dir, args.ckpt)
            new = not out.exists()
            with out.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
            cover = lambda lo, hi: int(lo <= S.THETA0 <= hi)
            print(f"  {args.learner} n={n} rep={rep}: est={row['est']:.4f} "
                  f"se_if={row['se_if']:.4f} se_boot={row['se_boot']:.4f} "
                  f"cover(norm/pct)={cover(row['norm_lo'], row['norm_hi'])}/"
                  f"{cover(row['pct_lo'], row['pct_hi'])} "
                  f"tn={row['tn']:.2f} tn*={row['tn_boot_mean']:.2f} "
                  f"({row['secs']:.0f}s)", flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
