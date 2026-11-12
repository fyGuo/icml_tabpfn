"""Direct empirical check of Condition 1 (replace-one stability) for the two nuisances.

For each n: draw D_n, replace row l by an independent copy O~_l to get D_n^{-l}, refit,
and record
    sup_x |g(x; D_n) - g(x; D_n^{-l})|
over a fixed query set = 2,000 fresh points  +  the two swapped points x_l, x~_l
(the supremum in Condition 1 is over all x, and a memorising learner moves most at
the swapped point itself). g = mu(x, a) (both a = 0, 1) and pi(x).
The slope of log(sup-diff) on log(n) estimates -alpha; the paper needs alpha > 1/2.

  python stability.py --n 250 500 1000 2000 4000 --datasets 4 --swaps 5
"""
import argparse
import csv
import time
import warnings
from pathlib import Path

import numpy as np

import aipw_sim as S

HERE = Path(__file__).resolve().parent


def fitted(kind, L, A, Y, Lq, seed, ens):
    """Fit pi and mu on (L, A, Y); return pi(Lq), mu(Lq, 1), mu(Lq, 0)."""
    idx = np.arange(len(Y))
    # reuse fit_predict by appending query rows as "test" rows of an augmented design
    Lall = np.vstack([L, Lq])
    Aall = np.concatenate([A, np.zeros(len(Lq), int)])
    Yall = np.concatenate([Y, np.zeros(len(Lq), int)])
    test = np.arange(len(Y), len(Lall))
    return S.fit_predict(kind, Lall, Aall, Yall, idx, test, seed, ens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[250, 500, 1000, 2000, 4000])
    ap.add_argument("--datasets", type=int, default=4)
    ap.add_argument("--swaps", type=int, default=5)
    ap.add_argument("--learners", nargs="+", default=["tabpfn", "rf"])
    ap.add_argument("--ens", type=int, default=2)
    ap.add_argument("--nq", type=int, default=2000)
    ap.add_argument("--out", default="results/stability.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    S.load_env()
    out = HERE / args.out
    rows = []
    t0 = time.time()
    for n in args.n:
        for d in range(args.datasets):
            rng = np.random.default_rng(777_000 + 100 * n + d)
            L, A, Y = S.simulate(n, rng)
            Lnew, Anew, Ynew = S.simulate(args.swaps, rng)    # independent copies O~_l
            Lgrid = rng.standard_normal((args.nq, S.P))
            ls = rng.choice(n, args.swaps, replace=False)
            for kind in args.learners:
                Lq = np.vstack([Lgrid, L[ls], Lnew])            # grid + all swapped points
                base = fitted(kind, L, A, Y, Lq, seed=1, ens=args.ens)
                for j, l in enumerate(ls):
                    L2, A2, Y2 = L.copy(), A.copy(), Y.copy()
                    L2[l], A2[l], Y2[l] = Lnew[j], Anew[j], Ynew[j]
                    pert = fitted(kind, L2, A2, Y2, Lq, seed=1, ens=args.ens)
                    keep = np.r_[np.arange(args.nq), args.nq + j, args.nq + args.swaps + j]
                    dif = {k: np.abs(b - p)[keep] for k, b, p in
                           zip(("pi", "mu1", "mu0"), base, pert)}
                    rows.append(dict(
                        learner=kind, n=n, dataset=d, swap=j,
                        sup_pi=dif["pi"].max(),
                        sup_mu=max(dif["mu1"].max(), dif["mu0"].max()),
                        grid_sup_mu=max(dif["mu1"][:args.nq].max(), dif["mu0"][:args.nq].max()),
                        mean_mu=0.5 * (dif["mu1"][:args.nq].mean() + dif["mu0"][:args.nq].mean()),
                        mean_pi=dif["pi"][:args.nq].mean()))
            print(f"n={n} dataset {d} done ({time.time()-t0:.0f}s)", flush=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
