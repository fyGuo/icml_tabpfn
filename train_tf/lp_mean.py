"""LP for the conditional mean DIRECTLY (Fuyu, 2026-12-17): local-linear regression of Y on S
with the kernel (1 - |v|)^2_+ (as in Appendix A.3), h chosen by 5-fold CV on held-out squared
error of Y (no true targets used), refit on all n context rows, predict the mean at the 2,500
queries. Same data and replications as fixed_tasks(_n); one f0.

    ../sim/.venv/bin/python lp_mean.py 1 500          # -> results/fixed_lp_mean_f1_n500.csv

Grid: 20 values geometric from 0.03 to 0.5. Predictions clipped to [0, 1] (the range of Y);
where the local design is singular, the context mean of Y.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

import fixed_tasks as ft
import fixed_tasks_n as fn

GRID = np.round(np.geomspace(0.03, 0.5, 20), 4)


def lp_mean(s, y, sq, h):
    v = (s[None, :] - sq[:, None]) / h                               # (m, n)
    w = np.clip(1 - np.abs(v), 0, None) ** 2
    g00, g01, g11 = w.sum(1), (w * v).sum(1), (w * v * v).sum(1)
    j0, j1 = w @ y, (w * v) @ y
    det = g00 * g11 - g01 ** 2
    ok = det > 1e-8 * np.maximum(g00, 1e-300) ** 2
    mu = np.where(ok, (g11 * j0 - g01 * j1) / np.where(ok, det, 1.0), y.mean())
    return np.clip(mu, 0, 1)


def main(f0, n):
    f = f0 - 1
    d = torch.load(fn.data_path(n))
    S, Y, MU0 = d["S"][f].double().numpy(), d["Y"][f].double().numpy(), d["mu0"][f].numpy()
    rows, t0 = [], time.time()
    for r in range(ft.R):
        s, y, sq = S[r, :n], Y[r, :n], S[r, n:]
        fold = np.random.default_rng([ft.SEED, f, r, n, 7]).permutation(n) % 5
        cv = np.zeros(len(GRID))
        for k in range(5):
            tr, te = fold != k, fold == k
            for gi, h in enumerate(GRID):
                cv[gi] += np.mean((y[te] - lp_mean(s[tr], y[tr], s[te], h)) ** 2) / 5
        h = float(GRID[int(np.argmin(cv))])
        mu = lp_mean(s, y, sq, h)
        rows.append({"n": n, "rep": r, "f": f, "method": "LP-mean-CV", "h": h,
                     "mean_mse": float(np.mean((mu - MU0[r]) ** 2))})
    out = pd.DataFrame(rows)
    out.to_csv(ft.RES / f"fixed_lp_mean_f{f0}_n{n}.csv", index=False)
    print(f"n={n}: mean MSE {out.mean_mse.mean():.3e}; CV h median {out.h.median()}, range "
          f"{out.h.min()}-{out.h.max()} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
