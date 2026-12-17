"""Out-of-the-box TabPFN-3.5 regression for the conditional mean on the fixed f0 (Fuyu, 2026-12-17).

    ../sim/.venv/bin/python tabpfn_mean.py 1          # f0 #1 -> results/fixed_tabpfn_mean_f1.csv

For each n in (500, 2,500, 10,000) and each of the 50 replications of fixed_tasks(_n): fit
TabPFNRegressor (package tabpfn 9.2.0, checkpoint tabpfn-v3.5-20260909; default settings,
device = MPS, random_state = rep) on the n context rows (S -> Y), predict the mean
(output_type="mean") at the same 2,500 query rows, and score (mu_hat - mu0)^2 averaged over
the queries, exactly as the other estimators. Licence token from sim/.env (never printed).
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "sim"))
from aipw_sim import load_env  # noqa: E402

import fixed_tasks as ft  # noqa: E402
import fixed_tasks_n as fn  # noqa: E402

NS = [500, 2500, 10000]


def main(f0):
    load_env()
    from tabpfn import TabPFNRegressor
    f = f0 - 1
    out = ft.RES / f"fixed_tabpfn_mean_f{f0}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["n", "rep"])
    rows = done.to_dict("records")
    for n in NS:
        d = torch.load(fn.data_path(n))
        S, Y, MU0 = d["S"][f].double().numpy(), d["Y"][f].double().numpy(), d["mu0"][f].numpy()
        t0 = time.time()
        for r in range(ft.R):
            if ((done.n == n) & (done.rep == r)).any():
                continue
            m = TabPFNRegressor(device="mps", random_state=r)
            m.fit(S[r, :n, None], Y[r, :n])
            mu = m.predict(S[r, n:, None], output_type="mean")
            rows.append({"n": n, "rep": r, "f": f, "method": "TabPFN-3.5",
                         "mean_mse": float(np.mean((mu - MU0[r]) ** 2))})
            pd.DataFrame(rows).to_csv(out, index=False)                   # resumable
        v = [x["mean_mse"] for x in rows if x["n"] == n]
        print(f"n={n}: {len(v)} reps, mean MSE {np.mean(v):.3e} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
