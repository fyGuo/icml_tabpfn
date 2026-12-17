"""Fixed datasets for Experiment 1 (README §5): prior C with beta = 2, d = 1, context n = 2500.

Each task: a fresh f0 from prior C, S_1..S_{n+1} iid U[0,1], Y_i | S_i ~ f0(. | S_i).
Rows 1..n are the context D_n; row n+1 is the query (S_{n+1}, Y_{n+1}).
Exact targets at the query are stored too: f0(. | S_{n+1}) on the 6401-point y grid
(so any K dividing 6400 can be evaluated later), the K = 20 bin probabilities and the
conditional mean mu0(S_{n+1}).

    ../sim/.venv/bin/python make_data.py test            # 10,000 test tasks   -> data/test.pt
    ../sim/.venv/bin/python make_data.py val             # 2,000 validation    -> data/val.pt
    ../sim/.venv/bin/python make_data.py train 1         # training chunk 1    -> data/train_chunk01.pt

Seeds: test set 9_000_001; validation set 8_000_001; training chunk j uses 1_000_000 + j.
Tasks are drawn in blocks of BLOCK from one torch generator per dataset, on the CPU in
float64, so a dataset is reproducible from its seed. Training chunks store no targets
(only S, Y) and have M_QUERY = 64 query rows per task (rows n+1..n+64), each scored against
its own label; the test and validation sets keep one query per task.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from prior import M_GRID, YGRID, PriorC

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
D, BETA, N, K = 1, 2, 2500, 20
TEST_SEED, VAL_SEED, TRAIN_SEED0 = 9_000_001, 8_000_001, 1_000_000
BLOCK = 500
M_QUERY = 64   # query rows per training task (README §5.14); test/val keep 1


def make(T, seed, targets, m=1):
    prior = PriorC(D, BETA, device="cpu", dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    S_all, Y_all, f_all, p_all, mu_all = [], [], [], [], []
    yg = torch.as_tensor(YGRID)
    for a in range(0, T, BLOCK):
        b = min(BLOCK, T - a)
        tasks = prior.draw(b, gen)
        S, Y = tasks.sample(N + m, gen)                       # (b, N+m, 1), (b, N+m)
        S_all.append(S[..., 0].float())
        Y_all.append(Y.float())
        if targets:
            f = tasks.density(S[:, -1:, :])[:, 0]             # (b, M): f0(. | S_query)
            cell = (f[:, :-1] + f[:, 1:]) / 2 / (M_GRID - 1)
            p_all.append(cell.reshape(b, K, -1).sum(-1))      # (b, K)
            mu_all.append(torch.trapezoid(f * yg, yg, dim=-1))
            f_all.append(f.float())
    out = {"S": torch.cat(S_all), "Y": torch.cat(Y_all),
           "meta": {"d": D, "beta": BETA, "n": N, "m": m, "seed": seed, "T": T, "block": BLOCK,
                    "prior": "C (prior.py defaults: J=8, gamma=1.5, rho=0.8, G=1.5, db6)",
                    "rows": "1..n context, n+1..n+m queries (each attends to the context only)"}}
    if targets:
        out.update({"f0_query": torch.cat(f_all), "ygrid": yg.float(),
                    "p0_query_K20": torch.cat(p_all), "mu0_query": torch.cat(mu_all)})
    return out


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    kind = sys.argv[1]
    t0 = time.time()
    if kind == "test":
        out, path = make(10_000, TEST_SEED, targets=True), DATA / "test.pt"
    elif kind == "val":
        out, path = make(2_000, VAL_SEED, targets=True), DATA / "val.pt"
    elif kind == "train":
        j = int(sys.argv[2])
        out = make(20_000, TRAIN_SEED0 + j, targets=False, m=M_QUERY)
        path = DATA / f"train_chunk{j:02d}.pt"
    else:
        raise SystemExit("usage: make_data.py test | val | train <chunk>")
    torch.save(out, path)
    print(f"wrote {path} ({path.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.0f} s")
