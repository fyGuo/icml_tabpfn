"""Local-polynomial (LP) comparator of the paper's Appendix A.3, on the validation / test sets.

    ../sim/.venv/bin/python eval_lp.py            # writes results/lp_{val,test}.csv

For beta = 2, d = 1: degree p = r = ceil(beta) - 1 = 1 (local linear), kernel
kappa(v) = (1 - |v|)_+^2, features phi(v) = (1, v), v = (S_i - s)/h. At the query s,

    G_n(s) = (1/n) sum_i kappa_h(S_i - s) phi_i phi_i^T          (2 x 2)
    J_n(s) = (1/n) sum_i kappa_h(S_i - s) phi_i B_i^T            (2 x K),  B_i = bin indicators of Y_i
    p_h(s) = J_n(s)^T G_n(s)^{-1} e_0                           (A.11): the K fitted intercepts

with the fallback p_h = uniform when lambda_min(G_n) is tiny (event G_n^c). The intercepts sum
to 1 but can be negative, so two versions are scored:
  raw     : p_h as in (A.11); used for the squared-error metrics (Lemma 5's risk);
  clipped : the transformer's own post-processing, clip each entry to [a0/K, b0/K] and
            renormalise; used for every metric, and the only one with a finite KL.
Bandwidths: the Theorem-2 rate h = n^{-1/(3 beta + d)} = n^{-1/7} (constant 1: 0.327 at
n = 2500), and a grid; the grid's best h on the validation set is then reported on the test
set (an oracle-tuned LP, which favours LP).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
K, A0, B0, BETA, D = 20, 0.04, 21.0, 2, 1
GRID = [0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.327, 0.4, 0.5]
MID = (np.arange(K) + 0.5) / K


def lp_hist(S, Y, h, chunk=500, g_min=1e-8, K=K):
    """S, Y: (T, n+1), last row the query. Returns raw LP intercepts (T, K)."""
    out = []
    for a in range(0, len(S), chunk):
        s, y, sq = S[a:a + chunk, :-1], Y[a:a + chunk, :-1], S[a:a + chunk, -1:]
        n = s.shape[1]
        v = (s - sq) / h
        w = np.clip(1 - np.abs(v), 0, None) ** 2 / h                    # kappa_h
        B = np.eye(K)[np.minimum((y * K).astype(int), K - 1)]          # (t, n, K)
        g00, g01, g11 = w.sum(1) / n, (w * v).sum(1) / n, (w * v * v).sum(1) / n
        j0 = np.einsum("tn,tnk->tk", w, B) / n
        j1 = np.einsum("tn,tnk->tk", w * v, B) / n
        det = g00 * g11 - g01 ** 2
        lam_min = (g00 + g11) / 2 - np.sqrt(((g00 - g11) / 2) ** 2 + g01 ** 2)
        ok = lam_min > g_min
        safe = np.where(ok, det, 1.0)
        p = (g11[:, None] * j0 - g01[:, None] * j1) / safe[:, None]    # e0^T G^{-1} J^T
        p[~ok] = 1 / K
        out.append(p)
    return np.concatenate(out)


def clip_norm(p):
    k = p.shape[1]
    v = np.clip(p, A0 / k, B0 / k)
    return v / v.sum(1, keepdims=True)


def to_fine(p, K_fine=K):
    """A coarse histogram (T, Kc) as a K_fine-bin one: each coarse bin's probability split
    evenly over the fine bins it contains (the same piecewise-constant density)."""
    r = K_fine // p.shape[1]
    assert r * p.shape[1] == K_fine
    return np.repeat(p / r, r, axis=1)


def metrics(p, p0, mu0, yq):
    b = np.minimum((yq * K).astype(int), K - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.mean(np.sum(p0 * np.log(p0 / p), 1)) if (p > 0).all() else np.nan
        ce = np.mean(-np.log(p[np.arange(len(p)), b])) if (p > 0).all() else np.nan
    return {"kl": kl, "dens_l2": np.mean(K * np.sum((p - p0) ** 2, 1)),
            "mean_mse": np.mean((p @ MID - mu0) ** 2), "ce": ce}


def evaluate(name):
    d = torch.load(HERE / "data" / f"{name}.pt")
    S, Y = d["S"].double().numpy(), d["Y"].double().numpy()
    p0, mu0, yq = d["p0_query_K20"].numpy(), d["mu0_query"].numpy(), Y[:, -1]
    rows = []
    for h in GRID:
        raw = lp_hist(S, Y, h)
        for kind, p in [("raw", raw), ("clipped", clip_norm(raw))]:
            rows.append({"set": name, "h": h, "version": kind, **metrics(p, p0, mu0, yq),
                         "frac_negative": float((raw < 0).any(1).mean())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    val = evaluate("val")
    val.to_csv(out / "lp_val.csv", index=False)
    test = evaluate("test")
    test.to_csv(out / "lp_test.csv", index=False)
    best_h = val[val.version == "clipped"].sort_values("kl").iloc[0]["h"]
    pd.set_option("display.width", 140)
    print("validation:\n", val.round(4).to_string(index=False))
    print(f"\nbest h on validation (clipped KL): {best_h}")
    print("test:\n", test[test.h.isin([best_h, 0.327])].round(4).to_string(index=False))
