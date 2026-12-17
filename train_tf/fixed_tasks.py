"""Per-task comparison: the pretrained transformer vs LP on a few FIXED densities.

    ../sim/.venv/bin/python fixed_tasks.py gen                 # data/fixed_tasks.pt  (CPU)
    ../sim/.venv/bin/python fixed_tasks.py lp                  # results/fixed_lp.csv (CPU)
    ../sim/.venv/bin/python fixed_tasks.py lpcv                # results/fixed_lp_cv.csv (CPU)
    ../sim/.venv/bin/python fixed_tasks.py tf pilot_K10_v0     # results/fixed_tf_<run>.csv
    ../sim/.venv/bin/python fixed_tasks.py report pilot_K10_v0 # table + figure

Design (Fuyu, 2026-12-16): draw F = 5 conditional densities f0 from prior C (beta = 2, d = 1,
seed 7_000_001, unseen by training/validation/test). For each f0, R = 50 replications; each
replication draws 2 n rows (n = 2500) from that f0: rows 1..n are the context, rows n+1..2n
are queries. Every estimator predicts the K-bin histogram at all n queries from the same
context; the exact 20-bin probabilities p0 and the mean mu0 at each query come from f0.

Estimators: the transformer (the run's best.pt, chosen on validation); LP K = 10 (Appendix
A.3, local linear, clipped + renormalised) at every h of the grid (plus 0.08-0.14 in steps of 0.01), from which we report
h = 0.327 (Theorem 2), h = 0.1 (tuned on the validation set, i.e. over the prior), and the
best h for that f0 (chosen with the exact targets: an oracle 'f0-specific' LP).

Per replication: KL(p0 || p_hat), 20 ||p_hat - p0||^2 and (mu_hat - mu0)^2, each averaged
over the n queries (K = 10 estimates split evenly onto the 20 bins, as everywhere else).
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from eval_lp import A0, B0, GRID
from prior import PriorC

HERE = Path(__file__).resolve().parent
DATA, RES = HERE / "data", HERE / "results"
F, R, N, KF, SEED = 5, 50, 2500, 20, 7_000_001
K_LP = 10
FINE = [0.08, 0.09, 0.11, 0.12, 0.13, 0.14]   # added around the best grid h (0.1)
MID = (np.arange(KF) + 0.5) / KF


# ---------------------------------------------------------------------------- data
def gen():
    prior = PriorC(1, 2, device="cpu", dtype=torch.float64)
    g = torch.Generator().manual_seed(SEED)
    tasks = prior.draw(F, g)
    S_all, Y_all, P_all, M_all = [], [], [], []
    for r in range(R):
        S, Y = tasks.sample(2 * N, g)                                # (F, 2N, 1), (F, 2N)
        Sq = S[:, N:]
        P = torch.cat([tasks.bin_probs(Sq[:, a:a + 500], KF) for a in range(0, N, 500)], 1)
        M = torch.cat([tasks.mean(Sq[:, a:a + 500]) for a in range(0, N, 500)], 1)
        S_all.append(S[..., 0]), Y_all.append(Y), P_all.append(P), M_all.append(M)
    # f0 on a grid, for pictures: s in 101 points, y in the 6401-point grid
    sg = torch.linspace(0, 1, 101, dtype=torch.float64)[None, :, None].expand(F, -1, -1)
    out = {"S": torch.stack(S_all, 1).float(), "Y": torch.stack(Y_all, 1).float(),   # (F, R, 2N)
           "p0": torch.stack(P_all, 1).float(), "mu0": torch.stack(M_all, 1),         # (F, R, N, 20)
           "f0_grid": tasks.density(sg).float(), "sgrid": sg[0, :, 0],
           "meta": {"F": F, "R": R, "n": N, "seed": SEED, "rows": "1..n context, n+1..2n queries"}}
    torch.save(out, DATA / "fixed_tasks.pt")
    print("wrote", DATA / "fixed_tasks.pt")


# ---------------------------------------------------------------------------- metrics
def scores(p, p0, mu0):
    """p, p0: (m, 20) numpy; per-replication averages over the m queries."""
    return {"kl": float(np.mean(np.sum(p0 * np.log(p0 / p), 1))),
            "dens_l2": float(np.mean(KF * np.sum((p - p0) ** 2, 1))),
            "mean_mse": float(np.mean((p @ MID - mu0) ** 2))}


def to20(p):
    r = KF // p.shape[1]
    return np.repeat(p / r, r, axis=1)


def clip_norm(p):
    k = p.shape[1]
    v = np.clip(p, A0 / k, B0 / k)
    return v / v.sum(1, keepdims=True)


# ---------------------------------------------------------------------------- LP
def lp_multi(s, y, sq, h, K):
    """Local-linear LP (Appendix A.3) at many queries sq (m,) from one context s, y (n,)."""
    n = len(s)
    B = np.eye(K)[np.minimum((y * K).astype(int), K - 1)]          # (n, K)
    v = (s[None, :] - sq[:, None]) / h                              # (m, n)
    w = np.clip(1 - np.abs(v), 0, None) ** 2 / h
    g00, g01, g11 = w.sum(1) / n, (w * v).sum(1) / n, (w * v * v).sum(1) / n
    j0, j1 = w @ B / n, (w * v) @ B / n
    det = g00 * g11 - g01 ** 2
    lam = (g00 + g11) / 2 - np.sqrt(((g00 - g11) / 2) ** 2 + g01 ** 2)
    ok = lam > 1e-8
    p = (g11[:, None] * j0 - g01[:, None] * j1) / np.where(ok, det, 1.0)[:, None]
    p[~ok] = 1 / K
    return p


def run_lp():
    d = torch.load(DATA / "fixed_tasks.pt")
    S, Y = d["S"].double().numpy(), d["Y"].double().numpy()
    P0, MU0 = d["p0"].double().numpy(), d["mu0"].numpy()
    rows, t0 = [], time.time()
    for f in range(F):
        for r in range(R):
            s, y, sq = S[f, r, :N], Y[f, r, :N], S[f, r, N:]
            for h in sorted(GRID + FINE):
                p = to20(clip_norm(lp_multi(s, y, sq, h, K_LP)))
                rows.append({"f": f, "rep": r, "method": "LP", "h": h, **scores(p, P0[f, r], MU0[f, r])})
        print(f"f0 #{f + 1}: LP done ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(RES / "fixed_lp.csv", index=False)


def run_lp_cv(folds=5):
    """LP with h chosen on each replication's own context by 5-fold CV (Fuyu, 2026-12-16):
    the n context rows are split at random into 5 folds; for each h on the grid, LP is fit on
    4 folds and scored on the held-out fold by its log-loss -log p_hat_k(S_i) at the bin of
    Y_i (the training loss of the transformer; no true targets used); the h with the lowest
    average held-out loss over the 5 folds is refit on all n context rows and predicts the n
    queries. Grid: GRID + FINE."""
    d = torch.load(DATA / "fixed_tasks.pt")
    S, Y = d["S"].double().numpy(), d["Y"].double().numpy()
    P0, MU0 = d["p0"].double().numpy(), d["mu0"].numpy()
    grid = sorted(GRID + FINE)
    rows, t0 = [], time.time()
    for f in range(F):
        for r in range(R):
            s, y, sq = S[f, r, :N], Y[f, r, :N], S[f, r, N:]
            fold = np.random.default_rng([SEED, f, r]).permutation(N) % folds
            cv = np.zeros(len(grid))
            for k in range(folds):
                tr, te = fold != k, fold == k
                b = np.minimum((y[te] * K_LP).astype(int), K_LP - 1)
                for gi, h in enumerate(grid):
                    p = clip_norm(lp_multi(s[tr], y[tr], s[te], h, K_LP))
                    cv[gi] += -np.log(p[np.arange(len(b)), b]).mean() / folds
            h_cv = grid[int(np.argmin(cv))]
            p = to20(clip_norm(lp_multi(s, y, sq, h_cv, K_LP)))
            rows.append({"f": f, "rep": r, "method": "LP-CV", "h": h_cv, "cv_loss": cv.min(),
                         **scores(p, P0[f, r], MU0[f, r])})
        hs = [x["h"] for x in rows if x["f"] == f]
        print(f"f0 #{f + 1}: CV-LP done ({time.time() - t0:.0f} s); chosen h: median "
              f"{np.median(hs):.3f}, range {min(hs)}-{max(hs)}", flush=True)
    pd.DataFrame(rows).to_csv(RES / "fixed_lp_cv.csv", index=False)


# ---------------------------------------------------------------------------- transformer
def run_tf(name):
    import json
    from model import HistTransformer
    run = HERE / "runs" / name
    cfg = json.loads((run / "config.json").read_text())
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = HistTransformer(K=cfg.get("K", 20), qkv_std=cfg.get("qkv_std", 0.1), v_std=cfg.get("v_std")).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    d = torch.load(DATA / "fixed_tasks.pt")
    P0, MU0 = d["p0"].double().numpy(), d["mu0"].numpy()
    rows = []
    with torch.no_grad():
        for f in range(F):
            for a in range(0, R, 5):
                p = m(d["S"][f, a:a + 5].to(dev), d["Y"][f, a:a + 5].to(dev), n=N).cpu().double().numpy()
                for i in range(p.shape[0]):
                    rows.append({"f": f, "rep": a + i, "method": "TF", "h": np.nan,
                                 **scores(to20(p[i]), P0[f, a + i], MU0[f, a + i])})
            print(f"f0 #{f + 1}: transformer done", flush=True)
    df = pd.DataFrame(rows)
    df["epoch"] = ck["epoch"]
    df.to_csv(RES / f"fixed_tf_{name}.csv", index=False)


# ---------------------------------------------------------------------------- report
def report(name):
    lp = pd.read_csv(RES / "fixed_lp.csv")
    tf = pd.read_csv(RES / f"fixed_tf_{name}.csv")
    cv = pd.read_csv(RES / "fixed_lp_cv.csv")                   # h chosen per replication
    ests = {"TF": tf}
    ests["LP Thm 2"] = lp[lp.h == 0.327]
    ests["LP 5-fold CV h"] = cv
    rows = []
    for f in range(F):
        t = tf[tf.f == f].set_index("rep")
        for lab, e in ests.items():
            e = e[e.f == f].set_index("rep")
            row = {"f0": f + 1, "estimator": lab, "h_median": e.h.median(), "h_min": e.h.min(),
                   "h_max": e.h.max()}
            for k in ("kl", "dens_l2", "mean_mse"):
                row[k] = e[k].mean()
                if lab != "TF":
                    dlt = t[k] - e[k]                                         # paired over reps
                    row[f"TF-minus_{k}"] = dlt.mean()
                    row[f"se_{k}"] = dlt.std(ddof=1) / np.sqrt(len(dlt))
                    row[f"TF_wins_{k}"] = int((dlt < 0).sum())
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RES / f"fixed_compare_{name}.csv", index=False)
    pd.set_option("display.width", 200)
    print(out[["f0", "estimator", "h_median", "h_min", "h_max", "kl", "TF-minus_kl", "se_kl", "TF_wins_kl", "mean_mse",
               "TF_wins_mean_mse"]].round(4).to_string(index=False))
    figure(name, ests)


def figure(name, ests, n=N, h_thm=0.327, data=None, tag=""):
    """One column per f0: the density, then one row per metric (dots = replications)."""
    INK, INK2, GRID_C = "#191919", "#666666", "#e7e7e7"
    COLS = {"TF": "#257de0", "LP Thm 2": "#9c9c9c", "LP 5-fold CV h": "#00b894"}
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c2c2c2", "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK, "axes.labelcolor": INK2})
    d = torch.load(data or DATA / "fixed_tasks.pt")
    METRICS = [("kl", "KL(p₀ ‖ p̂)", "{:.3f}"), ("dens_l2", "density MSE 20‖p̂ − p₀‖²", "{:.3f}"),
               ("mean_mse", "MSE of the mean (μ̂ − μ₀)²", "{:.4f}")]
    fig, axes = plt.subplots(1 + len(METRICS), F, figsize=(12.5, 10.5), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1] + [1.15] * len(METRICS)})
    labs = list(ests)
    for f in range(F):
        ax = axes[0, f]
        im = ax.imshow(d["f0_grid"][f].numpy().T, origin="lower", aspect="auto", extent=(0, 1, 0, 1),
                       cmap="Blues", vmin=0, vmax=3.3)
        ax.set_title(f"f₀ #{f + 1}:  f₀(y | s)", loc="left", fontsize=8.5)
        ax.set_xlabel("s"), ax.set_ylabel("y" if f == 0 else "")
    for row, (key, name_k, fmt) in enumerate(METRICS, start=1):
        top = 1.15 * max(e[key].max() for e in ests.values())          # one scale per metric row
        for f in range(F):
            ax = axes[row, f]
            for j, lab in enumerate(labs):
                v = ests[lab][ests[lab].f == f][key].values
                x = j + np.random.default_rng(j).uniform(-0.18, 0.18, len(v))
                ax.plot(x, v, "o", ms=2.4, color=COLS[lab], alpha=0.5, mec="none")
                ax.plot([j - 0.3, j + 0.3], [v.mean()] * 2, color=INK, lw=1.6)
                ax.text(j, v.max() + 0.02 * top, fmt.format(v.mean()), ha="center", va="bottom",
                        fontsize=6.5, color=INK)
            ax.set_xticks(range(len(labs)))
            hc = ests["LP 5-fold CV h"]; hc = hc[hc.f == f].h
            ax.set_xticklabels(["TF", f"LP\nh={h_thm:.3f}", f"LP-CV\nĥ≈{hc.median():.3g}"], fontsize=7)
            ax.set_ylim(0, top)
            ax.grid(axis="y", color=GRID_C, lw=0.6)
            ax.set_title(f"f₀ #{f + 1}: {name_k}", loc="left", fontsize=8)
            if f:
                ax.set_yticklabels([])
    fig.colorbar(im, ax=axes[0, :], shrink=0.8, label="f₀(y | s)")
    fig.suptitle(f"{name}: 5 fixed densities from prior C; each replication = {n:,} context + 2,500 query rows"
                 f"{' (the model was trained at n = 2,500)' if n != N else ''}.\n"
                 "Dots: the 50 replications; bars and numbers: their mean (each metric averaged over the 2,500 queries).\n"
                 f"TF: transformer (validation-chosen checkpoint).  LP: local linear, K = 10, clipped; h = {h_thm:.3f} "
                 f"is Theorem 2's n^(−1/7).  Each metric row shares one y scale.\n"
                 f"LP-CV: h chosen on each replication's own {n:,} context rows by 5-fold CV (held-out log-loss), "
                 f"then refit on all {n:,}; ĥ = median of the 50 chosen h.",
                 x=0.01, ha="left", fontsize=9, color=INK)
    fig.savefig(RES / f"fixed_compare_{name}{tag}.png", dpi=150)
    fig.savefig(RES / f"fixed_compare_{name}{tag}.pdf")
    print("wrote", RES / f"fixed_compare_{name}{tag}.png")


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    cmd = sys.argv[1]
    {"gen": gen, "lp": run_lp, "lpcv": run_lp_cv}.get(cmd, lambda: None)()
    if cmd == "tf":
        run_tf(sys.argv[2])
    elif cmd == "report":
        report(sys.argv[2])
