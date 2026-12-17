"""The fixed-density comparison at other context sizes n (Fuyu, 2026-12-17).

The transformer was trained at n = 2,500. Here the SAME five f0 as fixed_tasks.py (same seed)
get fresh replications with n context rows (n = 500 or 10,000) and, as before, 2,500 query
rows each; everything else as in fixed_tasks.py (README §5.21).

    ../sim/.venv/bin/python fixed_tasks_n.py gen 500             # data/fixed_tasks_n500.pt
    ../sim/.venv/bin/python fixed_tasks_n.py lp 500 [f]          # LP-CV + Theorem-2 LP (CPU)
    ../sim/.venv/bin/python fixed_tasks_n.py tf 500 tf_n2500_s87500
    ../sim/.venv/bin/python fixed_tasks_n.py report 500 tf_n2500_s87500
    ../sim/.venv/bin/python fixed_tasks_n.py summary tf_n2500_s87500 500 2500 10000

Estimators at each n: the transformer (best.pt, unchanged; its attention averages over the n
context rows, so any n can be fed); LP-CV (h chosen by 5-fold CV on the replication's own n
context rows, grid 0.05-0.5, refit on all n); LP at Theorem 2's h = n^(-1/7) for that n.
n = 2,500 results are read from fixed_tasks.py's files.
"""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import fixed_tasks as ft
from prior import PriorC

Q = 2500                                     # query rows per replication, every n
METRICS = [("kl", "KL(p₀ ‖ p̂)"), ("dens_l2", "density MSE 20‖p̂ − p₀‖²"),
           ("mean_mse", "MSE of the mean (μ̂ − μ₀)²")]


def data_path(n):
    return ft.DATA / ("fixed_tasks.pt" if n == ft.N else f"fixed_tasks_n{n}.pt")


def h_thm(n):
    return n ** (-1 / 7)


def gen(n):
    prior = PriorC(1, 2, device="cpu", dtype=torch.float64)
    tasks = prior.draw(ft.F, torch.Generator().manual_seed(ft.SEED))   # the same five f0
    g = torch.Generator().manual_seed(ft.SEED + n)                     # fresh rows for this n
    S_all, Y_all, P_all, M_all = [], [], [], []
    for r in range(ft.R):
        S, Y = tasks.sample(n + Q, g)                                  # (F, n+Q, 1), (F, n+Q)
        Sq = S[:, n:]
        P = torch.cat([tasks.bin_probs(Sq[:, a:a + 500], ft.KF) for a in range(0, Q, 500)], 1)
        M = torch.cat([tasks.mean(Sq[:, a:a + 500]) for a in range(0, Q, 500)], 1)
        S_all.append(S[..., 0]), Y_all.append(Y), P_all.append(P), M_all.append(M)
    sg = torch.linspace(0, 1, 101, dtype=torch.float64)[None, :, None].expand(ft.F, -1, -1)
    out = {"S": torch.stack(S_all, 1).float(), "Y": torch.stack(Y_all, 1).float(),
           "p0": torch.stack(P_all, 1).float(), "mu0": torch.stack(M_all, 1),
           "f0_grid": tasks.density(sg).float(), "sgrid": sg[0, :, 0],
           "meta": {"F": ft.F, "R": ft.R, "n": n, "q": Q, "seed_f0": ft.SEED, "seed_rows": ft.SEED + n,
                    "rows": "1..n context, n+1..n+q queries"}}
    ref = torch.load(ft.DATA / "fixed_tasks.pt")["f0_grid"]
    assert torch.allclose(ref, out["f0_grid"]), "not the same five f0"
    torch.save(out, data_path(n))
    print("wrote", data_path(n), "(same five f0 as fixed_tasks.pt: checked)")


def run_lp(n, fs):
    d = torch.load(data_path(n))
    S, Y = d["S"].double().numpy(), d["Y"].double().numpy()
    P0, MU0 = d["p0"].double().numpy(), d["mu0"].numpy()
    grid = sorted(ft.GRID + ft.FINE)
    for f in fs:
        rows, t0 = [], time.time()
        for r in range(ft.R):
            s, y, sq = S[f, r, :n], Y[f, r, :n], S[f, r, n:]
            fold = np.random.default_rng([ft.SEED, f, r, n]).permutation(n) % 5
            cv = np.zeros(len(grid))
            for k in range(5):
                tr, te = fold != k, fold == k
                b = np.minimum((y[te] * ft.K_LP).astype(int), ft.K_LP - 1)
                for gi, h in enumerate(grid):
                    p = ft.clip_norm(ft.lp_multi(s[tr], y[tr], s[te], h, ft.K_LP))
                    cv[gi] += -np.log(p[np.arange(len(b)), b]).mean() / 5
            h_cv = grid[int(np.argmin(cv))]
            p = ft.to20(ft.clip_norm(ft.lp_multi(s, y, sq, h_cv, ft.K_LP)))
            rows.append({"f": f, "rep": r, "method": "LP-CV", "h": h_cv, "cv_loss": cv.min(),
                         **ft.scores(p, P0[f, r], MU0[f, r])})
            p = ft.to20(ft.clip_norm(ft.lp_multi(s, y, sq, h_thm(n), ft.K_LP)))
            rows.append({"f": f, "rep": r, "method": "LP-Thm2", "h": h_thm(n), "cv_loss": np.nan,
                         **ft.scores(p, P0[f, r], MU0[f, r])})
        pd.DataFrame(rows).to_csv(ft.RES / f"fixed_lp_n{n}_f{f}.csv", index=False)
        hs = [x["h"] for x in rows if x["method"] == "LP-CV"]
        print(f"n={n} f0 #{f + 1}: LP done ({time.time() - t0:.0f} s); CV h median {np.median(hs):.3f}, "
              f"range {min(hs)}-{max(hs)}", flush=True)


def run_tf(n, name):
    from model import HistTransformer
    run = ft.HERE / "runs" / name
    cfg = json.loads((run / "config.json").read_text())
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = HistTransformer(K=cfg.get("K", 20), qkv_std=cfg.get("qkv_std", 0.1), v_std=cfg.get("v_std")).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    d = torch.load(data_path(n))
    P0, MU0 = d["p0"].double().numpy(), d["mu0"].numpy()
    bs = max(1, 12_500 // (n + Q))                                     # replications per pass
    rows = []
    with torch.no_grad():
        for f in range(ft.F):
            for a in range(0, ft.R, bs):
                p = m(d["S"][f, a:a + bs].to(dev), d["Y"][f, a:a + bs].to(dev), n=n).cpu().double().numpy()
                for i in range(p.shape[0]):
                    rows.append({"f": f, "rep": a + i, "method": "TF", "h": np.nan,
                                 **ft.scores(ft.to20(p[i]), P0[f, a + i], MU0[f, a + i])})
            print(f"n={n} f0 #{f + 1}: transformer done", flush=True)
    pd.DataFrame(rows).assign(epoch=ck["epoch"], step=ck["step"]).to_csv(
        ft.RES / f"fixed_tf_{name}_n{n}.csv", index=False)


def load(n, name):
    """The three estimators at context size n: dict label -> per-replication frame."""
    if n == ft.N:
        lp = pd.read_csv(ft.RES / "fixed_lp.csv")
        return {"TF": pd.read_csv(ft.RES / f"fixed_tf_{name}.csv"),
                "LP Thm 2": lp[lp.h == 0.327], "LP 5-fold CV h": pd.read_csv(ft.RES / "fixed_lp_cv.csv")}
    lp = pd.concat([pd.read_csv(ft.RES / f"fixed_lp_n{n}_f{f}.csv") for f in range(ft.F)])
    return {"TF": pd.read_csv(ft.RES / f"fixed_tf_{name}_n{n}.csv"),
            "LP Thm 2": lp[lp.method == "LP-Thm2"], "LP 5-fold CV h": lp[lp.method == "LP-CV"]}


def table(n, ests):
    rows = []
    tf = ests["TF"]
    for f in range(ft.F):
        t = tf[tf.f == f].set_index("rep")
        for lab, e in ests.items():
            e = e[e.f == f].set_index("rep")
            row = {"n": n, "f0": f + 1, "estimator": lab, "h_median": e.h.median()}
            for k, _ in METRICS:
                row[k] = e[k].mean()
                if lab != "TF":
                    dlt = t[k] - e[k]
                    row[f"TF-minus_{k}"] = dlt.mean()
                    row[f"se_{k}"] = dlt.std(ddof=1) / np.sqrt(len(dlt))
                    row[f"TF_wins_{k}"] = int((dlt < 0).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def report(n, name):
    ests = load(n, name)
    out = table(n, ests)
    out.to_csv(ft.RES / f"fixed_compare_{name}_n{n}.csv", index=False)
    pd.set_option("display.width", 220)
    cv = out[out.estimator == "LP 5-fold CV h"].set_index("f0")
    tfm = out[out.estimator == "TF"].set_index("f0")
    show = pd.DataFrame({"CV h": cv.h_median, **{f"TF {k}": tfm[k] for k, _ in METRICS},
                         **{f"CV {k}": cv[k] for k, _ in METRICS},
                         **{f"wins {k}": cv[f"TF_wins_{k}"] for k, _ in METRICS}})
    print(f"n = {n}:\n" + show.round(4).to_string())
    ft.figure(name, ests, n=n, h_thm=h_thm(n), data=data_path(n), tag=f"_n{n}")


def summary(name, ns):
    """How the transformer / LP-CV ratio moves with n (the model was trained at n = 2,500)."""
    tab = pd.concat([table(n, load(n, name)) for n in ns])
    tab.to_csv(ft.RES / f"fixed_compare_{name}_by_n.csv", index=False)
    INK, INK2, GRID_C, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c2c2c2", "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK, "axes.labelcolor": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), constrained_layout=True)
    for ax, (k, title) in zip(axes, METRICS):
        tf = tab[tab.estimator == "TF"].set_index(["n", "f0"])[k]
        cv = tab[tab.estimator == "LP 5-fold CV h"].set_index(["n", "f0"])[k]
        ratio = (tf / cv).unstack("f0")                                # rows n, columns f0
        for f in ratio.columns:
            ax.plot(ratio.index, ratio[f], color="#9c9c9c", lw=0.9, marker="o", ms=3, zorder=3)
            ax.text(ratio.index[-1] * 1.08, ratio[f].iloc[-1], f"#{f}", color=INK2, fontsize=6.5,
                    va="center")
        gm = np.exp(np.log(ratio.to_numpy()).mean(1))
        gm = pd.Series(gm, index=ratio.index)                             # geometric mean over f0
        ax.plot(gm.index, gm, color=BLUE, lw=2, marker="o", ms=5, zorder=4,
                label="geometric mean over the 5 f₀")
        for x, v in gm.items():
            ax.annotate(f"{v:.2f}", (x, v), xytext=(-7, 0), textcoords="offset points", ha="right",
                        va="center", bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85),
                        color=INK, fontsize=7, zorder=5)
        ax.axhline(1, color=INK, lw=1)
        ax.axvline(ft.N, color=INK2, lw=0.8, ls=":")
        ax.text(ft.N, ax.get_ylim()[1], " trained at\n n = 2,500", color=INK2, fontsize=6.5, va="top")
        ax.set_xscale("log")
        ax.set_xticks(ns), ax.set_xticklabels([f"{x:,}" for x in ns]), ax.minorticks_off()
        ax.set_xlim(min(ns) / 1.4, max(ns) * 1.5)
        ax.set_title(f"{title}: transformer / LP-CV", loc="left")
        ax.set_xlabel("context rows n")
        ax.grid(axis="y", color=GRID_C, lw=0.6)
    axes[0].set_ylabel("ratio of means (below 1: transformer better)")
    axes[0].legend(loc="upper left", fontsize=7, labelcolor=INK2)
    fig.suptitle(f"{name} vs LP with 5-fold CV h, by context size n; the same 5 fixed f₀, 50 replications "
                 f"and 2,500 queries each. Grey: each f₀ (#1–#5).",
                 x=0.01, ha="left", fontsize=9, color=INK)
    fig.savefig(ft.RES / f"fixed_compare_{name}_by_n.png", dpi=150)
    fig.savefig(ft.RES / f"fixed_compare_{name}_by_n.pdf")
    print("wrote", ft.RES / f"fixed_compare_{name}_by_n.png")
    w = tab.pivot_table(index=["n", "estimator"], values=[k for k, _ in METRICS], aggfunc="mean")
    print("means over the 5 f0:\n" + w.round(4).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        gen(int(sys.argv[2]))
    elif cmd == "lp":
        n = int(sys.argv[2])
        run_lp(n, [int(sys.argv[3])] if len(sys.argv) > 3 else range(ft.F))
    elif cmd == "tf":
        run_tf(int(sys.argv[2]), sys.argv[3])
    elif cmd == "report":
        report(int(sys.argv[2]), sys.argv[3])
    elif cmd == "summary":
        summary(sys.argv[2], [int(x) for x in sys.argv[3:]])
