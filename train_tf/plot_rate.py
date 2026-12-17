"""Convergence in n of the MSE of the conditional mean, for one fixed f0 (Fuyu, 2026-12-17).

    ../sim/.venv/bin/python plot_rate.py tf_n2500_s87500 1        # f0 #1 -> results/rate_mean_<run>_f1.pdf

log-log plot of (mu_hat - mu0)^2 (averaged over the 2,500 queries, then over the 50
replications) against the context size n = 500, 2,500, 10,000, for the transformer, LP-CV and
LP at Theorem 2's h = n^(-1/7); slopes by least squares on the three points, and per segment.
Dashed: reference slope -4/5, the minimax rate for a beta = 2 regression function in d = 1
(the conditional mean is one). The binning floor (error of the mean from the TRUE 10-bin
probabilities) is computed and stated in the title; it is far below every point.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import fixed_tasks as ft
import fixed_tasks_n as fn

NS = [500, 2500, 10000]
COLS = {"TF": "#257de0", "LP 5-fold CV h": "#00b894", "LP Thm 2": "#9c9c9c", "TabPFN-3.5": "#8e5bd6",
        "LP-mean-CV": "#e07b00"}
LABS = {"TF": "our transformer", "LP 5-fold CV h": "LP via bin probabilities, 5-fold CV ĥ", "LP Thm 2": "LP via bin probabilities, h = n^(−1/7) (Thm 2)",
        "TabPFN-3.5": "TabPFN-3.5 (out of the box)", "LP-mean-CV": "LP for the mean directly, 5-fold CV ĥ"}
INK, INK2, GRID_C = "#191919", "#666666", "#e7e7e7"


def binning_floor(f):
    """(mu from the true 10-bin probabilities, split evenly onto 20 bins - mu0)^2, all n pooled."""
    vals = []
    for n in NS:
        d = torch.load(fn.data_path(n))
        p0 = d["p0"][f].double()                                       # (R, Q, 20)
        p10 = p0.reshape(*p0.shape[:-1], 10, 2).sum(-1)
        p = p10.repeat_interleave(2, -1) / 2
        mu = (p * torch.tensor(ft.MID)).sum(-1)
        vals.append(((mu - d["mu0"][f].double()) ** 2).mean().item())
    return float(np.mean(vals))


def main(name, f0):
    f = f0 - 1
    rows, per = [], {}
    tp = ft.RES / f"fixed_tabpfn_mean_f{f0}.csv"
    tp = pd.read_csv(tp) if tp.exists() else None
    for n in NS:
        ests = {lab: e[e.f == f].set_index("rep").mean_mse for lab, e in fn.load(n, name).items()}
        if tp is not None and (tp.n == n).sum() == ft.R:
            ests["TabPFN-3.5"] = tp[tp.n == n].set_index("rep").mean_mse
        lm = ft.RES / f"fixed_lp_mean_f{f0}_n{n}.csv"
        if lm.exists():
            ests["LP-mean-CV"] = pd.read_csv(lm).set_index("rep").mean_mse
        for lab, v in ests.items():
            rows.append({"n": n, "method": lab, "mse": v.mean(), "se": v.std(ddof=1) / np.sqrt(len(v))})
            per[(n, lab)] = v
    df = pd.DataFrame(rows)
    for who, others in [("TabPFN-3.5", ("TF", "LP 5-fold CV h")),
                        ("LP-mean-CV", ("TF", "TabPFN-3.5", "LP 5-fold CV h"))]:
        if (NS[0], who) not in per:
            continue
        print(f"paired over the 50 replications ({LABS[who]} vs ...): wins, MSE ratio")
        for n in NS:
            for lab in others:
                if (n, lab) in per:
                    a, b = per[(n, who)], per[(n, lab)]
                    print(f"  n={n:>5} vs {LABS[lab]:<28}: better in {int((a < b).sum())}/50, "
                          f"MSE ratio {a.mean() / b.mean():.2f}")
    floor = binning_floor(f)
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c2c2c2", "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK, "axes.labelcolor": INK2})
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    out, labels = [], []
    for lab in [m for m in ["LP Thm 2", "LP 5-fold CV h", "TF", "TabPFN-3.5", "LP-mean-CV"] if m in set(df.method)]:
        d = df[df.method == lab]
        if len(d) < len(NS):
            continue
        slope, icpt = np.polyfit(np.log(d.n), np.log(d.mse), 1)
        out.append((lab, slope))
        seg = np.diff(np.log(d.mse.values)) / np.diff(np.log(d.n.values))
        ax.errorbar(d.n, d.mse, yerr=2 * d.se, color=COLS[lab], lw=2, marker="o", ms=6,
                    mec="white", mew=1.2, capsize=0, zorder=4)
        labels.append([d.mse.iloc[-1], f"{LABS[lab]}\nslope {slope:.2f}  ({seg[0]:.2f}, then {seg[1]:.2f})", INK])
    cv = df[df.method == "LP 5-fold CV h"]
    x = np.array([NS[0], NS[-1]], float)
    ax.plot(x, cv.mse.iloc[0] / 3.5 * (x / NS[0]) ** (-0.8), color=INK2, lw=1, ls="--", zorder=2)
    labels.append([cv.mse.iloc[0] / 3.5 * (NS[-1] / NS[0]) ** (-0.8),
                   "reference: slope −4/5\n(β = 2 regression rate)", INK2])
    labels.sort(key=lambda t: t[0])                      # spread end labels: >= 0.2 decades apart
    ys = [np.log10(t[0]) for t in labels]
    for _ in range(200):
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < 0.2:
                mid, ys[i - 1], ys[i] = (ys[i] + ys[i - 1]) / 2, None, None
                ys[i - 1], ys[i] = mid - 0.1, mid + 0.1
    for (y0, txt, col), y in zip(labels, ys):
        ax.annotate(txt, (NS[-1], y0), xytext=(NS[-1] * 1.12, 10 ** y), color=col, fontsize=7.5,
                    va="center", arrowprops=dict(arrowstyle="-", color="#c2c2c2", lw=0.6,
                                                 shrinkA=0, shrinkB=4))
    ax.axvline(ft.N, color=INK2, lw=0.8, ls=":")
    ax.text(ft.N * 1.03, ax.get_ylim()[1], "transformer trained at n = 2,500", color=INK2, fontsize=7,
            va="top")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xticks(NS), ax.set_xticklabels([f"{x:,}" for x in NS]), ax.minorticks_off()
    ax.set_xlim(NS[0] / 1.3, NS[-1] * 6.5)
    lo = min(df.mse.min(), cv.mse.iloc[0] / 3.5 * (NS[-1] / NS[0]) ** (-0.8)) / 1.6
    ax.set_ylim(lo, df.mse.max() * 1.6)
    yt = [t for t in [5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2] if lo <= t <= df.mse.max() * 1.6]
    ax.set_yticks(yt), ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.grid(color=GRID_C, lw=0.6)
    ax.set_xlabel("context rows n (log scale)")
    ax.set_ylabel("MSE of the conditional mean (log scale)")
    ax.set_title(f"f₀ #{f0}: MSE of the mean (μ̂ − μ₀)² against n; means over 50 replications × 2,500 queries.\n"
                 f"Bars: ±2 SE.  Slopes: least squares on log–log over the 3 points, then per segment.\n"
                 f"Binning floor (mean from the true 10-bin probabilities): {floor:.1e}, far below the chart.",
                 loc="left", fontsize=8.5)
    for ext in ("png", "pdf"):
        fig.savefig(ft.RES / f"rate_mean_{name}_f{f0}.{ext}", dpi=170)
    print(df.pivot(index="n", columns="method", values="mse").to_string(float_format="{:.2e}".format))
    print("slopes:", {LABS[k]: round(v, 3) for k, v in out}, "| binning floor", f"{floor:.2e}")
    print("wrote", ft.RES / f"rate_mean_{name}_f{f0}.png")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
