"""Training curves for a run: runs/<name>/curves.png (and .pdf).

    ../sim/.venv/bin/python plot_training.py pilot_w11

Four panels against training step:
  (a) training cross-entropy (mean over 100-step windows),
  (b) validation density error K ||p_hat - p0||^2 (the 'MSE' of the binned density),
  (c) validation mean-squared error of the conditional mean (mu_hat - mu0)^2,
  (d) validation KL(p0 || p_hat), the stopping metric.
Lines: the 500-task validation subset every --eval-every steps. Dots: the full 2,000-task
validation set at the end of each epoch. Dashed grey: the uniform guess (p_hat = 1/K) on the
500-task subset; dashed orange: the uniform guess on the full set (compare the orange dots
with it, not with the grey line).
Dotted grey: the paper's local-polynomial comparator (Appendix A.3, local linear; eval_lp.py)
with K = 20 bins, at the Theorem-2 bandwidth h = 0.327 and at the validation-best h = 0.15,
clipped and renormalised like the transformer. Dash-dot: the same LP with K = 10 bins (h =
0.327 and its validation-best h = 0.1), each 10-bin probability split evenly over its two
20-bin halves, so it is scored against the same 20-bin truth (its coarser binning counts
against it). All references use the same validation tasks; they are
cached in runs/lp_refs.json.

    ../sim/.venv/bin/python plot_training.py pilot_w11 --watch    # redraw every 60 s
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
K_BINS = 20
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
})


LP_H = {"theorem": (20, 0.327), "tuned": (20, 0.15),          # name: (bins K, bandwidth h)
        "theorem_K10": (10, 0.327), "tuned_K10": (10, 0.1)}


def refs(n_sub=500):
    """Uniform guess and LP comparator on the validation subset (cached)."""
    cache = HERE / "runs" / "lp_refs.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from eval_lp import clip_norm, lp_hist, metrics, to_fine
    val = torch.load(HERE / "data" / "val.pt")
    S, Y = val["S"][:n_sub].double().numpy(), val["Y"][:n_sub].double().numpy()
    p0, mu0 = val["p0_query_K20"][:n_sub].numpy(), val["mu0_query"][:n_sub].numpy()
    b = np.minimum((Y[:, -1] * K_BINS).astype(int), K_BINS - 1)
    out = {"uniform": metrics(np.full_like(p0, 1 / K_BINS), p0, mu0, Y[:, -1]),
           "ce_true": float(np.mean(-np.log(p0[np.arange(len(p0)), b])))}
    p0_10 = p0.reshape(len(p0), 10, 2).sum(-1)            # true probabilities at K = 10
    out["ce_true_K10"] = float(np.mean(-np.log(p0_10[np.arange(len(p0)), b // 2])))
    for name, (k, h) in LP_H.items():          # K = 10 is split evenly onto the 20 bins
        out[name] = metrics(to_fine(clip_norm(lp_hist(S, Y, h, K=k))), p0, mu0, Y[:, -1])
    vp0, vmu0 = val["p0_query_K20"].numpy(), val["mu0_query"].numpy()
    out["uniform_full"] = metrics(np.full_like(vp0, 1 / K_BINS), vp0, vmu0, val["Y"][:, -1].double().numpy())
    out = json.loads(json.dumps(out, default=float))
    cache.write_text(json.dumps(out, indent=1))
    return out


def main(name):
    run = HERE / "runs" / name
    tr = pd.read_csv(run / "train_log.csv")
    ev = pd.read_csv(run / "eval_log.csv")
    sub, full = ev[ev.set == "sub"], ev[ev.set == "full"]
    ref = refs()
    cfg = json.loads((run / "config.json").read_text())
    Km = cfg.get("K", 20)
    chunks = (list(range(cfg["chunk_range"][0], cfg["chunk_range"][1] + 1)) if cfg.get("chunk_range")
              else cfg["chunks"])
    gamma = 20_000 * len(chunks)                                   # every chunk holds 20k tasks
    gamma_k = f"{gamma / 1e6:g}M" if gamma >= 1e6 else f"{gamma // 1000}k"
    spe = gamma // cfg.get("batch", 16)
    warm = bool(cfg.get("init"))           # warm start: no uniform lines, axes zoomed on the run
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True, constrained_layout=True)
    # (a) training cross-entropy, 100-step windows
    ax = axes[0, 0]
    ax.plot(tr.step, tr.train_ce, color=BLUE, lw=0.6, alpha=0.35)
    w = tr.groupby((tr.step - 1) // 100).agg(step=("step", "max"), ce=("train_ce", "mean"))
    ax.plot(w.step, w.ce, color=BLUE, lw=1.6)
    if not warm:
        ax.axhline(np.log(Km), color=INK2, lw=1, ls="--")
        ax.text(0.99, np.log(Km), f"uniform guess (log {Km})", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", color=INK2, fontsize=7)
    ce_true = ref["ce_true"] if Km == 20 else ref["ce_true_K10"]
    ax.axhline(ce_true, color=INK2, lw=1, ls=":")
    ax.text(0.99, ce_true, f"true f₀, {Km} bins (validation)", transform=ax.get_yaxis_transform(),
            ha="right", va="top", color=INK2, fontsize=7)
    ax.set_title("(a) training cross-entropy (10- and 100-step means)", loc="left")
    if warm:
        ax.set_ylim(ce_true - 0.02, max(w.ce.max(), ce_true) + 0.03 if len(w) else ce_true + 0.15)
    else:
        ax.set_ylim(ce_true - 0.05, np.log(Km) + 0.12)       # the start may be off-scale
    ax.set_ylabel("nats")
    # (b)-(d) validation metrics
    for ax, key, title in [(axes[0, 1], "dens_l2", "(b) validation density MSE  K‖p̂ − p₀‖²"),
                           (axes[1, 0], "mean_mse", "(c) validation MSE of the mean  (μ̂ − μ₀)²"),
                           (axes[1, 1], "kl", "(d) validation KL(p₀ ‖ p̂)  (stopping metric)")]:
        ax.plot(sub.step, sub[key], color=BLUE, lw=1.6, marker="o", ms=2.5, label="500-task subset",
                zorder=5)
        if len(full) and not warm:
            ax.axhline(ref["uniform_full"][key], color=ORANGE, lw=0.9, ls="--", alpha=0.8)
            ax.text(0.01, ref["uniform_full"][key], "uniform guess (full set)",
                    transform=ax.get_yaxis_transform(), ha="left", va="top", color=INK2, fontsize=7,
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=2)
        if len(full):
            ax.plot(full.step, full[key], "o", color=ORANGE, ms=4.5, mec="white", mew=1, zorder=6,
                    label="full validation (checkpoints)" if warm else "full validation (end of epoch)")
        lines = [] if warm else [("uniform", "uniform guess", "--", "bottom", 0.99)]
        if Km == 20:                       # LP lines at the run's own K only
            lines += [("theorem", "LP K=20, h = 0.327 (Thm 2)", ":", "bottom", 0.99),
                      ("tuned", "LP K=20, h = 0.15 (tuned)", ":", "top", 0.99)]
        else:
            lines += [("theorem_K10", "LP K=10, h = 0.327 (Thm 2)", ":", "bottom", 0.99),
                      ("tuned_K10", "LP K=10, h = 0.1 (tuned; LP-CV is about here)", ":", "top", 0.99)]
        for r, label, ls, va, x in lines:
            ax.axhline(ref[r][key], color=INK2, lw=1, ls=ls)
            ax.text(x, ref[r][key], label, transform=ax.get_yaxis_transform(),
                    ha="right" if x > 0.5 else "left", va=va, color=INK2, fontsize=7,
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=2)
        ax.set_title(title, loc="left")
        top = 1.3 * max(ref["uniform"][key], sub[key].iloc[1:].max() if len(sub) > 1 else 0)
        if warm:                                          # zoom: the run and the LP lines
            lp_top = ref["theorem" if Km == 20 else "theorem_K10"][key]
            top = 1.15 * max(lp_top, sub[key].max() if len(sub) else 0)
        ax.set_ylim(0, top)
        off = sub[sub[key] > top]
        for st, val in zip(off.step, off[key]):          # off-scale points (e.g. the start)
            ax.annotate(f"{val:.2f} ↑", (st, top), xytext=(3, -10), textcoords="offset points",
                        color=INK2, fontsize=7)
    axes[0, 1].legend(loc="center left", fontsize=7, labelcolor=INK2)
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=0.6)
    for ax in axes[1]:
        ax.set_xlabel(f"training step ({spe:,} steps = 1 epoch)")
    last = int(tr.step.max()) if len(tr) else 0
    fig.suptitle(f"{name}: K = {Km} bins, width 11, Q,K init SD {cfg.get('qkv_std', 0.1)}, V {cfg.get('v_std') if cfg.get('v_std') is not None else cfg.get('qkv_std', 0.1)}\n"
                 f"n = 2500, Γ = {gamma_k}, lr {cfg['lr']:g}{', warm start' if cfg.get('init') else ''}  (step {last:,})\n"
                 f"(b)–(d): validation, scored against the true 20-bin probabilities",
                 x=0.01, ha="left", fontsize=9, color=INK)
    fig.savefig(run / "curves.png")
    fig.savefig(run / "curves.pdf")
    print("wrote", run / "curves.png")


if __name__ == "__main__":
    if "--watch" in sys.argv:
        while True:
            try:
                main(sys.argv[1])
            except Exception as e:          # e.g. a log line half-written; try again next round
                print("skipped:", e)
            plt.close("all")
            time.sleep(60)
    main(sys.argv[1])
