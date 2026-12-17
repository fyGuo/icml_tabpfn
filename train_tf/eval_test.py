"""Score a run's saved checkpoints on the 10,000-task test set; draw test curves.

    ../sim/.venv/bin/python eval_test.py pilot_K10_v0

Checkpoints: the starting model (step 0, rebuilt from the run's seed and config) and every
runs/<name>/epochNN.pt. Metrics are the same as train.evaluate (against the exact 20-bin
targets; a K < 20 model is split evenly onto the 20 bins). References, on the same test
tasks: the uniform guess and the LP comparator (eval_lp.py) at the run's K, at h = 0.327
(Theorem 2) and at the h tuned on validation. Model selection stays on the validation set
(best.pt); the test curve is reported, never used to choose.

Writes runs/<name>/test_eval.csv and runs/<name>/test_curves.{png,pdf}.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from eval_lp import clip_norm, lp_hist, metrics, to_fine
from model import HistTransformer
from train import evaluate

HERE = Path(__file__).resolve().parent
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"
LP_H = {20: {"theorem": 0.327, "tuned": 0.15}, 10: {"theorem": 0.327, "tuned": 0.1}}
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
})


def model_for(cfg):
    return HistTransformer(K=cfg.get("K", 20), qkv_std=cfg.get("qkv_std", 0.1), v_std=cfg.get("v_std"))


def score_checkpoints(name, dev):
    run = HERE / "runs" / name
    cfg = json.loads((run / "config.json").read_text())
    test = torch.load(HERE / "data" / "test.pt")
    idx = torch.arange(len(test["S"]))
    rows = []
    torch.manual_seed(cfg.get("seed", 0))                  # the starting model, as in train.py
    m = model_for(cfg).to(dev)
    if cfg.get("init"):                                    # warm start: step 0 is that checkpoint
        m.load_state_dict(torch.load(cfg["init"], map_location=dev, weights_only=False)["model"])
    rows.append({"epoch": 0, "step": 0, **evaluate(m, test, idx)})
    cks = sorted(list(run.glob("epoch*.pt")) + list(run.glob("step*.pt")),
                 key=lambda f: torch.load(f, map_location="cpu", weights_only=False)["step"])
    for f in cks:
        ck = torch.load(f, map_location=dev, weights_only=False)
        m = model_for(cfg).to(dev)
        m.load_state_dict(ck["model"])
        rows.append({"epoch": ck["epoch"], "step": ck["step"], **evaluate(m, test, idx)})
        print(f"{f.name}: test KL {rows[-1]['kl']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(run / "test_eval.csv", index=False)
    return df, cfg, test


def lp_refs(test, K):
    S, Y = test["S"].double().numpy(), test["Y"].double().numpy()
    p0, mu0 = test["p0_query_K20"].numpy(), test["mu0_query"].numpy()
    out = {"uniform": metrics(np.full_like(p0, 1 / 20), p0, mu0, Y[:, -1])}
    for k, h in LP_H[K].items():
        out[k] = metrics(to_fine(clip_norm(lp_hist(S, Y, h, K=K))), p0, mu0, Y[:, -1])
    return out


def plot(name, df, cfg, ref, K):
    run = HERE / "runs" / name
    bk = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    best_step, best_ep = bk["step"], bk["epoch"]
    warm = bool(cfg.get("init"))     # warm start: step 0 = the init checkpoint, every checkpoint
                                     # saved, so one connected line; no uniform line; zoomed axes
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), constrained_layout=True)
    for ax, key, title in [(axes[0], "kl", "test KL(p₀ ‖ p̂)"),
                           (axes[1], "dens_l2", "test density MSE  20‖p̂ − p₀‖²"),
                           (axes[2], "mean_mse", "test MSE of the mean  (μ̂ − μ₀)²")]:
        ep = df if warm else df[df.epoch > 0]
        ax.plot(ep.step, ep[key], color=BLUE, lw=1.6, marker="o", ms=4, zorder=5,
                label="transformer (saved checkpoints)")
        st = df[df.epoch == 0]
        ax.plot(st.step, st[key], "o", color=BLUE, ms=4, zorder=5)            # the start
        if not warm and len(ep) and ep.epoch.min() > 1:                                    # unsaved epochs: no line
            ax.plot([0, ep.step.min()], [st[key].iloc[0], ep[key].iloc[0]], color=BLUE, lw=0.8,
                    ls=(0, (1, 3)), zorder=4)
            ax.text(ep.step.min() / 2, (st[key].iloc[0] + ep[key].iloc[0]) / 2,
                    f"epochs 1–{ep.epoch.min() - 1}\nnot saved", color=INK2, fontsize=7,
                    ha="left", va="bottom")
        b = df[df.step == best_step]
        ax.plot(b.step, b[key], "o", color=ORANGE, ms=7, mec="white", mew=1.2, zorder=6,
                label=f"chosen on validation (step {best_step:,}, epoch {best_ep})")
        if warm:
            ax.annotate(f"{b[key].iloc[0]:.4f}", (b.step.iloc[0], b[key].iloc[0]), xytext=(-4, 7),
                        textcoords="offset points", ha="right", color=INK, fontsize=7, zorder=7)
        refs = [("theorem", f"LP K={K}, h = 0.327 (Thm 2)", ":", "bottom", 0.99),
                ("tuned", f"LP K={K}, h = {LP_H[K]['tuned']} (tuned; LP-CV is about here)"
                 if warm else f"LP K={K}, h = {LP_H[K]['tuned']} (tuned)", ":", "top",
                 0.01 if warm else 0.99)]
        if not warm:
            refs.insert(0, ("uniform", "uniform guess", "--", "bottom", 0.99))
        for r, label, ls, va, x in refs:
            ax.axhline(ref[r][key], color=INK2, lw=1, ls=ls)
            ax.text(x, ref[r][key], label, transform=ax.get_yaxis_transform(),
                    ha="right" if x > 0.5 else "left", va=va,
                    color=INK2, fontsize=7, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85),
                    zorder=2)
        top = 1.3 * max(ref["uniform"][key], df[key].iloc[1:].max() if len(df) > 1 else 0)
        if warm:
            top = 1.15 * max(ref["theorem"][key], df[key].max())
        ax.set_ylim(0, top)
        for st, v in zip(df.step[df[key] > top], df[key][df[key] > top]):
            ax.annotate(f"{v:.2f} ↑", (st, top), xytext=(3, -10), textcoords="offset points",
                        color=INK2, fontsize=7)
        ax.set_title(title, loc="left")
        ax.set_xlabel("training step")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].legend(loc="lower left" if warm else "center left", fontsize=7, labelcolor=INK2)
    pts = ("step 0 (the warm start) and every saved checkpoint" if warm
           else "step 0 and each saved epoch")
    fig.suptitle(f"{name} on the 10,000-task test set (K = {K}; scored against the true 20-bin "
                 f"probabilities).\nPoints: {pts}.",
                 x=0.01, ha="left", fontsize=9, color=INK)
    fig.savefig(run / "test_curves.png")
    fig.savefig(run / "test_curves.pdf")
    print("wrote", run / "test_curves.png")


if __name__ == "__main__":
    name = sys.argv[1]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    df, cfg, test = score_checkpoints(name, dev)
    K = cfg.get("K", 20)
    ref = lp_refs(test, K)
    print(df.round(4).to_string(index=False))
    print({k: {m: round(float(v), 4) for m, v in r.items()} for k, r in ref.items()})
    plot(name, df, cfg, ref, K)
