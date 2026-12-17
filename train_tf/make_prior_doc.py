"""Figures and numbers for doc/prior_C.tex (prior C: random conditional densities), then
compile with tectonic.   ../sim/.venv/bin/python make_prior_doc.py"""
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import find_peaks

import torch

from prior import YGRID, DensityTask, PriorC, location_task_A

HERE = Path(__file__).resolve().parent
DOC = HERE / "doc"
FIG = DOC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("blues", BLUES)
SLICE_COL = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]   # ordered s: light -> dark
ORANGE = "#f47230"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
})

S_GRID = np.linspace(0, 1, 201)[:, None]
REPS = [0, 1, 2]


def heat(ax, t, title, vmax):
    f = t.density(S_GRID)
    ax.imshow(f.T[::-1], extent=[0, 1, 0, 1], aspect="auto", cmap=CMAP, vmin=0, vmax=vmax,
              interpolation="bilinear")
    ax.plot(S_GRID[:, 0], t.mean(S_GRID), color=ORANGE, lw=1.5)
    ax.set_title(title, loc="left")
    ax.set_xlabel("s")
    return f


def fig_step1():
    """Step 1: m_1(s) for three tasks, at beta = 1 and 2 (same random signs)."""
    S = np.linspace(0, 1, 4097)[:, None]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9), sharey=True, constrained_layout=True)
    for ax, rep in zip(axes, REPS):
        for beta, c, lw in [(1, "#84b9f3", 1.0), (2, "#0e3d7e", 1.4)]:
            t = DensityTask(1, beta, rep)
            ax.plot(S[:, 0], t.coef(S)[:, 0] / t.amp[0], color=c, lw=lw, label=f"β = {beta}")
        ax.set_title(f"task {rep + 1}: m₁(s)", loc="left")
        ax.set_xlabel("s")
        ax.set_xlim(0, 1)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, labelcolor=INK2)
    fig.savefig(FIG / "step1.pdf")
    plt.close(fig)


def fig_heatmaps():
    vmax = 3.2
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True, sharey=True,
                             constrained_layout=True)
    for i, beta in enumerate([1, 2]):
        for j, rep in enumerate(REPS):
            heat(axes[i, j], DensityTask(1, beta, rep), f"task {rep + 1},  β = {beta}", vmax)
        axes[i, 0].set_ylabel("y")
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("f₀(y | s)", color=INK2)
    cb.outline.set_visible(False)
    fig.savefig(FIG / "heatmaps.pdf")
    plt.close(fig)


def fig_slices():
    s_vals = [0.1, 0.3, 0.5, 0.7, 0.9]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True, constrained_layout=True)
    for ax, rep in zip(axes, REPS):
        t = DensityTask(1, 1, rep)
        f = t.density(np.array(s_vals)[:, None])
        for k, (sv, c) in enumerate(zip(s_vals, SLICE_COL)):
            ax.plot(YGRID, f[k], color=c, lw=1.6, label=f"s = {sv}")
        ax.set_title(f"task {rep + 1},  β = 1", loc="left")
        ax.set_xlabel("y")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("f₀(y | s)")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, labelcolor=INK2)
    fig.savefig(FIG / "slices.pdf")
    plt.close(fig)


def fig_sample_and_bins():
    t = DensityTask(1, 1, 0)
    rng = np.random.default_rng(3)
    S, Y = t.sample(300, rng)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    heat(ax, t, "task 1, β = 1: n = 300 draws of (S, Y)", 3.2)
    ax.scatter(S[:, 0], Y, s=6, color=INK, lw=0, alpha=0.8)
    ax.set_ylabel("y")
    s0 = 0.5
    ax.axvline(s0, color=INK2, lw=0.8, ls="--")

    ax = axes[1]
    f = t.density(np.array([[s0]]))[0]
    ax.plot(YGRID, f, color=INK, lw=1.6, label="f₀(y | s)")
    for K, c in [(8, "#84b9f3"), (32, "#1b64be")]:
        p = t.bin_probs(np.array([[s0]]), K)[0]
        edges = np.linspace(0, 1, K + 1)
        ax.stairs(K * p, edges, color=c, lw=1.4, label=f"f₀,K, K = {K}")
    ax.set_title(f"s = {s0}: density and its K-bin histogram", loc="left")
    ax.set_xlabel("y")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(fontsize=7, labelcolor=INK2, loc="upper left")
    fig.savefig(FIG / "sample_bins.pdf")
    plt.close(fig)


def fig_prior_A():
    s_vals = [0.1, 0.3, 0.5, 0.7, 0.9]
    t = DensityTask(1, 1, 0)
    m = 0.2 + 0.6 * (np.tanh(2 * (t.mean(np.array(s_vals)[:, None]) - 0.5)) + 1) / 2
    f = location_task_A(m)
    fig, ax = plt.subplots(figsize=(3.4, 2.2), constrained_layout=True)
    for k, (sv, c) in enumerate(zip(s_vals, SLICE_COL)):
        ax.plot(YGRID, f[k], color=c, lw=1.6, label=f"s = {sv}")
    ax.set_title("Control prior A: only the location moves", loc="left")
    ax.set_xlabel("y")
    ax.set_ylabel("f(y | s)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(fontsize=7, labelcolor=INK2)
    fig.savefig(FIG / "prior_A.pdf")
    plt.close(fig)


def smoothness(reps=10):
    """Fitted exponent of the largest second difference of m (d = 1):
    sup_s |m(s + h) - 2 m(s) + m(s - h)| ~ h^beta for a Holder-Zygmund-beta function, beta < 2.
    Default levels (jmax = 12, h = 2^-3 .. 2^-9) and a deeper series (jmax = 17,
    h = 2^-6 .. 2^-12)."""
    out = {}
    M = 2 ** 18
    x = np.arange(M)[:, None] / M
    names = {0.5: "Half", 1.0: "One", 1.5: "OneHalf", 2.0: "Two"}
    for tag, jmax, ks in [("slope", 12, np.arange(3, 10)), ("deep", 17, np.arange(6, 13))]:
        for beta, nm in names.items():
            sl = []
            for rep in range(reps):
                t = DensityTask(1, beta, rep, J=1, rho=1.0, jmax=jmax)
                m = t.coef(x)[:, 0]
                w = [np.max(np.abs(np.roll(m, -2 ** (18 - k)) - 2 * m + np.roll(m, 2 ** (18 - k))))
                     for k in ks]
                sl.append(-np.polyfit(ks * np.log(2), np.log(w), 1)[0])
            out[f"{tag}{nm}"] = f"{np.mean(sl):.2f}"
    return out


def timing(reps=5):
    """Seconds per pretraining batch: 40 new tasks x 6400 rows (16 sequences of 400),
    float32, on the GPU (MPS) if available."""
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
    out = {"timedev": "the GPU (MPS)" if dev == "mps" else "the CPU"}
    for d, name in [(1, "One"), (2, "Two"), (3, "Three"), (4, "Four")]:
        p = PriorC(d, 1, device=dev, dtype=torch.float32)
        gen = torch.Generator(device=dev).manual_seed(0)
        p.draw(40, gen).sample(6400, gen)                 # warm-up
        sync()
        t0 = time.time()
        for _ in range(reps):
            p.draw(40, gen).sample(6400, gen)
        sync()
        out[f"time{name}"] = f"{(time.time() - t0) / reps:.2f}"
    return out


def numbers():
    """Diagnostics over 100 tasks (d = 1, default parameters) and a sampler check."""
    out = {}
    for beta in [1, 2]:
        fmin, fmax, acc, mr, sr, bim = [], [], [], [], [], []
        S = np.linspace(0, 1, 101)[:, None]
        for rep in range(100):
            t = DensityTask(1, beta, rep)
            f = t.density(S)
            fmin.append(f.min()); fmax.append(f.max())
            Z = np.trapezoid(np.exp(t.g_grid(S)), YGRID, axis=1)
            acc.append(np.mean(Z * np.exp(-t.G)))
            mu = np.trapezoid(f * YGRID, YGRID, axis=1)
            sd = np.sqrt(np.trapezoid(f * YGRID ** 2, YGRID, axis=1) - mu ** 2)
            mr.append(np.ptp(mu)); sr.append(np.ptp(sd))
            bim.append(np.mean([len(find_peaks(np.r_[0, x, 0], prominence=0.1 * x.max())[0]) >= 2
                                for x in f]))
        b = "One" if beta == 1 else "Two"
        out[f"fmin{b}"] = f"{min(fmin):.2f}"
        out[f"fmax{b}"] = f"{max(fmax):.2f}"
        out[f"acc{b}"] = f"{np.mean(acc):.2f}"
        out[f"mrange{b}"] = f"{np.median(mr):.2f}"
        out[f"sdrange{b}"] = f"{np.median(sr):.3f}"
        out[f"bimodal{b}"] = f"{100 * np.mean(bim):.0f}"
    rng = np.random.default_rng(1)
    zmax, mudiff, chi2 = [], [], []
    for d, beta, rep in [(1, 1, 0), (1, 2, 3), (2, 1, 1), (2, 2, 2)]:
        t = DensityTask(d, beta, rep)
        s0 = rng.random((1, d))
        N = 4_000_000
        Y = t.sample_y_from_coef(np.repeat(t.coef(s0), N, 0), rng)
        p = t.bin_probs(s0, 16)[0]
        ph = np.bincount(np.minimum((Y * 16).astype(int), 15), minlength=16) / N
        z = (ph - p) / np.sqrt(p * (1 - p) / N)
        zmax.append(np.max(np.abs(z)))
        chi2.append(np.sum(z ** 2))
        mudiff.append(abs(Y.mean() - t.mean(s0)[0]) / (Y.std() / np.sqrt(N)))
    out["zmax"] = f"{max(zmax):.2f}"
    out["muz"] = f"{max(mudiff):.2f}"
    out["chimin"] = f"{min(chi2):.1f}"
    out["chimax"] = f"{max(chi2):.1f}"
    out.update(smoothness())
    out.update(timing())
    with open(DOC / "prior_numbers.tex", "w") as fh:
        for k, v in out.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return out


if __name__ == "__main__":
    fig_step1()
    fig_heatmaps()
    fig_slices()
    fig_sample_and_bins()
    fig_prior_A()
    print(numbers())
    subprocess.run(["tectonic", "prior_C.tex"], cwd=DOC, check=True)
    print("wrote", DOC / "prior_C.pdf")
