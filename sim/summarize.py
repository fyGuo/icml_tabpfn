"""Summarise results/aipw_sim*.csv (all n), stability.csv and bootstrap.csv if present:
tables (stdout, CSV, LaTeX) and figures.

  python summarize.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
R = HERE / "results"
ARMS = ["oracle", "tabpfn_full", "tabpfn_cf", "rf_full", "rf_cf"]
LABEL = {"oracle": "Oracle (true nuisances)", "tabpfn_full": "TabPFN, no cross-fitting",
         "tabpfn_cf": "TabPFN, 5-fold cross-fitting", "rf_full": "Random forest, no cross-fitting",
         "rf_cf": "Random forest, 5-fold cross-fitting"}
# reference categorical palette (dataviz skill), fixed order; oracle in neutral gray
COL = {"tabpfn_full": "#2a78d6", "tabpfn_cf": "#2a78d6", "rf_full": "#eb6834",
       "rf_cf": "#eb6834", "oracle": "#8a8985"}
LS = {"tabpfn_full": "-", "tabpfn_cf": "--", "rf_full": "-", "rf_cf": "--", "oracle": ":"}
MK = {"tabpfn_full": "o", "tabpfn_cf": "o", "rf_full": "s", "rf_cf": "s", "oracle": "D"}


def table(d):
    rows = []
    for (n, arm), g in d.groupby(["n", "arm"]):
        e = g.est - g.theta0
        R_ = len(g)
        sd = g.est.std(ddof=1)
        cover_ifse = ((g.est - 1.96 * g.se <= g.theta0) & (g.theta0 <= g.est + 1.96 * g.se)).mean()
        # coverage of est +/- 1.96 * (Monte Carlo SD): normality check / proxy for a bootstrap SE
        cover = (np.abs(g.est - g.theta0) <= 1.96 * sd).mean()
        z = (g.est - g.est.mean()) / sd
        rows.append(dict(
            n=n, arm=arm, reps=R_, bias=e.mean(), bias_mcse=e.std(ddof=1) / np.sqrt(R_),
            rootn_bias=np.sqrt(n) * e.mean(), emp_sd=g.est.std(ddof=1), mean_se=g.se.mean(),
            se_ratio=g.se.mean() / g.est.std(ddof=1), rmse=np.sqrt((e ** 2).mean()),
            rootn_sd=np.sqrt(n) * sd, coverage=cover, cover_mcse=np.sqrt(cover * (1 - cover) / R_),
            cover_ifse=cover_ifse, skew=stats.skew(z), exkurt=stats.kurtosis(z),
            shapiro_p=stats.shapiro(g.est).pvalue,
            leak=g.resid_cov.mean(), mu_mse=g.mu_mse.mean(), pi_mse=g.pi_mse.mean(),
            secs=g.secs.mean()))
    t = pd.DataFrame(rows)
    t["arm"] = pd.Categorical(t.arm, ARMS, ordered=True)
    return t.sort_values(["arm", "n"]).reset_index(drop=True)


def latex(t, path):
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Method & $n$ & Bias & $\sqrt{n}\,$Bias & SD & $\sqrt{n}\,$SD & RMSE & Coverage & Shapiro $p$ \\",
             r"\midrule"]
    for arm in ARMS:
        g = t[t.arm == arm]
        if g.empty:
            continue
        for i, r in enumerate(g.itertuples()):
            name = LABEL[arm] if i == 0 else ""
            lines.append(f"{name} & {r.n} & {r.bias:+.4f} & {r.rootn_bias:+.3f} & {r.emp_sd:.4f} & "
                         f"{r.rootn_sd:.3f} & {r.rmse:.4f} & {100*r.coverage:.1f}\\% & {r.shapiro_p:.2f} \\\\")
        lines.append(r"\midrule" if arm != ARMS[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n")


def se_tables(d, R_):
    """Standard errors: per (arm, n) SE/SD and Wald coverage, incl. the hybrid (no-CF estimate
    with the cross-fitted SE); and paired per-replication SE ratios against the oracle and the
    cross-fitted SE on the same data set."""
    th0 = d.theta0.iloc[0]
    est = d.pivot_table(index=["n", "rep"], columns="arm", values="est")
    se = d.pivot_table(index=["n", "rep"], columns="arm", values="se")
    rows, paired = [], []
    for n in sorted(d.n.unique()):
        e, s = est.loc[n], se.loc[n]
        cols = [(a, e[a], s[a]) for a in ARMS if a in e]
        cols.append(("hybrid", e["tabpfn_full"], s["tabpfn_cf"]))
        for arm, ee, ss in cols:
            sd = ee.std(ddof=1)
            rows.append(dict(arm=arm, n=n, emp_sd=sd, mean_se=ss.mean(), ratio=ss.mean() / sd,
                             cover=np.mean(np.abs(ee - th0) <= 1.96 * ss)))
        for num, den in [("tabpfn_full", "oracle"), ("tabpfn_cf", "oracle"),
                         ("tabpfn_full", "tabpfn_cf")]:
            r = s[num] / s[den]
            paired.append(dict(n=n, num=num, den=den, ratio=r.mean(),
                               hw=1.96 * r.std(ddof=1) / np.sqrt(len(r)),
                               share_below_1=(r < 1).mean()))
    st, pt = pd.DataFrame(rows), pd.DataFrame(paired)
    st.to_csv(R_ / "se_summary.csv", index=False)
    pt.to_csv(R_ / "se_paired.csv", index=False)
    print("\nStandard errors (mean SE / MC SD, Wald coverage):")
    print(st.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nPaired SE ratios (mean over reps of SE_num / SE_den on the same data):")
    print(pt.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    ns = sorted(d.n.unique())
    lab = dict(LABEL, hybrid=r"Hybrid: no-CF $\hat\theta$, cross-fitted SE")
    L = [r"\begin{tabular}{l" + "c" * len(ns) + "}", r"\toprule",
         "Method & " + " & ".join(f"$n={n}$" for n in ns) + r" \\", r"\midrule"]
    for arm in ["oracle", "tabpfn_full", "hybrid", "tabpfn_cf", "rf_full", "rf_cf"]:
        g = st[st.arm == arm].set_index("n")
        L.append(lab[arm] + " & " + " & ".join(
            f"{g.ratio[n]:.2f} / {100 * g.cover[n]:.1f}" if n in g.index else "---"
            for n in ns) + r" \\")
    L += [r"\midrule",
          r"\multicolumn{" + str(len(ns) + 1) + r"}{l}{\emph{Paired, same data set: mean of "
          r"$\widehat{\mathrm{SE}}_{\mathrm{in\text{-}sample}}/\widehat{\mathrm{SE}}_{\cdot}$ "
          r"($\pm$ 95\% MC half-width)}} \\"]
    for den, name in [("oracle", "in-sample / oracle SE"), ("tabpfn_cf", "in-sample / cross-fitted SE")]:
        g = pt[(pt.num == "tabpfn_full") & (pt.den == den)].set_index("n")
        L.append(name + " & " + " & ".join(
            f"${g.ratio[n]:.3f}\\,{{\\scriptstyle\\pm{g.hw[n]:.3f}}}$" for n in ns) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (R_ / "se_table.tex").write_text("\n".join(L) + "\n")

    fig, ax = plt.subplots(1, 2, figsize=(8.5, 4.0))
    for num, den, c, ls, name in [
            ("tabpfn_full", "oracle", COL["tabpfn_full"], "-", "TabPFN, no cross-fitting (in-sample SE)"),
            ("tabpfn_cf", "oracle", COL["tabpfn_cf"], "--", "TabPFN, 5-fold cross-fitting")]:
        g = pt[(pt.num == num) & (pt.den == den)]
        ax[0].plot(g.n, g.ratio, ls, marker="o", color=c, lw=2, ms=6,
                   mfc=c if ls == "-" else "white", label=name)
        ax[0].fill_between(g.n, g.ratio - g.hw, g.ratio + g.hw, color=c, alpha=0.12, lw=0)
    ax[0].axhline(1, color="#b5b4ae", lw=1, zorder=0)
    ax[0].set_title("SE relative to the oracle SE on the same data (paired)", fontsize=9, loc="left")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    for arm in ["oracle", "tabpfn_full", "hybrid", "tabpfn_cf", "rf_full", "rf_cf"]:
        g = st[st.arm == arm]
        c = "#1baa4c" if arm == "hybrid" else COL[arm]
        ls = "-." if arm == "hybrid" else LS[arm]
        mfc = c if arm.endswith("full") or arm in ("oracle", "hybrid") else "white"
        ax[1].plot(g.n, 100 * g.cover, ls, marker="^" if arm == "hybrid" else MK[arm], color=c,
                   lw=2, ms=6, mfc=mfc, label=lab[arm])
    ax[1].axhline(95, color="#b5b4ae", lw=1, zorder=0)
    ax[1].set_title(r"Coverage (%) of $\hat\theta\pm1.96\,\widehat{\mathrm{SE}}$", fontsize=9, loc="left")
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
    for a in ax:
        a.set_xscale("log"); a.set_xticks(ns); a.set_xticklabels([str(n) for n in ns])
        a.minorticks_off(); a.set_xlabel("n")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e5e0", lw=0.6)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig((R_ / "se").with_suffix(".pdf")); fig.savefig((R_ / "se").with_suffix(".png"), dpi=200)


def bootstrap(path_csv, path_tex):
    """Bootstrap pilot (bootstrap.py): one column per replication."""
    b = pd.read_csv(path_csv)
    print("\nBootstrap pilot:")
    print(b.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    th0 = b.theta0.iloc[0]
    ok = lambda lo, hi: r"\checkmark" if lo <= th0 <= hi else r"$\times$"
    ci = lambda lo, hi: f"$[{lo:.3f}, {hi:.3f}]$ {ok(lo, hi)}"
    rows = [("$\\hat\\theta$", lambda r: f"{r.est:.4f}"),
            ("In-sample IF SE", lambda r: f"{r.se_if:.4f}"),
            ("Bootstrap SE", lambda r: f"{r.se_boot:.4f}"),
            ("Mean of $\\hat\\theta^*-\\hat\\theta$", lambda r: f"${r.mean_boot - r.est:+.4f}$"),
            ("Normal CI", lambda r: ci(r.norm_lo, r.norm_hi)),
            ("Percentile CI", lambda r: ci(r.pct_lo, r.pct_hi)),
            ("Basic CI", lambda r: ci(r.basic_lo, r.basic_hi)),
            ("$T_n$ on the data", lambda r: f"{r.tn:.2f}"),
            ("Mean $T_n^*$ on resamples", lambda r: f"{r.tn_boot_mean:.2f}"),
            ("Share of resampled rows duplicated", lambda r: f"{r.dup_share:.2f}")]
    L = [r"\begin{tabular}{l" + "c" * len(b) + "}", r"\toprule",
         " & " + " & ".join(f"Replication {r.rep}" for r in b.itertuples())
         + r" \\", r"\midrule"]
    L += [name + " & " + " & ".join(f(r) for r in b.itertuples()) + r" \\" for name, f in rows]
    L += [r"\bottomrule", r"\end{tabular}"]
    path_tex.write_text("\n".join(L) + "\n")


def figure(t, path):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, ax = plt.subplots(2, 2, figsize=(8.5, 6.6))
    ax = ax.ravel()
    ns = sorted(t.n.unique())
    panels = [("rootn_bias", r"$\sqrt{n}\times$ bias", 0.0),
              ("rootn_sd", r"$\sqrt{n}\times$ Monte Carlo SD", None),
              ("coverage", r"Coverage of $\hat\theta\pm1.96\,$SD (Monte Carlo SD)", 0.95),
              ("leak", r"Own-label leakage $T_n$", 0.0)]
    for a, (col, title, ref) in zip(ax, panels):
        if ref is not None:
            a.axhline(ref, color="#b5b4ae", lw=1, zorder=0)
        for arm in ARMS:
            g = t[t.arm == arm]
            if g.empty or (col == "leak" and arm == "oracle"):
                continue
            y = g[col].to_numpy()
            a.plot(g.n, y, LS[arm], marker=MK[arm], color=COL[arm], lw=2, ms=6,
                   mfc=COL[arm] if arm.endswith("full") or arm == "oracle" else "white",
                   label=LABEL[arm])
            if col == "coverage":
                a.fill_between(g.n, y - 1.96 * g.cover_mcse, y + 1.96 * g.cover_mcse,
                               color=COL[arm], alpha=0.08, lw=0)
            if col == "rootn_bias":
                m = 1.96 * np.sqrt(g.n) * g.bias_mcse
                a.fill_between(g.n, y - m, y + m, color=COL[arm], alpha=0.08, lw=0)
        a.set_xscale("log")
        a.set_xticks(ns)
        a.set_xticklabels([str(n) for n in ns])
        a.minorticks_off()
        a.set_xlabel("n")
        a.set_title(title, fontsize=9, loc="left")
        a.grid(axis="y", color="#e6e5e0", lw=0.6)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)


def qq(d, path, arm="tabpfn_full"):
    """Normal QQ plots of the standardised estimates, one panel per n."""
    ns = sorted(d.n.unique())
    fig, ax = plt.subplots(1, len(ns), figsize=(2.2 * len(ns), 2.5), sharey=True)
    for a, n in zip(np.atleast_1d(ax), ns):
        x = d[(d.arm == arm) & (d.n == n)].est
        z = np.sort((x - x.mean()) / x.std(ddof=1))
        q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
        a.plot([-3.2, 3.2], [-3.2, 3.2], color="#b5b4ae", lw=1, zorder=0)
        a.plot(q, z, "o", ms=3.5, color=COL[arm], mew=0, alpha=0.8)
        a.set_title(f"n = {n}", fontsize=9, loc="left")
        a.set_xlabel("normal quantile")
        a.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(ax)[0].set_ylabel("standardised estimate")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf")); fig.savefig(path.with_suffix(".png"), dpi=200)


def stability(path_csv, path_fig):
    from matplotlib.ticker import FixedLocator, NullLocator
    s = pd.read_csv(path_csv)
    agg = s.groupby(["learner", "n"])[["sup_mu", "grid_sup_mu", "sup_pi", "mean_mu", "mean_pi"]]
    print("\nReplace-one stability, mean over datasets x swaps:")
    print(agg.mean().to_string(float_format=lambda v: f"{v:.2e}"))
    print("\nmedian:")
    print(agg.median().to_string(float_format=lambda v: f"{v:.2e}"))
    print("\nEstimated alpha (slope of log summary vs log n):")
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.6))
    ns = np.array(sorted(s.n.unique()), float)
    for a, col, title in [(ax[0], "sup_mu", r"$\sup_{x,a}|\hat\mu(x,a;D_n)-\hat\mu(x,a;D_n^{-l})|$"),
                          (ax[1], "sup_pi", r"$\sup_{x}|\hat\pi(x;D_n)-\hat\pi(x;D_n^{-l})|$")]:
        for lr, c, name in [("tabpfn", "#2a78d6", "TabPFN"), ("rf", "#eb6834", "Random forest")]:
            g = s[s.learner == lr].groupby("n")[col]
            for stat, ls, mfc in [("mean", "-", c), ("median", "--", "white")]:
                v = getattr(g, stat)()
                al = -np.polyfit(np.log(v.index), np.log(v.values), 1)[0]
                print(f"  {name:14s} {col} {stat:6s}: alpha = {al:.2f}")
                a.plot(v.index, v.values, ls, marker="o", color=c, mfc=mfc, lw=2, ms=6,
                       label=f"{name}, {stat} ($\\hat\\alpha$={al:.2f})")
        ref = s[s.learner == "tabpfn"].groupby("n")[col].median().iloc[0]
        a.plot(ns, ref * (ns / ns[0]) ** -0.5, ":", color="#8a8985", lw=1.2, label=r"slope $n^{-1/2}$")
        a.set_xscale("log"); a.set_yscale("log")
        a.xaxis.set_major_locator(FixedLocator(ns)); a.xaxis.set_minor_locator(NullLocator())
        a.set_xticklabels([str(int(v)) for v in ns])
        yt = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
        a.yaxis.set_major_locator(FixedLocator(yt)); a.yaxis.set_minor_locator(NullLocator())
        a.set_yticklabels([str(v) for v in yt]); a.set_ylim(0.005, 0.6)
        a.set_xlabel("n"); a.set_title(title, fontsize=9, loc="left")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e5e0", lw=0.6)
    h, l = ax[0].get_legend_handles_labels()
    ax[0].legend(h, l, frameon=False, fontsize=7, loc="lower left")
    h, l = ax[1].get_legend_handles_labels()
    ax[1].legend(h, l, frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path_fig.with_suffix(".pdf")); fig.savefig(path_fig.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    d = pd.concat([pd.read_csv(f) for f in sorted(R.glob("aipw_sim*.csv"))], ignore_index=True)
    print(f"true ATE theta0 = {d.theta0.iloc[0]:.5f}")
    t = table(d)
    pd.set_option("display.width", 200)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    t.to_csv(R / "summary.csv", index=False)
    latex(t, R / "summary_table.tex")
    figure(t, R / "aipw_sim")
    qq(d, R / "qq_tabpfn_full")
    se_tables(d, R)
    if (R / "bootstrap.csv").exists():
        bootstrap(R / "bootstrap.csv", R / "bootstrap_table.tex")
    if (R / "stability.csv").exists():
        stability(R / "stability.csv", R / "stability")
