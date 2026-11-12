"""Paper-ready findings table, by method and n, in five stacked panels:
sqrt(n)*bias (with 95% MC half-width), sqrt(n)*Monte Carlo SD, mean IF SE / Monte Carlo SD,
coverage of the 95% Wald CI, and own-label leakage T_n.  Writes results/findings_table.tex
(a table* float for the two-column ICML layout) and doc/findings_table.pdf (preview).

  python make_findings_table.py
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# raw results: main run (n = 500-4000) + n = 8000 run, all arms
raw = pd.concat([pd.read_csv(f) for f in sorted((HERE / "results").glob("aipw_sim*.csv"))])
t = pd.DataFrame([dict(arm=arm, n=n,
                       rootn_bias=np.sqrt(n) * (x.est.mean() - x.theta0.iloc[0]),
                       hw=1.96 * np.sqrt(n) * x.est.std(ddof=1) / np.sqrt(len(x)),
                       rootn_sd=np.sqrt(n) * x.est.std(ddof=1),
                       se_sd=x.se.mean() / x.est.std(ddof=1),
                       cover=100 * np.mean(np.abs(x.est - x.theta0) <= 1.96 * x.se),
                       leak=x.resid_cov.mean())
                  for (arm, n), x in raw.groupby(["arm", "n"])])
NS = sorted(t.n.unique())
ARMS = [("oracle", "Oracle (true nuisances)"),
        ("tabpfn_full", r"\textbf{TabPFN, no cross-fitting}"),
        ("tabpfn_cf", "TabPFN, 5-fold cross-fitting"),
        ("rf_full", "Random forest, no cross-fitting"),
        ("rf_cf", "Random forest, 5-fold cross-fitting")]
def get(arm, n, c):
    v = t[(t.arm == arm) & (t.n == n)][c]
    return None if v.empty else v.iloc[0]
nc = len(NS)


def f_bias(arm, n):
    b, h = get(arm, n, "rootn_bias"), get(arm, n, "hw")
    star = r"^\ast" if abs(b) > h else ""
    return f"${b:+.2f}{star}\\,{{\\scriptstyle\\pm{h:.2f}}}$"


def f_leak(arm, n):
    return "---" if arm == "oracle" else \
        "$" + f"{get(arm, n, 'leak'):.2f}".replace("-0.00", "0.00") + "$"


PANELS = [(r"(a) $\sqrt n\times$bias", f_bias),
          (r"(b) $\sqrt n\times$SD", lambda arm, n: f"{get(arm, n, 'rootn_sd'):.2f}"),
          (r"(c) SE\,/\,SD", lambda arm, n: f"{get(arm, n, 'se_sd'):.2f}"),
          (r"(d) Coverage of the 95\% Wald CI (\%)",
           lambda arm, n: f"{get(arm, n, 'cover'):.1f}"),
          (r"(e) Own-label leakage $T_n$", f_leak)]

L = [r"\begin{table*}[t]", r"\centering", r"\small",
     r"\caption{AIPW estimation of the ATE ($\theta_0=0.1543$) with TabPFN and random-forest "
     r"nuisance models, with and without 5-fold cross-fitting; 200 Monte Carlo replications "
     r"per $n$, all methods applied to the same simulated data sets. "
     r"(a) Mean $\pm$ 95\% Monte Carlo half-width; $^\ast$: interval excludes zero. "
     r"(b) Monte Carlo SD of $\hat\theta$ scaled by $\sqrt n$; the oracle row estimates the "
     r"efficiency bound. "
     r"(c) Mean influence-function SE, $\widehat{\mathrm{sd}}(\hat\varphi)/\sqrt n$ with the "
     r"same nuisances as $\hat\theta$, divided by the Monte Carlo SD. "
     r"(d) Share of replications in which $\hat\theta\pm1.96\,\widehat{\mathrm{SE}}$ covers "
     r"$\theta_0$; Monte Carlo SE about 1.5 points. "
     r"The Monte Carlo SD has about 5\% error of its own; at $n=8000$ it is low by chance for "
     r"every method, the oracle included, which inflates (c) there. "
     r"(e) $T_n=\sqrt n\,\mathbb P_n[\{Y-\mu_0(A,L)\}\{\hat\mu(A,L)-\mu_0(A,L)\}]$, the "
     r"empirical-process term removed by cross-fitting; it is zero for the oracle.}",
     r"\label{tab:findings}",
     r"\begin{tabular}{l" + "c" * nc + "}",
     r"\toprule",
     "$n$ & " + " & ".join(str(n) for n in NS) + r" \\"]
for k, (title, fmt) in enumerate(PANELS):
    L += [r"\midrule" if k == 0 else r"\addlinespace[4pt]",
          rf"\multicolumn{{{nc + 1}}}{{l}}{{\emph{{{title}}}}} \\"]
    for arm, label in ARMS:
        cells = ["---" if get(arm, n, "rootn_sd") is None else fmt(arm, n)
                 for n in NS]
        L.append(rf"\quad {label} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
tex = "\n".join(L) + "\n"
(HERE / "results" / "findings_table.tex").write_text(tex)

doc = HERE / "doc"
(doc / "findings_table_preview.tex").write_text(
    r"""\documentclass[11pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage{booktabs,amsmath,amssymb,graphicx}
\pagestyle{empty}
\begin{document}
\input{../results/findings_table.tex}
\end{document}
""")
cmd = (["latexmk", "-pdf", "-interaction=nonstopmode"] if shutil.which("latexmk")
       else ["tectonic"])
subprocess.run(cmd + ["findings_table_preview.tex"], cwd=doc, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL, check=True)
(doc / "findings_table_preview.pdf").rename(doc / "findings_table.pdf")
print(tex)
