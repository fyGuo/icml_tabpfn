"""Paper-ready findings table: sqrt(n)*bias (with 95% MC half-width), sqrt(n)*Monte Carlo SD,
and own-label leakage T_n, by method and n.  Writes results/findings_table.tex (a table* float
for the two-column ICML layout) and doc/findings_table.pdf (standalone preview).

  python make_findings_table.py
"""
import subprocess
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
t = pd.read_csv(HERE / "results" / "summary.csv")
t["hw"] = 1.96 * t.bias_mcse * t.n ** 0.5
NS = sorted(t.n.unique())
ARMS = [("oracle", "Oracle (true nuisances)"),
        ("tabpfn_full", r"\textbf{TabPFN, no cross-fitting}"),
        ("tabpfn_cf", "TabPFN, 5-fold cross-fitting"),
        ("rf_full", "Random forest, no cross-fitting"),
        ("rf_cf", "Random forest, 5-fold cross-fitting")]
get = lambda arm, n, c: t[(t.arm == arm) & (t.n == n)][c].iloc[0]
nc = len(NS)

L = [r"\begin{table*}[t]", r"\centering", r"\small",
     r"\caption{AIPW estimation of the ATE ($\theta_0=0.1543$) with TabPFN and random-forest "
     r"nuisance models, with and without 5-fold cross-fitting; 200 Monte Carlo replications "
     r"per $n$, all methods applied to the same simulated data sets. "
     r"$\sqrt n\times$bias: entries are mean $\pm$ 95\% Monte Carlo half-width; values whose "
     r"interval excludes zero are marked $^\ast$. "
     r"$\sqrt n\times$SD: Monte Carlo standard deviation of $\hat\theta$ scaled by $\sqrt n$ "
     r"(the oracle row estimates the efficiency bound). "
     r"$T_n=\sqrt n\,\mathbb P_n[\{Y-\mu_0(A,L)\}\{\hat\mu(A,L)-\mu_0(A,L)\}]$: own-label "
     r"leakage of the outcome model, the empirical-process term removed by cross-fitting.}",
     r"\label{tab:findings}",
     r"\begin{tabular}{l" + "c" * nc + "c" + "c" * nc + "c" + "r" * nc + "}",
     r"\toprule",
     rf"& \multicolumn{{{nc}}}{{c}}{{$\sqrt n\times$bias}} && "
     rf"\multicolumn{{{nc}}}{{c}}{{$\sqrt n\times$SD}} && "
     rf"\multicolumn{{{nc}}}{{c}}{{Leakage $T_n$}} \\",
     rf"\cmidrule(lr){{2-{1+nc}}} \cmidrule(lr){{{3+nc}-{2+2*nc}}} "
     rf"\cmidrule(lr){{{4+2*nc}-{3+3*nc}}}",
     "Method \\hfill $n$: & " + " & ".join(str(n) for n in NS) + " && "
     + " & ".join(str(n) for n in NS) + " && " + " & ".join(str(n) for n in NS) + r" \\",
     r"\midrule"]
for arm, label in ARMS:
    bias = []
    for n in NS:
        b, h = get(arm, n, "rootn_bias"), get(arm, n, "hw")
        star = r"^\ast" if abs(b) > h else ""
        bias.append(f"${b:+.2f}{star}\\,{{\\scriptstyle\\pm{h:.2f}}}$")
    sd = [f"{get(arm, n, 'rootn_sd'):.2f}" for n in NS]
    leak = ["---" if arm == "oracle" else "$" + f"{get(arm, n, 'leak'):.2f}".replace("-0.00", "0.00") + "$" for n in NS]
    L.append(f"{label} & " + " & ".join(bias) + " && " + " & ".join(sd) + " && "
             + " & ".join(leak) + r" \\")
    if arm in ("oracle", "tabpfn_cf"):
        L.append(r"\addlinespace[2pt]")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
tex = "\n".join(L) + "\n"
(HERE / "results" / "findings_table.tex").write_text(tex)

doc = HERE / "doc"
(doc / "findings_table_preview.tex").write_text(
    r"""\documentclass[11pt]{article}
\usepackage[landscape,margin=0.6in]{geometry}
\usepackage{booktabs,amsmath,amssymb}
\pagestyle{empty}
\begin{document}
\input{../results/findings_table.tex}
\end{document}
""")
subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "findings_table_preview.tex"],
               cwd=doc, stdout=subprocess.DEVNULL, check=True)
(doc / "findings_table_preview.pdf").rename(doc / "findings_table.pdf")
print(tex)
