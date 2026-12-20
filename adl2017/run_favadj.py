"""
Appendix figure for the three-group write-up: Muslim prevalence ratios and odds ratios at each level, adjusted for
the five demographics only (as in the main analysis) and also for opinion of Jews (JEWSPOP: favorable [reference],
unfavorable, can't rate, don't recognize). Muslims vs non-Muslims (two-group models) and vs Christians
(three-group models, Christians as reference). Same weights and bootstrap as the main analysis.

    ../.venv/bin/python run_all.py; ../.venv/bin/python run_three_groups.py   (results.pkl, three_results.pkl)
Last row: Elevated or higher (6+), from the cumulative 'at or above' models.

    ../.venv/bin/python run_favadj.py   -> ../outputs/figures/writeup3/figC2_opinion_of_jews.png,
                                           ../outputs/tables/favadj_ratios.csv
"""
from __future__ import annotations

import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import adl_core as A
import adl_plots as P
import adl_plots3 as P3
import adl_three as T
from run_all import DATA, OUT, SETTINGS

warnings.filterwarnings("ignore", category=FutureWarning)
np.seterr(over="ignore")
FAV = "Opinion of Jews"
A.COVARIATES[FAV] = ("JEWSPOP", {1: "Favorable", 2: "Unfavorable", 3: "Can't rate", 4: "Don't recognize"},
                     "Favorable")
SIX = "Elevated or higher"
VARIANTS = (("demo", "Adjusted for demographics", False), ("fav", "Also adjusted for opinion of Jews", True))


def main():
    S = SETTINGS
    cov, nb = list(S["covariates"]), S["n_boot"]
    covf = cov + [FAV]
    R = pickle.load(open(OUT / "results.pkl", "rb"))
    mc = pickle.load(open(OUT / "three_results.pkl", "rb"))["mc"]
    raw = A.load_raw(str(DATA))
    d2 = A.build_analysis_frame(raw, S["bin_edges"], S["bin_labels"], S["move_general_muslims"],
                                S["moved_weight"], S["weight_scaling"])
    d3 = T.build_three(raw, S["bin_edges"], S["bin_labels"], S["move_general_muslims"], S["moved_weight"],
                       S["weight_scaling"])
    vsN = lambda t: t.assign(group="vsN")
    vsC = lambda t: t[t["group"] == "Muslim"].assign(group="vsC")
    rr = {"demo": pd.concat([vsN(R["risk_w"]["adjusted"]), vsC(mc["risk_adj"])]),
          "fav": pd.concat([vsN(A.risk_table(d2, covf, True, "each_level", nb)),
                            vsC(T.risk_table(d3, covf, True, "each_level", nb, ref="Christian"))])}
    orr = {"demo": pd.concat([vsN(R["res_w"]["each_level_adjusted"]), vsC(mc["or"]["each_level_adj"])]),
           "fav": pd.concat([vsN(A.muslim_or(d2, covf, True, "each_level")),
                             vsC(T.group_or(d3, covf, True, "each_level", ref="Christian"))])}
    # Elevated or higher (6+): cumulative 'at or above' models, appended as an extra row
    W = pickle.load(open(OUT / "writeup3.pkl", "rb"))
    six = lambda t: t[t["level"] == SIX]
    rr["demo"] = pd.concat([rr["demo"], six(vsN(R["risk_cum_w"]["adjusted"])), six(vsC(W["mc_cum"]["adj"]))])
    rr["fav"] = pd.concat([rr["fav"], six(vsN(A.risk_table(d2, covf, True, "at_or_above", nb))),
                           six(vsC(T.risk_table(d3, covf, True, "at_or_above", nb, ref="Christian")))])
    orr["demo"] = pd.concat([orr["demo"], six(vsN(R["res_w"]["at_or_above_adjusted"])),
                             six(vsC(mc["or"]["at_or_above_adj"]))])
    orr["fav"] = pd.concat([orr["fav"], six(vsN(A.muslim_or(d2, covf, True, "at_or_above"))),
                            six(vsC(T.group_or(d3, covf, True, "at_or_above", ref="Christian")))])

    # table
    rows = []
    for k in ("demo", "fav"):
        for _, r in rr[k].iterrows():
            rows.append({"model": k, "group": r["group"], "level": r["level"], "measure": "PR",
                         "est": r["RR"], "lo": r["RR_lo"], "hi": r["RR_hi"]})
        for _, r in orr[k].iterrows():
            rows.append({"model": k, "group": r["group"], "level": r["level"], "measure": "OR",
                         "est": r["OR"], "lo": r["CI_low"], "hi": r["CI_high"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "tables" / "favadj_ratios.csv", index=False)
    print(tab.pivot_table(index=["measure", "group", "level"], columns="model", values="est").round(2))

    # figure: (a) prevalence ratios, (b) odds ratios
    levels, ranges = R["levels"], R["ranges"]
    labels = [f"{l} ({r})" for l, r in zip(levels, ranges)] + ["Elevated or higher (6+)"]
    levels = list(levels) + [SIX]
    P.set_style(1.0)
    P3.use_reference("Both")
    P3.CTX["factor_legend"] = True
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    P3._forest(axes[0], labels, P3._series(None, "RR", VARIANTS, rr, levels))
    axes[0].set_xlabel("Prevalence ratio (log scale)")
    axes[0].set_title("a  Prevalence ratio, Muslims vs comparison group")
    P3._forest(axes[1], labels, P3._series(None, "OR", VARIANTS, orr, levels))
    axes[1].set_xlabel("Odds ratio (log scale)")
    axes[1].set_title("b  Odds ratio, Muslims vs comparison group")
    for ax in axes:   # separate the cumulative 6+ row from the single levels
        ax.axhline(0.5, color="#bbbbbb", lw=0.8, ls=(0, (3, 3)), zorder=0)
    fig.tight_layout()
    P3._legend(fig, VARIANTS)
    out = OUT / "figures" / "writeup3" / "figC2_opinion_of_jews.png"
    fig.savefig(out)
    plt.close(fig)
    P3.use_reference("Neither")
    print("Wrote", out)


if __name__ == "__main__":
    main()
