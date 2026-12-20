"""
Figure 3 of the write-up with three comparisons together: Muslims vs non-Muslims, vs Christians and vs all others
(neither Muslim nor Christian). Same models, covariates, weights and bootstrap as the write-up.

    ../.venv/bin/python run_all.py && ../.venv/bin/python run_three_groups.py
    ../.venv/bin/python fig3_three_comparisons.py   -> ../outputs/figures/writeup3/fig3_three_comparisons.png
"""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import adl_plots as P
import adl_plots3 as P3
from run_all import OUT


def main():
    R = pickle.load(open(OUT / "results.pkl", "rb"))
    R3 = pickle.load(open(OUT / "three_results.pkl", "rb"))
    mc = R3["mc"]
    levels, titles = R["levels"], R["lev_titles"]
    muslim = lambda t, g: t[t["group"] == "Muslim"].assign(group=g)
    unadj = pd.concat([R["risk_w"]["unadjusted"].assign(group="vsN"), muslim(mc["risk_unadj"], "vsC"),
                       muslim(R3["risk_w"]["unadj"], "vsO")])
    adj = pd.concat([R["risk_w"]["adjusted"].assign(group="vsN"), muslim(mc["risk_adj"], "vsC"),
                     muslim(R3["risk_w"]["adj"], "vsO")])
    P.set_style(1.0)
    P3.use_reference("Three")
    fig = P3.fig_risk(unadj, adj, [titles[l] for l in levels], levels)
    out = OUT / "figures" / "writeup3" / "fig3_three_comparisons.png"
    fig.savefig(out)
    plt.close(fig)
    P3.use_reference("Neither")
    cols = ["level", "RR", "RR_lo", "RR_hi", "RD"]
    print(adj[adj.group == "vsO"][cols].round(2).to_string(index=False))
    print("Wrote", out)


if __name__ == "__main__":
    main()
