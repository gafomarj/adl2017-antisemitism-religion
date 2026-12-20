"""
Inputs for the three-group version of the ADL_2017 write-up (build_report3.py).

    ../.venv/bin/python run_all.py            # Muslims vs non-Muslims (results.pkl)
    ../.venv/bin/python run_three_groups.py   # three groups; Muslims vs Christians (three_results.pkl)
    ../.venv/bin/python run_writeup3.py       # -> ../outputs/writeup3.pkl, ../outputs/figures/writeup3/
    ../.venv/bin/python build_report3.py      # -> ../outputs/ADL_2017_writeup_three_groups.docx

Descriptive tables and figures show the three groups (Muslim, Christian, All others = neither Muslim nor Christian). Ratio figures show two comparisons
as separate points: Muslims vs non-Muslims (blue; the original two-group models) and Muslims vs Christians (green;
the three-group models with Christians as reference). Same covariates, weights and bootstrap settings throughout.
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
FIG = OUT / "figures" / "writeup3"
DENSE = {"fig5_covariates", "fig6_confounding", "figB3_confounding_odds_ratios", "figB4_covariates_odds_ratios",
         "figC1_sensitivity"}
AS_DELIVERED = "21 left in the general sample (as delivered)"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def vsN(t):
    """Two-group table (Muslim vs non-Muslim) -> comparison 'vsN'."""
    return t.assign(group="vsN")


def vsC(t):
    """Three-group table with Christians as reference -> the Muslim rows, comparison 'vsC'."""
    return t[t["group"] == "Muslim"].assign(group="vsC")


def main():
    S = SETTINGS
    R = pickle.load(open(OUT / "results.pkl", "rb"))
    R3 = pickle.load(open(OUT / "three_results.pkl", "rb"))
    mc = R3["mc"]
    cov, nb = S["covariates"], S["n_boot"]
    df = T.build_three(A.load_raw(str(DATA)), S["bin_edges"], S["bin_labels"], S["move_general_muslims"],
                       S["moved_weight"], S["weight_scaling"])
    levels, ranges = R["levels"], R["ranges"]
    titles = R["lev_titles"]
    labels = [titles[l] for l in levels]
    W = {}

    # --- descriptives for three groups (Table 1) -------------------------------------------------
    df["Antisemitism level"] = pd.Categorical([f"{l} ({r})" for l, r in
                                               zip(df["as_level"], [dict(zip(levels, ranges))[l] for l in df["as_level"]])],
                                              categories=[f"{l} ({r})" for l, r in zip(levels, ranges)])
    groups3 = {g: df["group3"] == g for g in T.GROUPS3}
    W["desc3"] = A.describe(df, None, groups3, ["Antisemitism level"] + A.MAIN_COVARIATES, cont_vars=["as_index"])
    W["n3"] = {g: int(m.sum()) for g, m in groups3.items()}
    W["mean3"] = {g: float(np.average(df.loc[m, "as_index"], weights=df.loc[m, "weight"])) for g, m in groups3.items()}
    W["dk3"] = {g: float(100 * (df.loc[m, list(A.TF_ITEMS)] == 3).to_numpy().mean()) for g, m in groups3.items()}
    mcdf = df[df["group3"].isin(["Muslim", "Christian"])].reset_index(drop=True)
    W["tests_mc"] = A.group_difference_tests(mcdf, ["Antisemitism level"] + A.MAIN_COVARIATES, cont_vars=["as_index"])
    # Appendix D, Table D3: the as-delivered variable list, by the three analysis groups (analysis weights)
    demo = ["Religion (Q68)"] + list(A.COVARIATES)
    attitude = [v[0] for v in A.EXTRA_ITEMS.values()]
    W["desc3_full"] = A.describe(df, None, groups3, demo + attitude,
                                 cont_vars=["as_index", "Elevated+ (6+ stereotypes)", "Age"])

    # --- Muslims vs Christians pieces not yet computed ---------------------------------------------
    C = "Christian"
    W["mc_cum"] = {"unadj": T.risk_table(df, [], True, "at_or_above", nb, ref=C),
                   "adj": T.risk_table(df, cov, True, "at_or_above", nb, ref=C)}
    W["mc_u"] = {"unadj": T.risk_table(df, [], False, "each_level", nb, ref=C), "adj": mc["risk_u_adj"]}
    W["mc_or_u"] = {"unadj": T.group_or(df, [], False, "each_level", ref=C),
                    "adj": T.group_or(df, cov, False, "each_level", ref=C)}
    print("computed")

    # --- figures -----------------------------------------------------------------------------------
    P3.LAB["Neither"] = "All others"
    rr = lambda t: t  # risk tables already carry RR / RR_lo / RR_hi
    for scale_dense in (False, True):
        P.set_style(1.3 if scale_dense else 1.0)
        want = (lambda n: n in DENSE) if scale_dense else (lambda n: n not in DENSE)
        P3.use_reference("Neither")  # descriptive figures: three groups
        if want("fig1_distribution"):
            save(P3.fig_distribution(R3["dist_w"], R3["count_w"], levels, ranges), "fig1_distribution")
            save(P3.fig_items(R3["items"]), "fig2_items")
            adj3 = R3["risk_w"]["adj"].rename(columns={"pct_lo": "lo", "pct_hi": "hi"})[["group", "level", "pct", "lo", "hi"]]
            save(P3.fig_adjusted_distribution(R3["dist_w"], adj3, levels), "fig4_adjusted_distribution")
            save(P3.fig_distribution(R3["dist_u"], R3["count_u"], levels, ranges, weighted=False),
                 "figA2_distribution_unweighted")
        P3.use_reference("Both")
        if want("fig3_prevalence_ratios"):
            unadj = pd.concat([vsN(R["risk_w"]["unadjusted"]), vsC(mc["risk_unadj"])])
            adj = pd.concat([vsN(R["risk_w"]["adjusted"]), vsC(mc["risk_adj"])])
            save(P3.fig_risk(unadj, adj, labels, levels), "fig3_prevalence_ratios")
            save(P3.fig_ratio_each({"unadj": pd.concat([vsN(R["risk_u"]["adjusted"]), vsC(mc["risk_u_adj"])]),
                                    "adj": adj}, labels, levels, "RR",
                                   (("unadj", "Unweighted", False), ("adj", "Weighted", True)),
                                   xlabel="Adjusted prevalence ratio, Muslims vs comparison group (log scale)"),
                 "figA1_weighted_vs_unweighted")
            ok = lambda k: pd.concat([vsN(R["res_w"][k.replace("unadj", "unadjusted").replace("_adj", "_adjusted")]),
                                      vsC(mc["or"][k])])
            save(P3.fig_ratio_each({"unadj": ok("each_level_unadj"), "adj": ok("each_level_adj")}, labels, levels, "OR",
                                   xlabel="Odds ratio, Muslims vs comparison group (log scale)"), "figB1_odds_ratios")
            save(P3.fig_or_alt({k: ok(k) for k in mc["or"]}, levels[0]), "figB2_alternative_comparisons")
        if want("fig5_covariates"):
            refs = {c: A.COVARIATES[c][2] for c in cov}
            grows = [("Muslim vs non-Muslim", "Muslim"), ("Muslim vs Christian", "Muslim vs Christian")]
            style = {"Muslim": (P3.C3["Muslim"], True), "Muslim vs Christian": (P3.C3["Christian"], True)}
            covrr = pd.concat([R["cov_rr"][["level", "term", "RR", "RR_lo", "RR_hi"]], mc["cov_rr_row"]])
            save(P3.fig_covariates(covrr, cov, refs, titles, group_rows=grows, term_style=style), "fig5_covariates")
            covor = pd.concat([R["cov_or"][["level", "term", "OR", "CI_low", "CI_high"]],
                               mc["cov_or_row"][["level", "term", "OR", "CI_low", "CI_high"]]])
            save(P3.fig_covariates(covor, cov, refs, titles, est="OR", group_rows=grows, term_style=style,
                                   xlabel="Odds ratio (log scale), adjusted models"), "figB4_covariates_odds_ratios")
            conf = pd.concat([vsN(R["conf"]), vsC(mc["conf"])])
            save(P3.fig_panels(conf, "level", "model", titles, "RR", primary="Fully adjusted", open_rows=("Unadjusted",),
                               xlabel="Prevalence ratio, Muslims vs comparison group (log scale)"), "fig6_confounding")
            conf_or = pd.concat([vsN(R["conf_or"]), vsC(mc["conf_or"])])
            save(P3.fig_panels(conf_or, "level", "model", titles, "OR", primary="Fully adjusted",
                               open_rows=("Unadjusted",), xlabel="Odds ratio, Muslims vs comparison group (log scale)"),
                 "figB3_confounding_odds_ratios")
            ren = {"21 left as non-Muslims (as delivered)": AS_DELIVERED, "21 left as delivered (in 'neither')": AS_DELIVERED}
            sens = pd.concat([vsN(R["sens"]), vsC(mc["sens"])]).replace({"spec": ren})
            tt = dict(titles, **{f"{levels[3]} or higher": f"{levels[3]} or higher (6+)"})
            save(P3.fig_panels(sens, "level", "spec", tt, "RR", primary=R["sens_primary"], ncol=3,
                               xlabel="Adjusted prevalence ratio, Muslims vs comparison group (log scale)"),
                 "figC1_sensitivity")
    P3.use_reference("Neither")
    P3.LAB["Neither"] = "Neither Muslim nor Christian"
    with open(OUT / "writeup3.pkl", "wb") as f:
        pickle.dump(W, f)
    print("Done")


if __name__ == "__main__":
    main()
