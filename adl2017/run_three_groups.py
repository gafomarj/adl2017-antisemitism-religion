"""
The ADL_2017 write-up figures with three groups: Muslims, Christians, and neither (see adl_three.py).

    cd code
    ../.venv/bin/python run_three_groups.py     (~3 min) -> ../outputs/figures/three_groups/*.png,
                                                   ../outputs/tables/three_*.csv, ../outputs/three_results.pkl
    ../.venv/bin/python build_three_doc.py      -> ../outputs/ADL_2017_three_groups_figures.docx

Same settings as run_all.py (SETTINGS): levels, covariates, weights, the 21 general-sample Muslims moved.
"""
from __future__ import annotations

import pickle
import time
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
FIG = OUT / "figures" / "three_groups"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def main():
    t0 = time.time()
    S = SETTINGS
    raw = A.load_raw(str(DATA))
    base = dict(edges=S["bin_edges"], labels=S["bin_labels"], move_general_muslims=S["move_general_muslims"],
                moved_weight=S["moved_weight"], weight_scaling=S["weight_scaling"])
    df = T.build_three(raw, **base)
    levels = list(df["as_level"].cat.categories)
    ranges = A.bin_ranges(S["bin_edges"])
    titles = {l: f"{l} ({r})" for l, r in zip(levels, ranges)}
    labels = [titles[l] for l in levels]
    cov, nb = S["covariates"], S["n_boot"]
    R = {"n": df["group3"].value_counts().to_dict(), "levels": levels, "titles": titles,
         "neither_religion": df.loc[df.group3 == "Neither", "Religion (Q68)"].value_counts().to_dict()}

    R["dist_w"], R["dist_u"] = T.level_distribution(df, True), T.level_distribution(df, False)
    R["count_w"], R["count_u"] = T.count_distribution(df, True), T.count_distribution(df, False)
    R["items"] = T.item_pct(df)
    R["risk_w"] = {"unadj": T.risk_table(df, [], True, "each_level", nb),
                   "adj": T.risk_table(df, cov, True, "each_level", nb)}
    R["risk_u_adj"] = T.risk_table(df, cov, False, "each_level", nb)
    print(f"  risk tables ({time.time() - t0:.0f}s)")
    R["cov_rr"] = T.covariate_rr_table(df, cov, True, "each_level", nb)
    R["cov_or"] = T.all_term_ors(df, cov, True, "each_level")
    R["cov_or"] = R["cov_or"][R["cov_or"]["term"] != "Intercept"]
    R["conf"] = T.risk_confounding(df, cov, True, "each_level", n_boot=min(nb, 200))
    R["conf_or"] = T.or_confounding(df, cov, True, "each_level")
    R["or"] = {f"{c}_{k}": T.group_or(df, cv, True, c) for c in ("each_level", "vs_reference", "at_or_above")
               for k, cv in (("unadj", []), ("adj", cov))}
    C = "Christian"
    mc = {"risk_unadj": T.risk_table(df, [], True, "each_level", nb, ref=C),
          "risk_adj": T.risk_table(df, cov, True, "each_level", nb, ref=C),
          "risk_u_adj": T.risk_table(df, cov, False, "each_level", nb, ref=C),
          "conf": T.risk_confounding(df, cov, True, "each_level", n_boot=min(nb, 200), ref=C),
          "conf_or": T.or_confounding(df, cov, True, "each_level", ref=C),
          "or": {f"{c}_{k}": T.group_or(df, cv, True, c, ref=C) for c in ("each_level", "vs_reference", "at_or_above")
                 for k, cv in (("unadj", []), ("adj", cov))}}
    # the Muslim vs Christian row for Figures 5 and B4 (covariate terms are identical under either reference)
    rr_c = T.covariate_rr_table(df, cov, True, "each_level", nb, ref=C)
    or_c = T.all_term_ors(df, cov, True, "each_level", ref=C)
    mc["cov_rr_row"] = rr_c[rr_c.term == "Muslim"].assign(term="Muslim vs Christian")
    mc["cov_or_row"] = or_c[or_c.term == "Muslim"].assign(term="Muslim vs Christian")
    R["mc"] = mc
    print(f"  covariates, confounding, odds ratios ({time.time() - t0:.0f}s)")

    specs = [("Main: weighted, 21 moved (weight = 1)", dict(), True, cov),
             ("Unweighted", dict(), False, cov),
             ("21 moved, keep original weights", dict(moved_weight="keep"), True, cov),
             ("21 general-sample Muslims excluded", dict(moved_weight="exclude"), True, cov),
             ("21 left as delivered (in 'neither')", dict(move_general_muslims=False), True, cov),
             ("Muslims weighted to 1.1% of population", dict(weight_scaling="population"), True, cov),
             ("+ marital status, religious attendance", dict(), True, A.EXTENDED_COVARIATES)]
    sens, sens_c = [], []
    for name, kw, weighted, cv in specs:
        d = T.build_three(raw, **{**base, **kw})
        for ref, out in (("Neither", sens), ("Christian", sens_c)):
            t = T.risk_table(d, cv, weighted, "each_level", n_boot=min(nb, 200), ref=ref)
            tc = T.risk_table(d, cv, weighted, "at_or_above", n_boot=min(nb, 200), ref=ref)
            t = pd.concat([t, tc[tc["level"] == f"{levels[3]} or higher"]], ignore_index=True)
            out.append(t[t.group != ref].assign(spec=name))
    R["sens"] = pd.concat(sens, ignore_index=True)
    R["mc"]["sens"] = pd.concat(sens_c, ignore_index=True)
    R["sens_primary"] = specs[0][0]
    print(f"  sensitivity ({time.time() - t0:.0f}s)")

    # figures (report scale), named after the write-up figures they replace
    P.set_style(1.0)
    refs = {c: A.COVARIATES[c][2] for c in cov}
    tt = dict(titles, **{f"{levels[3]} or higher": f"{levels[3]} or higher (6+)"})
    adj = R["risk_w"]["adj"]
    adj_dist = adj.rename(columns={"pct_lo": "lo", "pct_hi": "hi"})[["group", "level", "pct", "lo", "hi"]]
    save(P3.fig_distribution(R["dist_w"], R["count_w"], levels, ranges), "fig1_distribution")
    save(P3.fig_items(R["items"]), "fig2_items")
    save(P3.fig_risk(R["risk_w"]["unadj"], adj, labels, levels), "fig3_prevalence_ratios")
    save(P3.fig_adjusted_distribution(R["dist_w"], adj_dist, levels), "fig4_adjusted_distribution")
    mc = R["mc"]
    save(P3.fig_covariates(pd.concat([R["cov_rr"], mc["cov_rr_row"]]), cov, refs, titles,
                           extra_rows=[("Muslim (vs Christian)", "Muslim vs Christian")]), "fig5_covariates")
    save(P3.fig_panels(R["conf"].assign(level=R["conf"]["level"]), "level", "model", titles, "RR",
                       primary="Fully adjusted", open_rows=("Unadjusted",),
                       xlabel="Prevalence ratio vs neither Muslim nor Christian (log scale)"), "fig6_confounding")
    save(P3.fig_ratio_each({"unadj": R["risk_u_adj"], "adj": adj}, labels, levels, "RR",
                           (("unadj", "Unweighted", False), ("adj", "Weighted", True))), "figA1_weighted_vs_unweighted")
    save(P3.fig_distribution(R["dist_u"], R["count_u"], levels, ranges, weighted=False), "figA2_distribution_unweighted")
    save(P3.fig_ratio_each({"unadj": R["or"]["each_level_unadj"], "adj": R["or"]["each_level_adj"]}, labels, levels,
                           "OR"), "figB1_odds_ratios")
    save(P3.fig_or_alt(R["or"], levels[0]), "figB2_alternative_comparisons")
    save(P3.fig_panels(R["conf_or"], "level", "model", titles, "OR", primary="Fully adjusted",
                       open_rows=("Unadjusted",), xlabel="Odds ratio vs neither Muslim nor Christian (log scale)"),
         "figB3_confounding_odds_ratios")
    save(P3.fig_covariates(pd.concat([R["cov_or"], mc["cov_or_row"]]), cov, refs, titles, est="OR",
                           xlabel="Odds ratio (log scale), adjusted models",
                           extra_rows=[("Muslim (vs Christian)", "Muslim vs Christian")]),
         "figB4_covariates_odds_ratios")
    save(P3.fig_panels(R["sens"], "level", "spec", tt, "RR", primary=R["sens_primary"], ncol=3,
                       xlabel="Adjusted prevalence ratio vs neither Muslim nor Christian (log scale)"),
         "figC1_sensitivity")

    # Muslims vs Christians: the figures that compare with a reference group
    P3.use_reference("Christian")
    adj_c = mc["risk_adj"]
    save(P3.fig_risk(mc["risk_unadj"], adj_c, labels, levels), "figM3_prevalence_ratios")
    save(P3.fig_panels(mc["conf"], "level", "model", titles, "RR", primary="Fully adjusted", open_rows=("Unadjusted",),
                       xlabel="Prevalence ratio vs Christians (log scale)"), "figM6_confounding")
    save(P3.fig_ratio_each({"unadj": mc["risk_u_adj"], "adj": adj_c}, labels, levels, "RR",
                           (("unadj", "Unweighted", False), ("adj", "Weighted", True))), "figMA1_weighted_vs_unweighted")
    save(P3.fig_ratio_each({"unadj": mc["or"]["each_level_unadj"], "adj": mc["or"]["each_level_adj"]}, labels,
                           levels, "OR"), "figMB1_odds_ratios")
    save(P3.fig_or_alt(mc["or"], levels[0]), "figMB2_alternative_comparisons")
    save(P3.fig_panels(mc["conf_or"], "level", "model", titles, "OR", primary="Fully adjusted",
                       open_rows=("Unadjusted",), xlabel="Odds ratio vs Christians (log scale)"),
         "figMB3_confounding_odds_ratios")
    save(P3.fig_panels(mc["sens"], "level", "spec", tt, "RR", primary=R["sens_primary"], ncol=3,
                       xlabel="Adjusted prevalence ratio vs Christians (log scale)"), "figMC1_sensitivity")
    P3.use_reference("Neither")

    Tb = OUT / "tables"
    for name in ["dist_w", "items", "cov_rr", "conf", "sens"]:
        R[name].to_csv(Tb / f"three_{name}.csv", index=name == "items")
    pd.concat([v.assign(adjustment=k) for k, v in R["risk_w"].items()]).to_csv(Tb / "three_risk.csv", index=False)
    pd.concat([v.assign(model=k) for k, v in R["or"].items()]).to_csv(Tb / "three_odds_ratios.csv", index=False)
    pd.concat([v.assign(adjustment=k) for k, v in mc.items() if k.startswith("risk")]).to_csv(
        Tb / "three_muslim_vs_christian_risk.csv", index=False)
    pd.concat([v.assign(model=k) for k, v in mc["or"].items()]).to_csv(
        Tb / "three_muslim_vs_christian_odds_ratios.csv", index=False)
    mc["sens"].to_csv(Tb / "three_muslim_vs_christian_sens.csv", index=False)
    with open(OUT / "three_results.pkl", "wb") as f:
        pickle.dump(R, f)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
