"""
Run the full analysis: descriptives, models, figures, tables.

    cd code
    ../.venv/bin/python run_all.py            # or: python run_all.py

Outputs go to ../outputs/{tables,figures}; a pickle of all results
(../outputs/results.pkl) feeds build_report.py and build_deck.py.
"""
from __future__ import annotations

import pickle
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import adl_core as A
import adl_plots as P

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Settings (change here; every output is rebuilt from these)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ADL 2017 Combined File selected data PLAY.xlsx"
OUT = ROOT / "outputs"

SETTINGS = dict(
    bin_edges=A.DEFAULT_BIN_EDGES,          # lower bounds of each level: 0 | 1-2 | 3-5 | 6-8 | 9-11
    bin_labels=A.DEFAULT_BIN_LABELS,        # None | Some | Moderate | Elevated | Very elevated
    covariates=A.MAIN_COVARIATES,           # Age, Sex, Education, Race/ethnicity, Region
    move_general_muslims=True,              # analyse the 21 general-sample Muslims as Muslims
    moved_weight="one",                     # their weight: 'one' | 'keep' | 'exclude'
    weight_scaling="sample",                # 'sample' | 'population'
    n_boot=300,                             # bootstrap reps for standardized distributions
    comparison="each_level",                # 'each_level' (at level k vs any other level) |
                                            # 'vs_reference' (level k vs lowest) | 'at_or_above'
)


FIG_DIR = OUT / "figures"


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    if FIG_DIR == OUT / "figures":
        fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)


def main():
    t0 = time.time()
    S = SETTINGS
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    P.set_style()

    raw = A.load_raw(str(DATA))
    df = A.build_analysis_frame(raw, S["bin_edges"], S["bin_labels"], S["move_general_muslims"],
                                S["moved_weight"], S["weight_scaling"])
    levels = list(df["as_level"].cat.categories)
    ranges = A.bin_ranges(S["bin_edges"])
    ref = levels[0]
    R = {"settings": S, "levels": levels, "ranges": ranges}

    # -----------------------------------------------------------------------
    # 1. Descriptives: dataset as delivered (original sample membership & weights)
    # -----------------------------------------------------------------------
    asis = df.copy()
    asis["weight_asis"] = asis["weight_orig"]
    asis["Index6Plus (as delivered)"] = asis["Index6Plus"]
    for c, lab in A.TF_ITEMS.items():
        asis[lab] = pd.Categorical(np.where(asis[c] == 1, "Probably true",
                                            np.where(asis[c] == 2, "Probably false", "DK/refused")),
                                   categories=["Probably true", "Probably false", "DK/refused"])
    demo = ["Religion (Q68)"] + list(A.COVARIATES)
    attitude = [v[0] for v in A.EXTRA_ITEMS.values()]
    groups_asis = {"Combined": asis.index == asis.index,
                   "General sample": asis["sample"] == "General",
                   "Muslim oversample": asis["sample"] == "Oversample"}
    t_asis = A.describe(asis, None, groups_asis, demo + attitude, weight_col="weight_asis",
                        cont_vars=["Q7_11ptScale", "Index6Plus (as delivered)", "Age"])
    items_asis = A.describe(asis, None, groups_asis, list(A.TF_ITEMS.values()), weight_col="weight_asis")
    R["desc_asis"] = t_asis
    R["items_asis"] = items_asis
    R["n_asis"] = {k: int(v.sum()) for k, v in groups_asis.items()}
    R["n_moved"] = int(df["moved"].sum())
    R["moved_profile"] = df[df["moved"]][["as_index", "Race/ethnicity", "Age", "Sex", "weight_orig"]]
    R["zero_weight"] = df[df["weight_orig"] == 0]["Religion (Q68)"].value_counts().to_dict()
    R["kish"] = {s: float(len(d) * (d["weight_orig"] ** 2).sum() / d["weight_orig"].sum() ** 2)
                 for s, d in df.groupby("sample")}

    # -----------------------------------------------------------------------
    # 2. Descriptives by analysis group (after moving the general-sample Muslims)
    # -----------------------------------------------------------------------
    groups_ana = {"Non-Muslim": df["group"] == "Non-Muslim", "Muslim": df["group"] == "Muslim"}
    df["Antisemitism level"] = pd.Categorical([f"{l} ({r})" for l, r in
                                               zip(df["as_level"], [dict(zip(levels, ranges))[l] for l in df["as_level"]])],
                                              categories=[f"{l} ({r})" for l, r in zip(levels, ranges)])
    t_grp = A.describe(df, None, groups_ana, ["Antisemitism level"] + list(A.COVARIATES) + attitude,
                       cont_vars=["as_index", "Elevated+ (6+ stereotypes)", "Age"])
    R["desc_group"] = t_grp
    # Table 1 significance: survey-weighted Wald test and standardized mean difference per variable
    test_vars = ["Antisemitism level"] + list(A.COVARIATES) + attitude
    R["group_tests"] = A.group_difference_tests(df, test_vars, cont_vars=["as_index", "Age"], weighted=True)
    R["group_tests_u"] = A.group_difference_tests(df, test_vars, cont_vars=["as_index", "Age"], weighted=False)
    R["n_group"] = {k: int(v.sum()) for k, v in groups_ana.items()}

    item_pct = pd.DataFrame({g: [100 * np.average(df.loc[m, c + "_true"], weights=df.loc[m, "weight"])
                                 for c in A.TF_ITEMS] for g, m in groups_ana.items()},
                            index=list(A.TF_ITEMS.values()))
    item_pct_unw = pd.DataFrame({g: [100 * df.loc[m, c + "_true"].mean() for c in A.TF_ITEMS]
                                 for g, m in groups_ana.items()}, index=list(A.TF_ITEMS.values()))
    R["item_pct"] = item_pct
    R["item_pct_unw"] = item_pct_unw

    dist_w = A.level_distribution(df, weighted=True)
    dist_u = A.level_distribution(df, weighted=False)
    R["dist_w"], R["dist_u"] = dist_w, dist_u
    R["mean_index"] = {g: float(np.average(df.loc[m, "as_index"], weights=df.loc[m, "weight"]))
                       for g, m in groups_ana.items()}

    # -----------------------------------------------------------------------
    # 3. Regression models
    #    Comparison (SETTINGS['comparison'], default 'each_level'): being AT each level
    #    vs any other level, Muslims vs non-Muslims, from weighted logistic models.
    #    Headline measure: adjusted % and prevalence ratios (marginal standardization);
    #    odds ratios are reported alongside.
    # -----------------------------------------------------------------------
    cov = S["covariates"]
    comp = S["comparison"]
    rcomp = "at_or_above" if comp == "at_or_above" else "each_level"   # risk scale comparison
    lev_titles = {l: f"{l} ({r})" for l, r in zip(levels, ranges)}
    if comp == "vs_reference":
        lev_titles.update({l: f"{l} vs {ref}" for l in levels})
    R["lev_titles"] = lev_titles
    nb = S["n_boot"]
    # odds ratios (all comparisons)
    R["res_w"] = A.run_models(df, cov, weighted=True)
    R["res_u"] = A.run_models(df, cov, weighted=False)
    # risk scale
    R["risk_w"] = {"unadjusted": A.risk_table(df, [], True, rcomp, nb),
                   "adjusted": A.risk_table(df, cov, True, rcomp, nb)}
    R["risk_u"] = {"unadjusted": A.risk_table(df, [], False, rcomp, nb),
                   "adjusted": A.risk_table(df, cov, False, rcomp, nb)}
    R["risk_cum_w"] = {"unadjusted": A.risk_table(df, [], True, "at_or_above", nb),
                       "adjusted": A.risk_table(df, cov, True, "at_or_above", nb)}
    # covariate effects: prevalence ratios (main, Figure 5) and odds ratios (Appendix B)
    cov_rr = A.covariate_rr_table(df, cov, weighted=True, comparison=rcomp, n_boot=nb)
    cov_rr.attrs["titles"] = lev_titles
    R["cov_rr"] = cov_rr
    cov_or = A.covariate_or_table(df, cov, weighted=True, comparison=comp)
    cov_or.attrs["titles"] = lev_titles
    R["cov_or"] = cov_or
    R["cov_or_u"] = A.covariate_or_table(df, cov, weighted=False, comparison=comp)
    # how each adjustment variable moves the estimate (prevalence ratio and odds ratio)
    conf = A.risk_confounding_table(df, cov, weighted=True, comparison=rcomp, n_boot=min(nb, 200))
    conf.attrs["titles"] = lev_titles
    R["conf"] = conf
    conf_or = A.confounding_table(df, cov, weighted=True, comparison=comp)
    conf_or.attrs["titles"] = lev_titles
    R["conf_or"] = conf_or

    # -----------------------------------------------------------------------
    # 4. Sensitivity analyses (adjusted prevalence ratios; each level + 'Elevated or higher')
    # -----------------------------------------------------------------------
    specs = [
        ("Main: weighted, 21 moved (weight = 1)", dict(), True, cov),
        ("Unweighted", dict(), False, cov),
        ("21 moved, keep original weights", dict(moved_weight="keep"), True, cov),
        ("21 general-sample Muslims excluded", dict(moved_weight="exclude"), True, cov),
        ("21 left as non-Muslims (as delivered)", dict(move_general_muslims=False), True, cov),
        ("Muslims weighted to 1.1% of population", dict(weight_scaling="population"), True, cov),
        ("+ marital status, religious attendance", dict(), True, A.EXTENDED_COVARIATES),
    ]
    sens, sens_or = [], []
    for name, kw, weighted, cv in specs:
        args = dict(move_general_muslims=S["move_general_muslims"], moved_weight=S["moved_weight"],
                    weight_scaling=S["weight_scaling"])
        args.update(kw)
        d = A.build_analysis_frame(raw, S["bin_edges"], S["bin_labels"], **args)
        t = A.risk_table(d, cv, weighted, rcomp, n_boot=min(nb, 200))
        o = A.muslim_or(d, cv, weighted, comp)
        if len(levels) > 3 and rcomp != "at_or_above":
            tc = A.risk_table(d, cv, weighted, "at_or_above", n_boot=min(nb, 200))
            t = pd.concat([t, tc[tc["level"] == f"{levels[3]} or higher"]], ignore_index=True)
            oc = A.muslim_or(d, cv, weighted, "at_or_above")
            o = pd.concat([o, oc[oc["level"] == f"{levels[3]} or higher"]], ignore_index=True)
        for x in (t, o):
            x["spec"] = name
            x["n_muslim"] = int(d["muslim"].sum())
        sens.append(t)
        sens_or.append(o)
    R["sens"] = pd.concat(sens, ignore_index=True)
    R["sens"].attrs["titles"] = lev_titles
    R["sens_or"] = pd.concat(sens_or, ignore_index=True)
    R["sens_primary"] = specs[0][0]

    # -----------------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------------
    main_labels = [lev_titles.get(l, l) for l in R["res_w"][f"{comp}_adjusted"]["level"]]
    risk_labels = [lev_titles.get(l, l) for l in R["risk_w"]["adjusted"]["level"]]

    def dist_from_risk(t):
        rows = []
        for _, r in t.iterrows():
            rows.append({"group": "Muslim", "level": r["level"], "pct": r["pct_muslim"],
                         "lo": r.get("pct_muslim_lo", np.nan), "hi": r.get("pct_muslim_hi", np.nan)})
            rows.append({"group": "Non-Muslim", "level": r["level"], "pct": r["pct_nonmuslim"],
                         "lo": r.get("pct_nonmuslim_lo", np.nan), "hi": r.get("pct_nonmuslim_hi", np.nan)})
        return pd.DataFrame(rows)

    R["adj_dist"] = dist_from_risk(R["risk_w"]["adjusted"])
    rr = lambda t: A.as_plot_frame(t, "RR")
    # report versions (figures/) and larger-text slide versions (figures/slides/)
    global FIG_DIR
    for FIG_DIR, scale in [(OUT / "figures", 1.0), (OUT / "figures" / "slides", 1.3)]:
        P.set_style(scale)
        save(P.fig_distribution(dist_w, df, ranges, weighted=True), "fig1_distribution")
        save(P.fig_items(item_pct), "fig2_items")
        save(P.fig_risk(R["risk_w"]["unadjusted"], R["risk_w"]["adjusted"], risk_labels), "fig3_prevalence_ratios")
        if rcomp == "each_level":
            save(P.fig_adjusted_distribution(dist_w, R["adj_dist"], levels), "fig4_adjusted_distribution")
        refs = {c: A.COVARIATES[c][2] for c in cov}
        save(P.fig_covariates(rr(cov_rr), cov, refs, xlabel="Prevalence ratio (log scale), adjusted models"),
             "fig5_covariates")
        save(P.fig_confounding(rr(conf), xlabel="Prevalence ratio, Muslims vs non-Muslims (log scale)"),
             "fig6_confounding")
        # Appendix A: weighted vs unweighted
        save(P.fig_or_each(rr(R["risk_u"]["adjusted"]), rr(R["risk_w"]["adjusted"]), risk_labels,
                           name_a="Unweighted", name_b="Weighted", xlabel=P.RR_XLABEL),
             "figA1_weighted_vs_unweighted")
        save(P.fig_distribution(dist_u, df, ranges, weighted=False), "figA2_distribution_unweighted")
        # Appendix B: odds ratios
        save(P.fig_or_each(R["res_w"][f"{comp}_unadjusted"], R["res_w"][f"{comp}_adjusted"], main_labels),
             "figB1_odds_ratios")
        save(P.fig_or_alt(R["res_w"], ref_label=ref), "figB2_alternative_comparisons")
        save(P.fig_confounding(conf_or), "figB3_confounding_odds_ratios")
        save(P.fig_covariates(cov_or, cov, refs), "figB4_covariates_odds_ratios")
        # Appendix C: sensitivity
        save(P.fig_sensitivity(rr(R["sens"]), R["sens_primary"],
                               xlabel="Adjusted prevalence ratio, Muslims vs non-Muslims (log scale)"),
             "figC1_sensitivity")
    FIG_DIR = OUT / "figures"

    # -----------------------------------------------------------------------
    # Tables
    # -----------------------------------------------------------------------
    T = OUT / "tables"

    def flat(t):
        t = t.copy()
        t.columns = [" | ".join(c) for c in t.columns]
        return t.reset_index()

    or_rows = []
    for wlab, res in [("weighted", R["res_w"]), ("unweighted", R["res_u"])]:
        for k, v in res.items():
            c, adj = k.rsplit("_", 1)
            or_rows.append(v.assign(comparison=A.COMPARISONS[c], adjustment=adj, weights=wlab))
    or_all = pd.concat(or_rows, ignore_index=True)[["comparison", "adjustment", "weights", "level",
                                                    "OR", "CI_low", "CI_high", "p"]]
    R["or_all"] = or_all
    risk_rows = []
    for wlab, rk in [("weighted", R["risk_w"]), ("unweighted", R["risk_u"])]:
        for adj, v in rk.items():
            risk_rows.append(v.assign(adjustment=adj, weights=wlab, comparison=A.COMPARISONS[rcomp]))
    for adj, v in R["risk_cum_w"].items():
        risk_rows.append(v.assign(adjustment=adj, weights="weighted", comparison=A.COMPARISONS["at_or_above"]))
    risk_all = pd.concat(risk_rows, ignore_index=True)
    front = ["comparison", "adjustment", "weights", "level"]
    R["risk_all"] = risk_all[front + [c for c in risk_all.columns if c not in front]]
    tables = {
        "1_desc_as_delivered": flat(t_asis),
        "1b_items_as_delivered": flat(items_asis),
        "2_desc_by_group": flat(t_grp),
        "2b_group_tests_weighted": R["group_tests"],
        "2c_group_tests_unweighted": R["group_tests_u"],
        "3_items_by_group": item_pct.rename_axis("Stereotype").reset_index(),
        "4_level_dist_weighted": dist_w,
        "4b_level_dist_unweighted": dist_u,
        "5_muslim_prevalence_all": R["risk_all"],
        "5b_muslim_OR_all": or_all,
        "6_covariate_PR_weighted": cov_rr,
        "6a_covariate_OR_weighted": cov_or,
        "6b_covariate_OR_unweighted": R["cov_or_u"],
        "7_confounding_prevalence": conf,
        "7b_confounding_OR": conf_or,
        "8_sensitivity_prevalence": R["sens"],
        "8b_sensitivity_OR": R["sens_or"],
    }
    with pd.ExcelWriter(T / "all_tables.xlsx") as xw:
        for name, t in tables.items():
            t.to_csv(T / f"{name}.csv", index=False)
            t.to_excel(xw, sheet_name=name[:31], index=False)

    df.drop(columns=["Antisemitism level"]).to_csv(OUT / "analysis_dataset.csv", index=False)
    with open(OUT / "results.pkl", "wb") as f:
        pickle.dump(R, f)
    print(f"Done in {time.time() - t0:.0f}s. Outputs in {OUT}")


if __name__ == "__main__":
    main()
