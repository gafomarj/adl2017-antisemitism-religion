"""
Text and tables for the sensitivity part of Appendix C (Tables C2-C4), from ../outputs/sensitivity.pkl
(run_sensitivity.py). Used by build_report3.py; blocks() returns plain data so the same content can be put into
other documents.

Block kinds: ("p", html_text) body paragraph (<b> for the lead-in); ("cap", html_text) table caption;
("table", rows, section_rows, widths_in_inches).
"""
from __future__ import annotations

import pickle

import numpy as np

from run_all import OUT

M = ["main", "poisson", "sep", "ipw", "dr"]
MLAB = ["Main analysis", "Modified Poisson", "Separate models", "Weighting (IPW)", "Doubly robust"]
SIX = "Elevated or higher"
LEVLAB = {"None": "None (0)", "Some": "Some (1-2)", "Moderate": "Moderate (3-5)", "Elevated": "Elevated (6-8)",
          "Very elevated": "Very elevated (9-11)", SIX: "Elevated or higher (6+)"}
CMP = [("vsN", "Muslims vs non-Muslims"), ("vsC", "Muslims vs Christians")]


def _f(x):
    return f"{x:.2f}" if x < 1 else f"{x:.1f}"


def _ci(r, lo="lo", hi="hi"):
    d = 2 if r["est"] < 1 else 1
    return f"{r['est']:.{d}f} ({r[lo]:.{d}f}–{r[hi]:.{d}f})"


def blocks():
    s = pickle.load(open(OUT / "sensitivity.pkl", "rb"))
    res, ov, od, dk, levels = s["res"], s["overlap"], s["ordinal"], s["dk"], s["levels"]
    t = {k: v.set_index(["method", "level"]) for k, v in res.items()}
    e = lambda k, m, lev: t[k].loc[(m, lev), "est"]
    VE, EL = "Very elevated", "Elevated"
    high = [EL, VE, SIX]
    # checks the text relies on
    inside = all(t[k].loc[("main", lev), "lo"] <= e(k, m, lev) <= t[k].loc[("main", lev), "hi"]
                 for k in t for m in M[1:] for lev in levels)
    min_lo_high = min(t[k].loc[(m, lev), "lo"] for k in t for m in M for lev in high)
    ve_all = [e(k, m, VE) for k in t for m in M]
    excl99 = [(k, lev) for k in t for lev in levels
              if t[k].loc[("main", lev), "lo99"] <= 1 <= t[k].loc[("main", lev), "hi99"]]
    out = []

    # ---- adjustment method -------------------------------------------------------------------------------------
    out.append(("p",
        "<b>Adjustment method.</b> The adjusted prevalence ratios in the main text come from one logistic model per "
        "level, averaged over the pooled weighted sample (marginal standardization). Table C2 repeats them with four "
        "other methods: a modified Poisson model, whose Muslim coefficient is itself a prevalence ratio, conditional "
        "on the covariates; separate logistic models for Muslims and the comparison group, so that every demographic "
        "effect can differ between the groups, standardized to the Muslim demographic profile; inverse-probability "
        "weighting (IPW), which reweights the comparison group to the Muslim profile without an outcome model; and a "
        "doubly robust (augmented IPW) estimator that combines the two. The methods give similar ratios from None to "
        "Moderate. At Very elevated, the three methods that do not assume the same demographic effects in both "
        f"groups give somewhat lower ratios vs non-Muslims ({_f(e('vsN', 'sep', VE))} with separate models, "
        f"{_f(e('vsN', 'ipw', VE))} with weighting and {_f(e('vsN', 'dr', VE))} doubly robust, against "
        f"{_f(e('vsN', 'main', VE))} in the main analysis), but not vs Christians "
        f"({_f(min(e('vsC', m, VE) for m in M[2:]))} to {_f(max(e('vsC', m, VE) for m in M[2:]))}, against "
        f"{_f(e('vsC', 'main', VE))}). "
        + ("Every alternative estimate lies inside the main analysis's 95% CI, " if inside else "")
        + f"and at Elevated and above no lower confidence limit is below {min_lo_high:.1f}. At Very elevated the "
        f"estimates range from {min(ve_all):.1f} to {max(ve_all):.1f} across methods and comparison groups."))
    rows = [["Level"] + MLAB]
    sec = []
    for k, lab in CMP:
        sec.append(len(rows))
        rows.append([lab] + [""] * len(M))
        for lev in levels:
            rows.append(["   " + LEVLAB[lev]] + [_ci(t[k].loc[(m, lev)]) for m in M])
    out.append(("cap",
        "<b>Table C2.</b> Muslim prevalence ratios (95% CI) by adjustment method, all adjusted for the five "
        "demographics and weighted. Main analysis: as in the main text. Modified Poisson: conditional prevalence "
        "ratio. Separate models, weighting and doubly robust: standardized to the Muslim demographic profile. Vs "
        "Christians, the four alternatives use Muslims and Christians only. CIs: percentile bootstrap, 300 resamples "
        "within the two original samples."))
    out.append(("table", rows, sec, [1.45] + [1.05] * len(M)))

    # ---- overlap -----------------------------------------------------------------------------------------------
    n, c = ov["vsN"], ov["vsC"]
    out.append(("p",
        "<b>Overlap between the groups.</b> The methods differ most where the groups overlap least. Muslims differ "
        "from both comparison groups mainly in race/ethnicity and age (Table 1), so few non-Muslims resemble the "
        "typical Muslim respondent demographically. Table C3 shows this with the propensity score, the modelled "
        "probability of being Muslim given the five demographics. The median Muslim has a propensity of "
        f"{n['ps_m_p'][1]:.2f}, while 95% of non-Muslims are below {n['ps_c_p'][2]:.2f}, and "
        f"{n['pct_m_above_c99']:.0f}% of Muslims are above the 99th percentile of non-Muslims. Reweighting "
        f"non-Muslims to the Muslim profile leaves an effective sample of about {n['ess_comp']:.0f} (from "
        f"{n['ess_comp_before']:,.0f} with the survey weights alone), and the ten largest weights carry "
        f"{n['top10_share']:.0f}% of the total. Overlap with Christians is poorer (effective n about "
        f"{c['ess_comp']:.0f}). This is why the weighting and doubly robust estimates have wide intervals. It also "
        "means that every adjusted estimate relies partly on the model to extrapolate to Muslims whose demographic "
        "profile is rare among non-Muslims and Christians."))
    pct = lambda p: f"{p[1]:.2f} ({p[0]:.2f}–{p[2]:.2f})"
    rows = [["", "vs non-Muslims", "vs Christians"],
            ["Comparison group, n", f"{n['n_comp']:,}", f"{c['n_comp']:,}"],
            ["Effective n, survey weights", f"{n['ess_comp_before']:,.0f}", f"{c['ess_comp_before']:,.0f}"],
            ["Effective n, reweighted to the Muslim profile", f"{n['ess_comp']:,.0f}", f"{c['ess_comp']:,.0f}"],
            ["Share of reweighted total, largest weight", f"{n['max_share']:.1f}%", f"{c['max_share']:.1f}%"],
            ["Share of reweighted total, ten largest weights", f"{n['top10_share']:.1f}%", f"{c['top10_share']:.1f}%"],
            ["Propensity, Muslims: median (5th–95th percentile)", pct(n["ps_m_p"]), pct(c["ps_m_p"])],
            ["Propensity, comparison group: median (5th–95th percentile)", pct(n["ps_c_p"]), pct(c["ps_c_p"])],
            ["Muslims above the comparison group's 99th percentile", f"{n['pct_m_above_c99']:.1f}%",
             f"{c['pct_m_above_c99']:.1f}%"]]
    out.append(("cap",
        "<b>Table C3.</b> Overlap between Muslims and the comparison groups. Propensity: weighted logistic model of "
        "being Muslim given the five demographics. Effective n = (sum of weights)² / sum of squared weights. "
        "Reweighting multiplies each comparison-group weight by propensity / (1 − propensity). Percentage of Muslims "
        "weighted."))
    out.append(("table", rows, [], [3.5, 1.6, 1.6]))

    # ---- ordinal ------------------------------------------------------------------------------------------------
    a, b = od["vsN"], od["vsC"]
    out.append(("p",
        "<b>Ordinal outcome.</b> A single proportional-odds model of the five levels gives an adjusted cumulative "
        f"odds ratio of {a['or']:.1f} (95% CI {a['or_ci'][0]:.1f}–{a['or_ci'][1]:.1f}) for Muslims vs non-Muslims "
        f"and {b['or']:.1f} ({b['or_ci'][0]:.1f}–{b['or_ci'][1]:.1f}) vs Christians. That model assumes the Muslim "
        "odds ratio is the same at every cut-point, and the data do not support this. The separate 'at or above' "
        f"models (Appendix B) give odds ratios that rise from {a['cum_or'][0]:.1f} at Some or higher to "
        f"{a['cum_or'][-1]:.1f} at Very elevated or higher vs non-Muslims; the ratio of the highest to the lowest "
        f"is {a['ratio_top_bottom']:.1f} (95% CI {a['ratio_ci'][0]:.1f}–{a['ratio_ci'][1]:.1f}), and "
        f"{b['ratio_top_bottom']:.1f} ({b['ratio_ci'][0]:.1f}–{b['ratio_ci'][1]:.1f}) vs Christians. The difference "
        "between the groups is larger at the top of the scale than a single ordinal odds ratio implies, which is why "
        "the main analysis reports each level separately."))

    # ---- don't know ----------------------------------------------------------------------------------------------
    dn, dc = dk["vsN"], dk["vsC"]
    tdk = {k: v["table"].set_index("level") for k, v in dk.items()}
    out.append(("p",
        "<b>'Don't know' answers.</b> In the main analysis a 'don't know' or refused answer counts as not "
        "endorsing the statement. Table C4 repeats the main analysis for respondents who answered all 11 statements "
        f"'probably true' or 'probably false'. This excludes {dn['drop_m']:.0f}% of Muslims, {dn['drop_c']:.0f}% of "
        f"non-Muslims and {dc['drop_c']:.0f}% of Christians, so the subset is smaller and more selected. At Elevated "
        "and above the ratios are similar or larger: at Elevated or higher, "
        f"{_f(tdk['vsN'].loc[SIX, 'est'])} vs non-Muslims (main analysis {_f(e('vsN', 'main', SIX))}) and "
        f"{_f(tdk['vsC'].loc[SIX, 'est'])} vs Christians ({_f(e('vsC', 'main', SIX))}). Counting 'don't know' as "
        "not endorsing does not inflate the Muslim estimates; if anything, it is conservative."))
    rows = [["Level", "All respondents (main analysis)", "Answered all 11 statements"]]
    sec = []
    for k, lab in CMP:
        sec.append(len(rows))
        rows.append([lab, "", ""])
        for lev in levels:
            rows.append(["   " + LEVLAB[lev], _ci(t[k].loc[("main", lev)]), _ci(tdk[k].loc[lev])])
    out.append(("cap",
        "<b>Table C4.</b> Muslim prevalence ratios (95% CI) for all respondents and for those who answered all 11 "
        f"statements (no 'don't know' or refused answers: {dn['n_m']} Muslims, {dn['n_c']:,} non-Muslims, "
        f"{dc['n_c']:,} Christians). Main analysis method, adjusted for the five demographics and weighted. Vs "
        "Christians, the complete-answer estimates use Muslims and Christians only."))
    out.append(("table", rows, sec, [1.9, 2.4, 2.4]))

    # ---- multiple comparisons -------------------------------------------------------------------------------------
    lab = {"vsN": "non-Muslims", "vsC": "Christians"}
    ex = "; ".join(f"{lev} vs {lab[k]} (99% CI {t[k].loc[('main', lev), 'lo99']:.2f}–"
                   f"{t[k].loc[('main', lev), 'hi99']:.2f})" for k, lev in excl99)
    out.append(("p",
        "<b>Multiple comparisons.</b> Each comparison reports five levels. With 99% intervals (a Bonferroni "
        "correction for five levels; log-scale intervals from the bootstrap standard error), every main-analysis "
        "prevalence ratio still excludes 1 "
        + (f"except {ex}. " if excl99 else ". ")
        + "The conclusions about Elevated and Very elevated are unaffected."))
    return out
