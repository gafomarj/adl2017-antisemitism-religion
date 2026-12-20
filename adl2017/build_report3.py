"""
The ADL_2017 write-up with Christians as a separate group (Word file; upload to Drive as a Google Doc).

    ../.venv/bin/python run_all.py && ../.venv/bin/python run_three_groups.py && ../.venv/bin/python run_writeup3.py
    ../.venv/bin/python build_report3.py      -> ../outputs/ADL_2017_writeup_three_groups.docx

Text follows the edited Google Doc version of the write-up (ADL_2017_write-up), with additions for Christians.
Descriptive tables and figures: Muslim, Christian, All others (neither Muslim nor Christian). Ratio figures and tables: Muslims vs non-Muslims (from
run_all.py) and Muslims vs Christians (from run_three_groups.py), same covariates and weights.
"""
from __future__ import annotations

import pickle
from datetime import date

import pandas as pd

from reportlab.lib.units import inch

import adl_core as A
import build_report as B

B.TARGET = "docx"
P, bullets, table, KeepTogether, PageBreak, Spacer = B.P, B.bullets, B.table, B.KeepTogether, B.PageBreak, B.Spacer
fmt_or, fmt_rr = B.fmt_or, B.fmt_rr
OUT = B.OUT
FIG = OUT / "figures" / "writeup3"
DOCX = OUT / "ADL_2017_writeup_three_groups.docx"
ADJ = "age group, sex, education, race/ethnicity and region"


def figure(name, caption, width=6.9 * inch):
    return ("fig", FIG / f"{name}.png", caption, width / inch)


def main():
    R = pickle.load(open(OUT / "results.pkl", "rb"))
    R3 = pickle.load(open(OUT / "three_results.pkl", "rb"))
    W = pickle.load(open(OUT / "writeup3.pkl", "rb"))
    mc = R3["mc"]
    levels, ranges = R["levels"], R["ranges"]
    lt = R["lev_titles"]
    ng = R["n_group"]
    n3 = W["n3"]
    dw = R["dist_w"].set_index(["group", "level"])
    du = R["dist_u"].set_index(["group", "level"])
    d3 = R3["dist_w"].set_index(["group", "level"])
    comp = R["settings"]["comparison"]
    rw, ru = R["res_w"], R["res_u"]
    oa = rw[f"{comp}_adjusted"].set_index("level")
    ou = rw[f"{comp}_unadjusted"].set_index("level")
    pa = R["risk_w"]["adjusted"].set_index("level")
    pu = R["risk_w"]["unadjusted"].set_index("level")
    upa = R["risk_u"]["adjusted"].set_index("level")
    upu = R["risk_u"]["unadjusted"].set_index("level")
    ca = R["risk_cum_w"]["adjusted"].set_index("level")
    cu = R["risk_cum_w"]["unadjusted"].set_index("level")
    M = lambda t: t[t["group"] == "Muslim"].set_index("level")     # Muslim vs Christian rows
    qa, qu = M(mc["risk_adj"]), M(mc["risk_unadj"])
    uqa, uqu = M(mc["risk_u_adj"]), M(W["mc_u"]["unadj"])
    qca, qcu = M(W["mc_cum"]["adj"]), M(W["mc_cum"]["unadj"])
    qo, qou = M(mc["or"]["each_level_adj"]), M(mc["or"]["each_level_unadj"])
    uqo, uqou = M(W["mc_or_u"]["adj"]), M(W["mc_or_u"]["unadj"])
    qvr = M(mc["or"]["vs_reference_adj"])
    item = R3["items"]
    conf = R["conf"]
    qconf = mc["conf"][mc["conf"].group == "Muslim"]
    sens = R["sens"]
    elev = f"{levels[3]} or higher"
    L0, L1, L2, L3, L4 = levels
    pe = {g: dw.loc[(g, L3), "pct"] + dw.loc[(g, L4), "pct"] for g in ["Muslim", "Non-Muslim"]}
    pe3 = {g: d3.loc[(g, L3), "pct"] + d3.loc[(g, L4), "pct"] for g in ["Christian", "Neither"]}

    def cf(model, lev, t=conf):
        return t[(t.model == model) & (t.level == lev)]["RR"].iloc[0]

    def maxdev(s):
        main_s = s[s.spec == R["sens_primary"]].set_index("level")["RR"]
        alt = s[(s.spec != R["sens_primary"]) & (s.spec != "Unweighted")]
        return 100 * max(abs(r["RR"] / main_s[r["level"]] - 1) for _, r in alt.iterrows())

    max_dev = maxdev(sens)
    max_dev_c = maxdev(mc["sens"][mc["sens"].group == "Muslim"])
    adj3 = R3["risk_w"]["adj"].groupby("group")["pct"].sum()

    story = [P("Antisemitic stereotypes among US Muslims, Christians and all others", "title"),
             P(f"Analysis of the ADL 2017 US survey (general-population sample and Muslim oversample) "
               f"&nbsp;·&nbsp; {date.today().day} {date.today():%b %Y}", "sub")]

    # ------------------------------------------------------------------ summary
    story.append(P("Summary", "h1"))
    story += bullets([
        f"Muslims (n = {ng['Muslim']}) endorsed more of the 11 stereotypes than non-Muslims "
        f"(n = {ng['Non-Muslim']:,}): weighted mean {R['mean_index']['Muslim']:.1f} vs "
        f"{R['mean_index']['Non-Muslim']:.1f} (Christians {W['mean3']['Christian']:.1f}, all others "
        f"{W['mean3']['Neither']:.1f}). {dw.loc[('Muslim', L0), 'pct']:.0f}% of Muslims and "
        f"{dw.loc[('Non-Muslim', L0), 'pct']:.0f}% of non-Muslims endorsed none (Christians "
        f"{d3.loc[('Christian', L0), 'pct']:.0f}%, all others {d3.loc[('Neither', L0), 'pct']:.0f}%); {pe['Muslim']:.0f}% "
        f"and {pe['Non-Muslim']:.0f}% endorsed six or more (Christians {pe3['Christian']:.0f}%, all others "
        f"{pe3['Neither']:.0f}%).",
        f"Prevalence ratios after adjustment for age, sex, education, race/ethnicity and region: Muslims were "
        f"{pa.loc[L0, 'RR']:.2f} times as likely as non-Muslims to endorse no stereotypes, and {pa.loc[L1, 'RR']:.2f}, "
        f"{pa.loc[L2, 'RR']:.1f}, {pa.loc[L3, 'RR']:.1f} and {pa.loc[L4, 'RR']:.1f} times as likely to be at the Some, "
        f"Moderate, Elevated and Very elevated levels. Adjusted, {ca.loc[elev, 'pct_muslim']:.0f}% of Muslims and "
        f"{ca.loc[elev, 'pct_nonmuslim']:.0f}% of non-Muslims endorsed six or more stereotypes (prevalence ratio "
        f"{ca.loc[elev, 'RR']:.1f}).",
        f"Compared with Christians (n = {n3['Christian']:,}), the largest non-Muslim group, Muslims were "
        f"{qa.loc[L0, 'RR']:.2f} times as likely to endorse no stereotypes, and {qa.loc[L1, 'RR']:.2f}, "
        f"{qa.loc[L2, 'RR']:.1f}, {qa.loc[L3, 'RR']:.1f} and {qa.loc[L4, 'RR']:.1f} times as likely to be at the Some, "
        f"Moderate, Elevated and Very elevated levels (same adjustment). Adjusted, {qca.loc[elev, 'pct']:.0f}% of Muslims "
        f"and {qca.loc[elev, 'pct_ref']:.0f}% of Christians endorsed six or more (prevalence ratio "
        f"{qca.loc[elev, 'RR']:.1f}).",
        f"Adjustment had a small impact: it lowered the Moderate ratio ({pu.loc[L2, 'RR']:.1f} to "
        f"{pa.loc[L2, 'RR']:.1f}), mainly through race/ethnicity, and raised the Elevated ({pu.loc[L3, 'RR']:.1f} to "
        f"{pa.loc[L3, 'RR']:.1f}) and Very elevated ({pu.loc[L4, 'RR']:.1f} to {pa.loc[L4, 'RR']:.1f}) ratios, mainly through "
        f"age. The Muslim vs Christian ratios moved the same way.",
        f"Odds ratios show a similar pattern but are farther from 1 due to common outcomes (adjusted: "
        f"{oa.loc[L0, 'OR']:.2f} for None, {oa.loc[L4, 'OR']:.1f} for Very elevated; vs Christians {qo.loc[L0, 'OR']:.2f} and "
        f"{qo.loc[L4, 'OR']:.1f}; Table 2 and Appendix B.)",
        f"Results change by at most {max_dev:.0f}% ({max_dev_c:.0f}% for the comparison with Christians) under "
        f"different handling of the 21 general-sample Muslims, population-share weighting, or added covariates "
        f"(Appendix A).",
    ])

    # ------------------------------------------------------------------ data
    nr = R3["neither_religion"]
    names = {"None/atheist/agnostic": "no religion", "DK/refused": "don't know or refused", "Other": "'Other religion' (Q68 answer)",
             "Jewish": "Jewish", "Buddhist": "Buddhist", "Hindu": "Hindu"}
    parts = ", ".join(f"{names[k]} {nr[k]:,}" for k in names if nr.get(k))
    story.append(P("Data", "h1"))
    story.append(P(
        f"The file contains two telephone samples of US adult citizens: a general-population sample "
        f"(n = {R['n_asis']['General sample']:,}; interviewed 16–26 January 2017) and a Muslim oversample "
        f"(n = {R['n_asis']['Muslim oversample']:,}; 31 January–22 February 2017). The 'Rawdata' sheet is the two "
        f"samples stacked. Each sample has its own weight (InternationalTotalWeight), scaled to sum to the sample "
        f"size. The Kish design effects from weighting are {R['kish']['General']:.2f} (general) and "
        f"{R['kish']['Oversample']:.2f} (oversample). Thirty general-sample respondents "
        f"({R['zero_weight'].get('Buddhist', 0)} Buddhist, {R['zero_weight'].get('Hindu', 0)} Hindu) have a weight "
        f"of zero; they count in unweighted results only."))
    story.append(P(
        f"<b>Reassigning general-sample Muslims.</b> {R['n_moved']} general-sample respondents identify as Muslim "
        f"(Q68). They are analysed as Muslims, giving {ng['Muslim']} Muslims and {ng['Non-Muslim']:,} non-Muslims. "
        f"Their original weights were calibrated to general-population targets and do not relate to the "
        f"oversample's calibration, so each was given a weight of 1 (the mean oversample weight). Weights were then "
        f"rescaled within each group to average 1."))
    story.append(P(
        f"<b>Christians and all others.</b> The non-Muslims, all from the general-population sample, are split by "
        f"self-reported religion (Q68) into Christians (n = {n3['Christian']:,}) and all others (n = "
        f"{n3['Neither']:,}), meaning everyone who is neither Muslim nor Christian: {parts}. 'All others' is "
        f"therefore not the same as the 'Other religion' answer in Q68, which is one part of it. Descriptive tables and figures show the three groups. Ratio figures and tables compare Muslims "
        f"with all non-Muslims and with Christians. Where the three groups are analysed together, weights are "
        f"rescaled within each of the three groups to average 1."))
    story.append(P(
        "<b>Antisemitism measure.</b> Respondents rated 11 statements about Jews (Q8A–Q8K) as 'probably true' or "
        "'probably false'. The index is the number rated 'probably true' (0–11); 'don't know' counts as not "
        "endorsing, which reproduces the file's Q7_11ptScale. The index was grouped into five levels: None (0), "
        "Some (1–2), Moderate (3–5), Elevated (6–8) and Very elevated (9–11). Elevated or higher corresponds to ADL's "
        "conventional 6+ cut-off (Index6Plus in the file)."))

    # ------------------------------------------------------------------ methods
    story.append(P("Methods", "h1"))
    story.append(P(
        "<b>Descriptive statistics</b> are reported as counts, unweighted percentages and weighted percentages for "
        "the analysis groups (Muslim, Christian, all others; analysis weights), and for the dataset as delivered "
        "(combined, general sample, oversample; original weights) in the appendix."))
    story.append(P(
        "<b>Models.</b> The question is how likely Muslims are, compared with non-Muslims, to be at each level. "
        "For each of the five levels, a weighted logistic regression models being at that level versus any other "
        "level, with a Muslim indicator. Each model was fit without covariates (unadjusted) and with age group, "
        "sex, education (years of schooling), race/ethnicity and Census region (adjusted). These are background "
        "characteristics that can affect both religious identity and attitudes. Refused or don't-know answers are "
        "kept as their own category, so no respondents are dropped. Religious attendance and political attitudes "
        "were left out of the main model because they are part of, or follow from, religious identity; attendance "
        "is added in a sensitivity analysis. Muslims are also compared with Christians: those models include all "
        "three groups, with indicators for Muslims and all others and Christians as the reference, and the same "
        "covariates."))
    story.append(P(
        "<b>Effect measures.</b> Adjusted percentages come from marginal standardization: each respondent's "
        "predicted probability is computed with the Muslim indicator set to 1 and to 0, and each set is averaged "
        "with weights over the full sample. Their ratio is the adjusted prevalence ratio and their difference the "
        "adjusted percentage-point difference. For the comparison with Christians, every respondent is set to "
        "Muslim and then to Christian, averaged over the full three-group sample. Without covariates these equal "
        "the observed weighted percentages. The data are cross-sectional, so 'risk' means prevalence. Prevalence "
        f"ratios are the main measure because the levels are common: {dw.loc[('Non-Muslim', L0), 'pct']:.0f}% of "
        f"non-Muslims are at None, and there the odds ratio ({ou.loc[L0, 'OR']:.2f}) is much further from 1 than "
        f"the prevalence ratio ({pu.loc[L0, 'RR']:.2f}). Odds ratios are reported alongside."))
    story.append(P(
        "<b>Uncertainty.</b> Odds-ratio standard errors use Taylor linearization (the sandwich estimator) with the "
        "two original samples as strata and each respondent as a primary sampling unit. This matches R's "
        "<i>survey::svyglm</i> with <i>svydesign(ids = ~1, strata = ~sample, weights = ~weight)</i>; point "
        "estimates were checked against statsmodels and agree to machine precision. Prevalence measures use "
        f"percentile intervals from {R['settings']['n_boot']} bootstrap resamples drawn within each sample."))
    story.append(P(
        "<b>Covariate effects</b> are shown two ways, both as prevalence ratios. Figure 5 gives the adjusted "
        "prevalence ratio for each level of each covariate against its reference category, computed the same way "
        "as the Muslim estimate (that covariate set to each level in turn for every respondent, everything else as "
        "observed); the covariate estimates are from the Muslim vs non-Muslim models, with the Muslim vs Christian "
        "ratio shown alongside. Figure 6 shows the Muslim prevalence ratios, vs non-Muslims and vs Christians, "
        "re-estimated after adding each covariate alone and after removing each covariate from the full model. The "
        "odds-ratio versions are in Appendix B. Appendix B gives two other ways to compare the groups across "
        "levels: each level against None (multinomial model) and at or above each level."))

    # ------------------------------------------------------------------ results
    story.append(P("Results", "h1"))
    story.append(P("Sample characteristics", "h2"))
    gt = R["group_tests"].set_index("Variable")
    gc = W["tests_mc"].set_index("Variable")
    dgw = R["desc_group"]
    d3d = W["desc3"]

    def smd(v, t=gt):
        return t.loc[v, "SMD"]

    def wpct(var, levs, g, t=dgw):
        return sum(t.loc[(var, l), (g, "wt %")] for l in levs)

    story.append(P(
        f"Table 1 compares the analysis groups, with a survey-weighted test and a standardized mean difference (SMD) "
        f"for each variable. With samples this large, small differences reach significance, so the SMD is the "
        f"better guide to how much the groups differ; values above 0.1 are usually read as meaningful. The largest "
        f"differences are in race/ethnicity (SMD {smd('Race/ethnicity'):.2f}): Muslims are more often Asian, Black or "
        f"of another race. Muslims are also younger ({wpct('Age group', ['18-24', '25-34'], 'Muslim'):.0f}% under 35 "
        f"vs {wpct('Age group', ['18-24', '25-34'], 'Non-Muslim'):.0f}%; SMD {smd('Age group'):.2f}) and more often "
        f"live in the Northeast or Midwest (SMD {smd('Region'):.2f}). Education differs moderately (SMD "
        f"{smd('Education'):.2f}), mostly because more Muslims declined to answer "
        f"({dgw.loc[('Education', 'Educ. refused'), ('Muslim', 'wt %')]:.0f}% vs "
        f"{dgw.loc[('Education', 'Educ. refused'), ('Non-Muslim', 'wt %')]:.0f}%) and more reported 18+ years "
        f"({dgw.loc[('Education', '18+ yrs'), ('Muslim', 'wt %')]:.0f}% vs "
        f"{dgw.loc[('Education', '18+ yrs'), ('Non-Muslim', 'wt %')]:.0f}%). Sex differs little "
        f"({dgw.loc[('Sex', 'Male'), ('Muslim', 'wt %')]:.0f}% vs {dgw.loc[('Sex', 'Male'), ('Non-Muslim', 'wt %')]:.0f}% "
        f"male; SMD {smd('Sex'):.2f}, p = {A.fmt_p(gt.loc['Sex', 'p'])}). All demographic differences are "
        f"statistically significant (p &lt; 0.05). Muslims more often declined demographic questions: 12% did not "
        f"give their age, vs 4% of non-Muslims (unweighted)."))
    story.append(P(
        f"The differences between Muslims and Christians are similar or larger: race/ethnicity (SMD "
        f"{smd('Race/ethnicity', gc):.2f}), age (SMD {smd('Age group', gc):.2f}; "
        f"{wpct('Age group', ['18-24', '25-34'], 'Christian', d3d):.0f}% of Christians are under 35), region (SMD "
        f"{smd('Region', gc):.2f}) and education (SMD {smd('Education', gc):.2f}). Christians are older than all "
        f"others ({wpct('Age group', ['50-64', '65+'], 'Christian', d3d):.0f}% aged 50 or over vs "
        f"{wpct('Age group', ['50-64', '65+'], 'Neither', d3d):.0f}%)."))

    def smd_cell(var, t, in_section=True):
        v, p = t.loc[var, "SMD"], t.loc[var, "p"]
        if p < 0.001:
            return f"{v:.2f}*" if in_section else f"<b>{v:.2f}*</b>"
        return f"<nb>{v:.2f}" if in_section else f"{v:.2f}"

    G = [("Muslim", "Muslim"), ("Christian", "Christian"), ("Neither", "All others")]
    rows = [[""] + sum([[f"{lab} (n = {n3[g]:,})", "", ""] for g, lab in G], []) + ["SMD vs", ""],
            [""] + ["n", "%", "wt %"] * 3 + ["non-Muslims", "Christians"]]
    sec = []
    for var in ["Antisemitism level"] + A.MAIN_COVARIATES:
        sec.append(len(rows))
        rows.append([var] + [""] * 9 + [smd_cell(var, gt), smd_cell(var, gc)])
        for lev in d3d.loc[var].index:
            r = d3d.loc[(var, lev)]
            rows.append(["&nbsp;&nbsp;&nbsp;" + lev] + sum([[f"{int(r[(g, 'n')]):,}", f"{r[(g, '%')]:.1f}",
                                                             f"{r[(g, 'wt %')]:.1f}"] for g, _ in G], []) + ["", ""])
    r = d3d.loc[("as_index", "mean (SD)")]
    rows.append(["Stereotypes endorsed, mean (SD)"] + sum([["", r[(g, "%")], r[(g, "wt %")]] for g, _ in G], []) +
                [smd_cell("as_index", gt, False), smd_cell("as_index", gc, False)])
    story.append(P("<b>Table 1.</b> Characteristics of the analysis groups. n = unweighted count; % = unweighted "
                   "column percentage; wt % = weighted column percentage. Mean and proportion rows show the "
                   "unweighted value under % and the weighted value under wt %. Education is years of schooling. All others = neither Muslim nor "
                   "Christian. SMD = standardized mean difference between Muslims and non-Muslims (Christians and "
                   "all others together) and between Muslims and Christians (multi-category version for categorical "
                   "variables; above 0.1 is usually read as a meaningful imbalance). Bold with * = p &lt; 0.001, "
                   "survey-weighted Wald test of association between the variable and group (linearized variance, "
                   "the two samples as strata).", "cap"))
    story.append(table(rows, [1.45 * inch] + [0.4 * inch, 0.45 * inch, 0.45 * inch] * 3 + [0.62 * inch, 0.62 * inch],
                       header_rows=2, section_rows=sec,
                       spans=[((1, 0), (3, 0)), ((4, 0), (6, 0)), ((7, 0), (9, 0)), ((10, 0), (11, 0))]))
    story.append(Spacer(1, 10))

    story.append(P("Distribution of stereotype endorsement", "h2"))
    fi, fg = "Too much power in international financial markets", "Too much control over the US government"
    fb, fl = "People hate Jews because of the way Jews behave", "More loyal to Israel than to this country"
    it = lambda lab, g: item.loc[lab, g]
    story.append(P(
        f"Half of non-Muslims ({dw.loc[('Non-Muslim', L0), 'pct']:.0f}%) endorsed none of the stereotypes "
        f"(Christians {d3.loc[('Christian', L0), 'pct']:.0f}%, all others {d3.loc[('Neither', L0), 'pct']:.0f}%), "
        f"compared with {dw.loc[('Muslim', L0), 'pct']:.0f}% of Muslims (Figure 1). Muslims are more likely than "
        f"Christians and all others to be at every level from Moderate upward. Christians are more often than all others at "
        f"the Some ({d3.loc[('Christian', L1), 'pct']:.0f}% vs {d3.loc[('Neither', L1), 'pct']:.0f}%) and Elevated "
        f"({d3.loc[('Christian', L3), 'pct']:.0f}% vs {d3.loc[('Neither', L3), 'pct']:.0f}%) levels. Every individual "
        f"item was endorsed more often by Muslims (Figure 2). The largest gaps are for statements about Jewish power "
        f"and control: {it(fi, 'Muslim'):.0f}% of Muslims vs {it(fi, 'Christian'):.0f}% of Christians and "
        f"{it(fi, 'Neither'):.0f}% of all others for financial markets, {it(fg, 'Muslim'):.0f}% vs {it(fg, 'Christian'):.0f}% "
        f"and {it(fg, 'Neither'):.0f}% for the US government. The smallest gap is for 'People hate Jews because of "
        f"the way Jews behave' ({it(fb, 'Muslim'):.0f}% vs {it(fb, 'Christian'):.0f}% and {it(fb, 'Neither'):.0f}%). "
        f"The statement Christians endorse most is that Jews are more loyal to Israel ({it(fl, 'Christian'):.0f}%, vs "
        f"{it(fl, 'Muslim'):.0f}% of Muslims and {it(fl, 'Neither'):.0f}% of all others)."))
    story.append(figure("fig1_distribution",
                        "<b>Figure 1.</b> Weighted distribution of antisemitism level (a) and of the 0–11 stereotype "
                        "count (b), by group. All others = neither Muslim nor Christian. Error bars are 95% confidence "
                        "intervals."))
    story.append(figure("fig2_items",
                        "<b>Figure 2.</b> Weighted percentage rating each statement about Jews 'probably true', by "
                        "group. Items are sorted by the Muslim percentage.", width=6.0 * inch))

    story.append(P("Muslims vs non-Muslims and vs Christians at each level", "h2"))
    story.append(P(
        f"Muslims were less likely than non-Muslims to be at the None and Some levels and more likely to be at "
        f"each higher level (Figure 3, Table 2). The prevalence ratio rises from {pa.loc[L0, 'RR']:.2f} at None to "
        f"{pa.loc[L4, 'RR']:.1f} at Very elevated. In percentage points, the largest differences are at None "
        f"({pa.loc[L0, 'RD']:+.0f}) and Elevated ({pa.loc[L3, 'RD']:+.0f}). Adjusted and unadjusted estimates are close "
        f"at every level."))
    story.append(P(
        f"Compared with Christians the pattern is the same: the prevalence ratio rises from {qa.loc[L0, 'RR']:.2f} at "
        f"None to {qa.loc[L4, 'RR']:.1f} at Very elevated, and the largest percentage-point differences are at None "
        f"({qa.loc[L0, 'RD']:+.0f}) and Elevated ({qa.loc[L3, 'RD']:+.0f}). The Elevated ratio is smaller than against "
        f"all non-Muslims ({qa.loc[L3, 'RR']:.1f} vs {pa.loc[L3, 'RR']:.1f}) because Christians are more often at "
        f"Elevated than all others; the Very elevated ratio is larger ({qa.loc[L4, 'RR']:.1f} vs "
        f"{pa.loc[L4, 'RR']:.1f})."))
    story.append(figure("fig3_prevalence_ratios",
                        "<b>Figure 3.</b> Muslims vs non-Muslims (blue) and vs Christians (green) at each level: (a) "
                        "prevalence ratio and (b) difference in percentage points. Open markers: unadjusted (observed "
                        f"weighted percentages). Filled: adjusted for {ADJ}. Lines are 95% bootstrap confidence "
                        "intervals."))
    rows = [["Level", "Muslim %", "Comparison %", "Prevalence ratio, unadjusted", "Prevalence ratio, adjusted",
             "Difference, pts", "Odds ratio, adjusted"]]
    sec = [len(rows)]
    rows.append(["Muslims vs non-Muslims"] + [""] * 6)
    for lev in levels:
        rows.append([lt[lev], f"{pa.loc[lev, 'pct_muslim']:.1f}", f"{pa.loc[lev, 'pct_nonmuslim']:.1f}",
                     fmt_rr(pu.loc[lev]), fmt_rr(pa.loc[lev]), f"{pa.loc[lev, 'RD']:+.1f}", fmt_or(oa.loc[lev])])
    rows.append([f"{L3} or higher (6+)", f"{ca.loc[elev, 'pct_muslim']:.1f}", f"{ca.loc[elev, 'pct_nonmuslim']:.1f}",
                 fmt_rr(cu.loc[elev]), fmt_rr(ca.loc[elev]), f"{ca.loc[elev, 'RD']:+.1f}",
                 fmt_or(rw["at_or_above_adjusted"].set_index("level").loc[elev])])
    sec.append(len(rows))
    rows.append(["Muslims vs Christians"] + [""] * 6)
    for lev in levels:
        rows.append([lt[lev], f"{qa.loc[lev, 'pct']:.1f}", f"{qa.loc[lev, 'pct_ref']:.1f}", fmt_rr(qu.loc[lev]),
                     fmt_rr(qa.loc[lev]), f"{qa.loc[lev, 'RD']:+.1f}", fmt_or(qo.loc[lev])])
    rows.append([f"{L3} or higher (6+)", f"{qca.loc[elev, 'pct']:.1f}", f"{qca.loc[elev, 'pct_ref']:.1f}",
                 fmt_rr(qcu.loc[elev]), fmt_rr(qca.loc[elev]), f"{qca.loc[elev, 'RD']:+.1f}",
                 fmt_or(M(mc["or"]["at_or_above_adj"]).loc[elev])])
    story.append(KeepTogether([
        P("<b>Table 2.</b> Muslims vs non-Muslims and vs Christians at each level (weighted). Comparison % = "
          "non-Muslims or Christians. Percentages and difference are adjusted (standardized). 95% CIs in "
          "parentheses. Odds ratios: at the level vs any other level.", "cap"),
        table(rows, [1.15 * inch, 0.6 * inch, 0.75 * inch, 1.15 * inch, 1.15 * inch, 0.75 * inch, 1.15 * inch],
              section_rows=sec)]))
    story.append(Spacer(1, 10))
    story.append(P(
        f"Adjusted percentages are close to the observed ones (Figure 4). The standard population is the whole "
        f"weighted sample, which is mostly non-Muslim, so Christians' and all others' adjusted percentages barely move. "
        f"Each level has its own model, so the adjusted percentages for a group need not sum exactly to 100 "
        f"(Muslims: {adj3['Muslim']:.1f})."))
    story.append(figure("fig4_adjusted_distribution",
                        "<b>Figure 4.</b> (a) Observed weighted percentage at each level. (b) Adjusted percentage: "
                        "predicted with every respondent assigned to each group in turn, averaged over the weighted "
                        "sample (three-group models). Error bars: 95% CIs (b: bootstrap)."))

    story.append(P("Effects of the adjustment variables", "h2"))
    co = R["cov_rr"].set_index(["level", "term"])

    def c(lev, term):
        v = co.loc[(lev, term), "RR"]
        return f"{v:.2f}" if v < 1 else f"{v:.1f}"

    def cci(lev, term):
        r = co.loc[(lev, term)]
        return f"{r['RR']:.2f}, 95% CI {r['RR_lo']:.2f}–{r['RR_hi']:.2f}"

    story.append(P(
        f"Figure 5 gives the adjusted prevalence ratio for every covariate level. Respondents with 16–17 and 18+ "
        f"years of schooling were {c(L0, 'Education: 16-17 yrs')} and {c(L0, 'Education: 18+ yrs')} times as likely "
        f"as those with 12 or fewer to endorse no stereotypes, and {c(L3, 'Education: 16-17 yrs')} and "
        f"{c(L3, 'Education: 18+ yrs')} times as likely to be at Elevated. Women were {c(L0, 'Sex: Female')} times "
        f"as likely as men to endorse none and {c(L3, 'Sex: Female')} times as likely to be at Elevated. Black and "
        f"Hispanic respondents were {c(L0, 'Race/ethnicity: Black')} and {c(L0, 'Race/ethnicity: Hispanic')} times "
        f"as likely as White respondents to endorse none, and {c(L2, 'Race/ethnicity: Black')} and "
        f"{c(L2, 'Race/ethnicity: Hispanic')} times as likely to be at Moderate. Respondents aged 65 and over were "
        f"{c(L0, 'Age group: 65+')} times as likely as those aged 35–49 to endorse none and possibly more likely to be "
        f"at Very elevated ({cci(L4, 'Age group: 65+')}); those aged 18–24 were much less likely to be at Very elevated "
        f"({cci(L4, 'Age group: 18-24')}). Every covariate effect is much smaller than the Muslim vs non-Muslim and "
        f"Muslim vs Christian differences at the Elevated and Very elevated levels."))
    story.append(P(
        f"Figure 6 shows how each covariate moves the Muslim prevalence ratio. Age raised the ratios at the high "
        f"end: adding age alone moved the Very elevated ratio from {cf('Unadjusted', L4):.1f} to "
        f"{cf('+ Age group only', L4):.1f}. Muslims are younger, and the youngest respondents were "
        f"much less likely to be at Very elevated. Race/ethnicity lowered the Moderate ratio ({cf('Unadjusted', L2):.1f} to "
        f"{cf('+ Race/ethnicity only', L2):.1f} when added alone): Muslims are more often Black, and Black "
        f"respondents were more likely to be at Moderate. Region alone lowered the Very elevated ratio "
        f"({cf('Unadjusted', L4):.1f} to {cf('+ Region only', L4):.1f}). The None and Some ratios barely changed "
        f"under any adjustment set, and no set brings any ratio near 1. The Muslim vs Christian ratios respond the "
        f"same way: age alone moved the Very elevated ratio from {cf('Unadjusted', L4, qconf):.1f} to "
        f"{cf('+ Age group only', L4, qconf):.1f}, and race/ethnicity alone lowered the Moderate ratio from "
        f"{cf('Unadjusted', L2, qconf):.1f} to {cf('+ Race/ethnicity only', L2, qconf):.1f}."))
    story.append(figure("fig5_covariates",
                        "<b>Figure 5.</b> Adjusted prevalence ratios for every variable in the weighted models, by "
                        "level (being at that level vs any other level). Each covariate level is compared with its "
                        "reference category, in brackets (Muslim vs non-Muslim models). The Muslim vs non-Muslim "
                        "ratio is in blue and the Muslim vs Christian ratio in green. Lines: 95% bootstrap CIs; arrows "
                        "mark intervals that extend past the axis. Odds ratios: Figure B4."))
    story.append(figure("fig6_confounding",
                        "<b>Figure 6.</b> Muslim prevalence ratio vs non-Muslims (blue) and vs Christians (green) at "
                        "each level under different adjustment sets. '+ X only' adjusts for X alone; 'Full – X' "
                        "adjusts for all covariates except X. Open markers: unadjusted. Dashed lines: fully adjusted. "
                        "Each panel has its own scale. 95% CIs from 200 bootstrap resamples. Appendix B shows the "
                        "same analysis for odds ratios."))

    story.append(P("Limitations", "h1"))
    story += bullets([
        "The data are cross-sectional and from early 2017. The estimates describe associations, adjusted for the "
        "listed demographics. They do not isolate a causal effect of religion.",
        "Some potentially important variables are absent: nativity, country of origin, income, and political "
        "ideology. Muslims refused demographic questions more often, which limits adjustment.",
        f"Muslims answered 'don't know' to 12% of the stereotype items, compared with 6% for non-Muslims "
        f"(Christians {W['dk3']['Christian']:.0f}%, all others {W['dk3']['Neither']:.0f}%).",
        "The oversample design (frame, calibration targets) is not documented. The analysis uses the weights as "
        "supplied but it is unclear how they were calculated.",
        f"'Christian' is self-reported religion (Q68) and does not distinguish denominations or religiosity. The "
        f"'all others' group mixes people with no religion, other religions and {nr.get('Jewish', 0)} Jewish "
        f"respondents.",
    ])

    # ------------------------------------------------------------------ appendix A
    story.append(PageBreak())
    story.append(P("Appendix A. Weighted vs unweighted estimates", "h1"))
    story.append(P(
        f"Unweighted estimates are further from 1 at every level except Moderate. Weighting narrows the gap: it "
        f"lowers the Muslim share at Very elevated ({du.loc[('Muslim', L4), 'pct']:.1f}% unweighted vs "
        f"{dw.loc[('Muslim', L4), 'pct']:.1f}% weighted) and raises the non-Muslim share at Elevated "
        f"({du.loc[('Non-Muslim', L3), 'pct']:.1f}% vs {dw.loc[('Non-Muslim', L3), 'pct']:.1f}%). The direction and "
        f"ordering of the results do not change. The same holds for Muslims vs Christians (unweighted adjusted ratios "
        f"{uqa.loc[L0, 'RR']:.2f} at None to {uqa.loc[L4, 'RR']:.1f} at Very elevated; weighted {qa.loc[L0, 'RR']:.2f} and "
        f"{qa.loc[L4, 'RR']:.1f})."))
    story.append(figure("figA1_weighted_vs_unweighted",
                        "<b>Figure A1.</b> Adjusted prevalence ratios, Muslims vs non-Muslims (blue) and vs Christians "
                        "(green), unweighted (open) vs weighted (filled)."))
    rows = [["Level", "Unweighted, unadjusted", "Unweighted, adjusted", "Weighted, unadjusted", "Weighted, adjusted"]]
    sec = []
    uoa, uou = ru[f"{comp}_adjusted"].set_index("level"), ru[f"{comp}_unadjusted"].set_index("level")
    blocks = [("Muslims vs non-Muslims: prevalence ratio (95% CI)", fmt_rr, (upu, upa, pu, pa)),
              ("Muslims vs non-Muslims: odds ratio (95% CI)", fmt_or, (uou, uoa, ou, oa)),
              ("Muslims vs Christians: prevalence ratio (95% CI)", fmt_rr, (uqu, uqa, qu, qa)),
              ("Muslims vs Christians: odds ratio (95% CI)", fmt_or, (uqou, uqo, qou, qo))]
    for title, fmt, tabs in blocks:
        sec.append(len(rows))
        rows.append([title, "", "", "", ""])
        for lev in levels:
            rows.append([f"&nbsp;&nbsp;&nbsp;{lt[lev]}"] + [fmt(t.loc[lev]) for t in tabs])
    story.append(KeepTogether([
        P("<b>Table A1.</b> Muslims vs non-Muslims and vs Christians at each level, with and without weights.", "cap"),
        table(rows, [1.85 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch], section_rows=sec)]))
    story.append(Spacer(1, 10))
    story.append(figure("figA2_distribution_unweighted",
                        "<b>Figure A2.</b> Unweighted distribution of antisemitism level and stereotype count, by "
                        "group."))

    # ------------------------------------------------------------------ appendix B
    story.append(P("Appendix B. Odds ratios and alternative comparisons", "h1"))
    vr = rw["vs_reference_adjusted"].set_index("level")
    story.append(P(
        f"Figure B1 gives odds ratios for the main comparison (at each level vs any other level). They follow the "
        f"prevalence ratios but are further from 1 wherever a level is common. Figure B2 shows two other "
        f"comparisons. In a multinomial model with None as the reference, the adjusted odds of being at a level "
        f"rather than at None rise from {vr.loc[L1, 'OR']:.1f} (Some) to {vr.loc[L4, 'OR']:.0f} (Very elevated) against "
        f"non-Muslims, and from {qvr.loc[L1, 'OR']:.1f} to {qvr.loc[L4, 'OR']:.0f} against Christians. These are "
        f"larger than the other measures because Muslims are both more likely to be at the higher level and less "
        f"likely to be at None. The 'at or above' models compare cumulative levels. Figures B3 and B4 repeat Figures "
        f"6 and 5 on the odds-ratio scale."))
    story.append(figure("figB1_odds_ratios",
                        "<b>Figure B1.</b> Odds ratios for being at each level vs any other level, Muslims vs "
                        "non-Muslims (blue) and vs Christians (green), weighted. Open: unadjusted. Filled: adjusted. "
                        "Lines: 95% CIs (linearization).", width=5.8 * inch))
    story.append(figure("figB2_alternative_comparisons",
                        "<b>Figure B2.</b> Alternative comparisons, weighted odds ratios, Muslims vs non-Muslims (blue) "
                        "and vs Christians (green). (a) Multinomial model: odds of each level rather than None. (b) "
                        "Binary models: odds of being at or above each level."))
    story.append(figure("figB3_confounding_odds_ratios",
                        "<b>Figure B3.</b> Muslim odds ratio vs non-Muslims (blue) and vs Christians (green) at each "
                        "level under different adjustment sets (compare Figure 6)."))
    story.append(figure("figB4_covariates_odds_ratios",
                        "<b>Figure B4.</b> All odds ratios from the adjusted, weighted logistic models (compare "
                        "Figure 5), with the Muslim vs Christian odds ratio in green. Lines: 95% CIs (linearization)."))

    # ------------------------------------------------------------------ appendix C
    story.append(P("Appendix C. Sensitivity analyses", "h1"))
    story.append(P(
        "Figure C1 repeats the adjusted analysis under alternative choices: no weights; the 21 general-sample "
        "Muslims kept with their original weights, excluded, or left in the non-Muslim group as in the delivered "
        "file (in the comparison with Christians, they are then among all others); Muslim weights scaled so Muslims "
        "are 1.1% of the weighted total (their approximate share of US adults); and marital status and religious "
        "attendance added as covariates. Other than the unweighted analysis, no specification moves a prevalence "
        f"ratio by more than {max_dev:.0f}% ({max_dev_c:.0f}% for Muslims vs Christians)."))
    story.append(figure("figC1_sensitivity",
                        "<b>Figure C1.</b> Adjusted Muslim prevalence ratios vs non-Muslims (blue) and vs Christians "
                        "(green) under alternative specifications. The first five panels are each level; the last is "
                        "Elevated or higher (6+). Dashed lines: main analysis. Each panel has its own scale. 95% CIs "
                        "from 200 bootstrap resamples."))
    fa = pd.read_csv(OUT / "tables" / "favadj_ratios.csv", keep_default_na=False, na_values=[""]).set_index(["model", "group", "measure", "level"])
    E6 = "Elevated or higher"
    fv = lambda m, g, ms, lev: fa.loc[(m, g, ms, lev), "est"]
    story.append(P(
        f"Figure C2 adds opinion of Jews (favorable, unfavorable, can't rate, don't recognize) to the five "
        f"demographics. The ratios from None to Elevated barely change. At Very elevated the Muslim vs "
        f"non-Muslim prevalence ratio falls from {fv('demo', 'vsN', 'PR', L4):.1f} to "
        f"{fv('fav', 'vsN', 'PR', L4):.1f} and the odds ratio from {fv('demo', 'vsN', 'OR', L4):.1f} to "
        f"{fv('fav', 'vsN', 'OR', L4):.1f} (vs Christians: {fv('demo', 'vsC', 'PR', L4):.1f} to "
        f"{fv('fav', 'vsC', 'PR', L4):.1f} and {fv('demo', 'vsC', 'OR', L4):.1f} to {fv('fav', 'vsC', 'OR', L4):.1f}). "
        f"For Elevated or higher (6+), the prevalence ratio falls slightly ({fv('demo', 'vsN', 'PR', E6):.1f} to "
        f"{fv('fav', 'vsN', 'PR', E6):.1f} vs non-Muslims; {fv('demo', 'vsC', 'PR', E6):.1f} to "
        f"{fv('fav', 'vsC', 'PR', E6):.1f} vs Christians) but the odds ratio rises ({fv('demo', 'vsN', 'OR', E6):.1f} to "
        f"{fv('fav', 'vsN', 'OR', E6):.1f}; {fv('demo', 'vsC', 'OR', E6):.1f} to {fv('fav', 'vsC', 'OR', E6):.1f}). "
        f"Adding a strong predictor of the outcome pushes odds ratios away from 1 even when it accounts for part of "
        f"a gap, so the prevalence ratios are the better guide to how much opinion of Jews explains. "
        f"An unfavorable opinion of Jews is more common among Muslims (9% vs 5% of Christians and 4% of all others, "
        f"weighted), and it accounts for part of the gap at Very elevated, but most of the gap remains. Opinion of Jews is closely tied to the outcome and may be a consequence of endorsing "
        f"stereotypes as much as a cause, so this model is a check, not a better estimate."))
    story.append(figure("figC2_opinion_of_jews",
                        "<b>Figure C2.</b> Muslim prevalence ratios (a) and odds ratios (b) vs non-Muslims (blue) and "
                        "vs Christians (green), adjusted for the five demographics (open) and also for opinion of "
                        "Jews (filled; reference: favorable). The last row, Elevated or higher (6+), is from models of being "
                        "at or above Elevated. Weighted. Lines: 95% CIs (a: 300 bootstrap resamples; "
                        "b: linearization)."))
    rows = [["Level", "Prevalence ratio, demographics", "Prevalence ratio, + opinion of Jews",
             "Odds ratio, demographics", "Odds ratio, + opinion of Jews"]]
    sec = []
    ft = fa.reset_index()
    cell = lambda m, g, ms, lev: fmt_or(ft[(ft.model == m) & (ft.group == g) & (ft.measure == ms) &
                                          (ft.level == lev)].iloc[0], "est", "lo", "hi")
    for g, title in (("vsN", "Muslims vs non-Muslims"), ("vsC", "Muslims vs Christians")):
        sec.append(len(rows))
        rows.append([title, "", "", "", ""])
        for lev, name in [(l, lt[l]) for l in levels] + [(E6, "Elevated or higher (6+)")]:
            rows.append([f"&nbsp;&nbsp;&nbsp;{name}"] + [cell(m, g, ms, lev) for ms in ("PR", "OR")
                                                         for m in ("demo", "fav")])
    story.append(Spacer(1, 10))
    story.append(KeepTogether([
        P("<b>Table C1.</b> The estimates in Figure C2: Muslim prevalence ratios and odds ratios (95% CI), adjusted "
          "for the five demographics and also for opinion of Jews. Weighted.", "cap"),
        table(rows, [1.85 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch], section_rows=sec)]))

    # sensitivity to the adjustment method, overlap, ordinal model, 'don't know' answers (run_sensitivity.py)
    import sens_text
    sblocks = sens_text.blocks()
    for i, blk in enumerate(sblocks):
        if blk[0] == "p":
            story.append(P(blk[1]))
        elif blk[0] == "cap":
            _, rows, sec, widths = sblocks[i + 1]
            rows = [[c.replace("   ", "&nbsp;&nbsp;&nbsp;", 1) if j == 0 else c for j, c in enumerate(r)] for r in rows]
            story.append(Spacer(1, 10))
            story.append(KeepTogether([P(blk[1], "cap"), table(rows, [x * inch for x in widths], section_rows=sec)]))
            story.append(Spacer(1, 6))

    # ------------------------------------------------------------------ appendix D (dataset as delivered)
    story.append(PageBreak())
    story.append(P("Appendix D. Descriptive statistics: dataset as delivered and by analysis group", "h1"))
    story.append(P(
        "Tables D1 and D2 use original sample membership and original weights. The 21 general-sample Muslims are in "
        "the general sample there. The combined weighted column mixes two samples that are each weighted to their "
        "own population, so it is not an estimate for any population. Q7_11ptScale is the file's stereotype count; "
        "Index6Plus is the file's 6+ indicator. Tables D3 and D4 show the same variables for the three analysis "
        "groups (Muslim, Christian, all others), with the 21 general-sample Muslims counted as Muslims and the "
        "analysis weights. In the religion rows, 'Other religion' is the Q68 answer 'Other'; the 'All others' group "
        "is everyone who is neither Muslim nor Christian, and its religion rows show who is in it."))
    MEAN_LAB = {"Q7_11ptScale": "Q7_11ptScale, mean (SD)", "Index6Plus (as delivered)": "Index6Plus, proportion (SD)",
                "as_index": "Stereotypes endorsed (0–11), mean (SD)",
                "Elevated+ (6+ stereotypes)": "Elevated or higher (6+), proportion (SD)",
                "Age": "Age in years, mean (SD)"}

    def desc_table(da, cols):
        """cols: [(column key in da, header)]"""
        rows = [[""] + sum([[h, "", ""] for _, h in cols], []), [""] + ["n", "%", "wt %"] * len(cols)]
        sec = []
        for var in dict.fromkeys(da.index.get_level_values(0)):
            sub = da.loc[var]
            if list(sub.index) == ["mean (SD)"]:
                r = sub.loc["mean (SD)"]
                rows.append([MEAN_LAB.get(var, var)] + sum([["", r[(g, "%")], r[(g, "wt %")]] for g, _ in cols], []))
                continue
            sec.append(len(rows))
            rows.append([var] + [""] * (3 * len(cols)))
            for lev in sub.index:
                r = sub.loc[lev]
                lab = "Other religion" if (var == "Religion (Q68)" and lev == "Other") else lev
                rows.append(["&nbsp;&nbsp;&nbsp;" + lab] + sum([[f"{int(r[(g, 'n')]):,}", f"{r[(g, '%')]:.1f}",
                                                                  f"{r[(g, 'wt %')]:.1f}"] for g, _ in cols], []))
        return table(rows, [1.6 * inch] + [0.42 * inch, 0.6 * inch, 0.6 * inch] * len(cols), header_rows=2,
                     section_rows=sec, spans=[((1 + 3 * k, 0), (3 + 3 * k, 0)) for k in range(len(cols))])

    na = R["n_asis"]
    groups = ["Combined", "General sample", "Muslim oversample"]
    story.append(P("<b>Table D1.</b> Characteristics and attitudes, dataset as delivered (original samples and "
                   "weights). n = unweighted count; % = unweighted column percentage; wt % = weighted column "
                   "percentage. Mean and proportion rows show the unweighted value under % and the weighted value "
                   "under wt %.", "cap"))
    story.append(desc_table(R["desc_asis"], [(g, f"{g} (n = {na[g]:,})") for g in groups]))
    story.append(Spacer(1, 10))
    ia = R["items_asis"]
    rows = [["Stereotype ('probably true')"] + groups]
    for lab in A.TF_ITEMS.values():
        r = ia.loc[(lab, "Probably true")]
        rows.append([lab] + [f"{r[(g, 'wt %')]:.1f}" for g in groups])
    story.append(KeepTogether([
        P("<b>Table D2.</b> Weighted % rating each statement 'probably true', dataset as delivered.", "cap"),
        table(rows, [3.0 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch])]))
    story.append(PageBreak())
    G3 = [("Muslim", "Muslim"), ("Christian", "Christian"), ("Neither", "All others")]
    story.append(P("<b>Table D3.</b> Characteristics and attitudes by analysis group (analysis weights, rescaled "
                   "within each of the three groups). All others = neither Muslim nor Christian; 'Other religion' is "
                   "one Q68 answer within that group. n = unweighted count; % = unweighted column percentage; "
                   "wt % = weighted column percentage. Mean and proportion rows show the unweighted value under % "
                   "and the weighted value under wt %.",
                   "cap"))
    story.append(desc_table(W["desc3_full"], [(g, f"{h} (n = {n3[g]:,})") for g, h in G3]))
    story.append(Spacer(1, 10))
    rows = [["Stereotype ('probably true')"] + [h for _, h in G3]]
    for lab in A.TF_ITEMS.values():
        rows.append([lab] + [f"{item.loc[lab, g]:.1f}" for g, _ in G3])
    story.append(KeepTogether([
        P("<b>Table D4.</b> Weighted % rating each statement 'probably true', by analysis group (the values in "
          "Figure 2).", "cap"),
        table(rows, [3.0 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch])]))

    B.render_docx(story, DOCX)
    print("Wrote", DOCX)


if __name__ == "__main__":
    main()
