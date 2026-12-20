"""
Favorability write-up: figures and an editable Word file (uploaded to Drive as a Google Doc).

    cd code
    ../.venv/bin/python run_fav_doc.py      # analyses -> ../outputs/fav_doc_results.pkl
    ../.venv/bin/python build_fav_doc.py    # -> ../outputs/ADL_2017_Muslim_favorability_toward_Jews.docx

Figures go to ../outputs/figures/favdoc/.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import adl_core as A
import adl_fav as F
import adl_plots as P
from build_report import render_docx

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = OUT / "figures" / "favdoc"
DOCX = OUT / "ADL_2017_Muslim_favorability_toward_Jews.docx"

KEY = ["Other religions rated favorably", "Stereotype level", "Opinion of Israel", "Israel shapes view of Jews",
       "Contact with Jews", "Holocaust views"]
TITLES = {"Other religions rated favorably": "Christians, Hindus, Buddhists rated favorably",
          "Stereotype level": "Stereotypes endorsed",
          "Israel shapes view of Jews": "Israel's actions influence view of Jews",
          "Opinion of Israel": "Opinion of Israel", "Contact with Jews": "Contact with Jewish people",
          "Holocaust views": "Views on the Holocaust"}
STEREO = {"None": "None (0)", "Some": "Some (1-2)", "Moderate": "Moderate (3-5)", "Elevated": "Elevated (6-8)",
          "Very elevated": "Very elevated (9-11)"}


def relabel(df):
    """Add the count ranges to the stereotype levels only."""
    df = df.copy()
    m = df["factor"] == "Stereotype level"
    df.loc[m, "level"] = df.loc[m, "level"].replace(STEREO)
    return df


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def pr(r, est="PR", lo="lo", hi="hi"):
    return f"{r[est]:.2f} ({r[lo]:.2f}-{r[hi]:.2f})".replace("-", "–")


def both(mus, non, key="factor"):
    """Stack Muslim and non-Muslim rows with a group column."""
    return pd.concat([mus.assign(group="Muslim"), non.assign(group="Non-Muslim")], ignore_index=True)


def two_col(m_split, n_split, factors, titles=None):
    """Split tables for a two-column figure: Muslims left, non-Muslims right."""
    titles = titles or {}
    rows, panels, t = [], [], {}
    for f in factors:
        for d, g in [(m_split, "M"), (n_split, "N")]:
            x = d[d.factor == f].copy()
            x["factor"] = f"{f}|{g}"
            rows.append(x)
            panels.append(f"{f}|{g}")
            t[f"{f}|{g}"] = titles.get(f, f) if g == "M" else ""
    return relabel_any(pd.concat(rows)), panels, t


def relabel_any(df):
    df = df.copy()
    m = df["factor"].str.startswith("Stereotype level")
    df.loc[m, "level"] = df.loc[m, "level"].replace(STEREO)
    return df


def figures(R):
    P.set_style(1.0)
    C = R["compare"]
    f = {}
    f["rel"] = save(P.fig_religion_pair(C["religions"]), "D1_religions")
    cm, cn = R["coding_by_count"], C["coding_by_count"]
    gm = cm[cm["count of"] == "rated favorably"].sort_values("k")
    gn = cn[cn["count of"] == "rated favorably"].sort_values("k")
    rel = C["religions"].set_index(["group", "religion"])
    om, on = rel.loc[("Muslim", "Jews"), "Favorable"], rel.loc[("Non-Muslim", "Jews"), "Favorable"]
    f["other"] = save(P.fig_fav_bars([str(k) for k in gm["k"]], gm["fav_jews"], gm["n"], om,
                                     "Number of Christians, Hindus and Buddhists rated favorably",
                                     pct2=gn["fav_jews"], n2=gn["n"], overall2=on, size=(6.6, 2.9)),
                      "D2_other_religions")
    sm = R["split"].set_index(["factor", "level"])
    sn = C["split"][C["split"].group == "Non-Muslim"].set_index(["factor", "level"])
    lv = ["None", "Some", "Moderate", "Elevated", "Very elevated"]
    st = "Stereotype level"
    f["stereo"] = save(P.fig_fav_bars([STEREO[l] for l in lv], [sm.loc[(st, l), "Favorable"] for l in lv],
                                      [sm.loc[(st, l), "n"] for l in lv], om, "Antisemitic stereotypes endorsed (of 11)",
                                      pct2=[sn.loc[(st, l), "Favorable"] for l in lv], overall2=on,
                                      n2=[int(sn.loc[(st, l), "n"]) for l in lv], size=(6.8, 2.9)), "D3_stereotypes")
    items = pd.concat([R["item_alone"].assign(group="Muslim"), C["item_alone"].assign(group="Non-Muslim")])
    f["items"] = save(P.fig_items_three_panel(items, R["item_true_fav"], R["item_answers"], F.ITEM_WORDING,
                                              {"Muslim": om, "Non-Muslim": on}), "D4_statements")
    # Figure 5: every factor; left adjusted for demographics only, right for everything
    only_m = ["Ethnic origin", "Felt need to hide being Muslim", "Opinion of Trump"]
    left = relabel(both(R["ovr_demo"], C["ovr_demo"]))
    right = relabel(pd.concat([C["ovr"], R["ovr_all"][R["ovr_all"].factor.isin(only_m)].assign(group="Muslim")]))
    order5 = KEY + ["Religious attendance", "Main source on Jews"] + only_m
    t5 = dict(TITLES, **{"Religious attendance": "Religious attendance", "Main source on Jews": "Main source on Jews",
                         "Ethnic origin": "Ethnic origin (Muslims only)",
                         "Felt need to hide being Muslim": "Felt need to hide being Muslim (Muslims only)",
                         "Opinion of Trump": "Opinion of Trump (Muslims only)"})
    f["forest"] = save(P.fig_ovr_panels([(left, "Adjusted for demographics"),
                                         (right, "Adjusted for demographics and all other factors")],
                                        order5, t5, width=6.2, row_h=0.14), "D5_all_factors")

    # appendix
    ms = R["split"]
    ns = C["split"][C["split"].group == "Non-Muslim"]
    sp, panels, t = two_col(ms, ns, ["Other religions rated favorably", "Stereotype level",
                                     "Israel shapes view of Jews", "Contact with Jews"], TITLES)
    f["a2"] = save(P.fig_fav_split(sp, panels, t, ncols=2, width=7.6, row_h=0.27,
                                   col_headers=["Muslims", "Non-Muslims"]), "A2_split")
    order = sorted(R["item_endorse"], key=R["item_endorse"].get, reverse=True)
    names = {"Probably true": "True", "Probably false": "False", "Don't know": "Don't know"}
    for key, part in [("a3a", order[:6]), ("a3b", order[6:])]:
        sp, panels, t = two_col(R["item_split"], C["item_split"], part)
        f[key] = save(P.fig_fav_split(sp, panels, t, ncols=2, width=7.6, row_h=0.22, level_names=names,
                                      col_headers=["Muslims", "Non-Muslims"]), f"A3{key[-1]}_items")
    return f


def story(R, f):
    C = R["compare"]
    rel = C["religions"].set_index(["group", "religion"])
    sm = R["split"].set_index(["factor", "level"])
    sn = C["split"][C["split"].group == "Non-Muslim"].set_index(["factor", "level"])
    cf = R["coding_by_count"]
    cfm = cf[cf["count of"] == "rated favorably"].set_index("k")
    cu = cf[cf["count of"] == "rated unfavorably"].set_index("k")
    cfn = C["coding_by_count"][C["coding_by_count"]["count of"] == "rated favorably"].set_index("k")
    co, con = R["coding"], C["coding"]
    oc = C["ovr"].set_index(["group", "factor", "level"])
    od = R["ovr_demo"].set_index(["factor", "level"])
    odn = C["ovr_demo"].set_index(["factor", "level"])
    ia, il = R["item_all"], R["item_alone"]
    tests = C["tests"].set_index("factor")
    eq, eqn = R["item_equal"], C["item_equal"]
    ina, inl = C["item_all"].set_index("factor"), C["item_alone"].set_index("factor")
    isn = C["item_split"][C["item_split"].level == "Probably true"].set_index("factor")
    dc, ho, lo_ = ("Don't care about anyone but their own kind", "Still talk too much about the Holocaust",
                   "More loyal to Israel than to this country")
    oth, st, isr = "Other religions rated favorably", "Stereotype level", "Opinion of Israel"
    M, N = "Muslim", "Non-Muslim"
    fav = lambda g, r: rel.loc[(g, r), "Favorable"]
    stm = lambda l: sm.loc[(st, l), "Favorable"]
    stn = lambda l: sn.loc[(st, l), "Favorable"]

    def ovr_line(fac, lev, label):
        a, d = oc.loc[(M, fac, lev)], od.loc[(fac, lev)]
        return (f"{label}: {d['pct_obs']:.0f}% favorable vs {d['pct_rest_obs']:.0f}% of other Muslims; adjusted "
                f"ratio {pr(d)} for demographics, {pr(a)} with the other factors.")

    nice = dict(TITLES, **{"Religious attendance": "Religious attendance",
                           "Main source on Jews": "Main source of information on Jews"})
    sim = lambda fac, lev, g: (oc.loc[(g, fac, lev)])
    s = [
        ("p", "Favorability toward Jews among US Muslims", "title"),
        ("p", f"ADL 2017 US survey: {R['n']} Muslim and {C['n_nonmuslim']:,} non-Muslim respondents (Jewish "
              "respondents excluded). Weighted estimates. Muslims in blue, non-Muslims in orange.", "sub"),
        ("p", "Summary", "h1"),
        ("bullet", f"{fav(M, 'Jews'):.0f}% of Muslims view Jews favorably, about the same as Hindus "
                   f"({fav(M, 'Hindus'):.0f}%) and Buddhists ({fav(M, 'Buddhists'):.0f}%). {fav(N, 'Jews'):.0f}% of "
                   "non-Muslims do."),
        ("bullet", f"The strongest predictor, in both groups, is how people view other religious groups: "
                   f"{cfm.loc[3, 'fav_jews']:.0f}% of Muslims who are favorable toward Christians, Hindus and Buddhists "
                   f"are favorable toward Jews, against {cfm.loc[0, 'fav_jews']:.0f}% of those favorable toward none of "
                   "them."),
        ("bullet", "Favorability toward Jews falls among those endorsing 6 or more of 11 antisemitic stereotypes."),
        ("bullet", "Views of Israel, contact with Jews and Holocaust views matter little once these two factors are "
                   "taken into account. The exception: non-Muslims who view Israel unfavorably are less often "
                   "favorable toward Jews."),

        ("p", "How Muslims rate religious groups", "h1"),
        ("fig", f["rel"], "<b>Figure 1.</b> % with a favorable opinion of each group, with 95% CI.", 6.3),
        ("p", f"Muslims rate Jews ({fav(M, 'Jews'):.0f}%) about the same as Hindus and Buddhists, and below "
              f"Christians ({fav(M, 'Christians'):.0f}%) and Muslims ({fav(M, 'Muslims'):.0f}%). Non-Muslims rate Jews "
              f"higher ({fav(N, 'Jews'):.0f}%) and Muslims, Hindus and Buddhists lower "
              f"({min(fav(N, g) for g in ['Muslims', 'Hindus', 'Buddhists']):.0f}–"
              f"{max(fav(N, g) for g in ['Muslims', 'Hindus', 'Buddhists']):.0f}%).", "body"),

        ("p", "What goes with favorability toward Jews", "h1"),
        ("p", "Opinions of other religious groups", "h2"),
        ("fig", f["other"], "<b>Figure 2.</b> % favorable toward Jews by how many other religious groups (Christians, "
                            "Hindus, Buddhists) are rated favorably. n: Muslims; non-Muslims.", 6.3),
        ("p", f"Favorability toward Jews rises with each additional group rated favorably: from "
              f"{cfm.loc[0, 'fav_jews']:.0f}% to {cfm.loc[3, 'fav_jews']:.0f}% among Muslims and from "
              f"{cfn.loc[0, 'fav_jews']:.0f}% to {cfn.loc[3, 'fav_jews']:.0f}% among non-Muslims. Most people who are "
              "not favorable toward Jews are not favorable toward other religious groups either: they dislike several "
              "groups or decline to rate them.", "body"),
        ("p", "<b>Coding.</b> We count how many of the three groups are rated favorably. This fits as well as more "
              "detailed codings and better than simpler ones (Table A1).", "body"),

        ("p", "Antisemitic stereotypes", "h2"),
        ("fig", f["stereo"], "<b>Figure 3.</b> % favorable toward Jews by number of 11 antisemitic statements rated "
                             "'probably true'. n: Muslims; non-Muslims.", 6.4),
        ("p", f"In both groups, favorability toward Jews falls at 6 or more stereotypes (at 9 or more: "
              f"{stm('Very elevated'):.0f}% of Muslims and {stn('Very elevated'):.0f}% of non-Muslims are favorable).", "body"),
        ("fig", f["items"], "<b>Figure 4.</b> The 11 antisemitic statements (Q8: 'probably true', 'probably false' or "
                            "volunteered 'don't know'), ordered by the % favorable toward Jews among Muslims who answer "
                            "'probably true'. Bars under each statement: answers of Muslims (top) and non-Muslims "
                            "(bottom); colored = probably true. Middle: % favorable toward Jews among those answering "
                            "'probably true' divided by % favorable among those giving any other answer, each statement "
                            "on its own, adjusted for age group, sex, education, race/ethnicity and region. Right: % "
                            "favorable toward Jews among those answering "
                            "'probably true'; dashed lines: all respondents. Lines: 95% CI.", 6.7),
        ("p", f"Agreeing with any one statement goes with lower favorability toward Jews (Figure 4). Among Muslims, "
              f"no statement stands out once all 11 are considered together (test that all have the same effect, "
              f"p = {eq[2]:.2f}): the number endorsed is what matters. Among non-Muslims the statements differ "
              f"(p = {eqn[2]:.2f}): \u2018{F.ITEM_WORDING[dc]}\u2019 and \u2018{F.ITEM_WORDING[ho]}\u2019 remain "
              f"associated with the others taken into account, while \u2018{F.ITEM_WORDING[lo_]}\u2019 is only weakly "
              "related even on its own.", "body"),

        ("p", "Israel, contact and other factors", "h2"),
        ("p", f"On their own, these factors go with favorability. Among Muslims, "
              f"{od.loc[(isr, 'Favorable'), 'pct_obs']:.0f}% of those favorable toward Israel are favorable toward "
              f"Jews, against {od.loc[(isr, 'Favorable'), 'pct_rest_obs']:.0f}% of other Muslims; the gaps are similar "
              f"for those who interact with Jews often ({od.loc[('Contact with Jews', 'Often'), 'pct_obs']:.0f}% vs "
              f"{od.loc[('Contact with Jews', 'Often'), 'pct_rest_obs']:.0f}%) and who accept the Holocaust as "
              f"described ({od.loc[('Holocaust views', 'Happened, numbers accurate'), 'pct_obs']:.0f}% vs "
              f"{od.loc[('Holocaust views', 'Happened, numbers accurate'), 'pct_rest_obs']:.0f}%). These gaps mostly "
              "disappear once views of other religions and stereotypes are taken into account (Figure 5, left vs right). The "
              f"exception is Israel among non-Muslims: {sn.loc[(isr, 'Unfavorable'), 'Favorable']:.0f}% of those "
              f"unfavorable toward Israel are favorable toward Jews, against {sn.loc[(isr, 'Favorable'), 'Favorable']:.0f}% "
              "of those favorable toward Israel, and the gap remains after adjustment. Religious attendance, main "
              "source of information about Jews and ethnic origin show no association (Figure 5).", "body"),

        ("p", "All factors together", "h2"),
        ("fig", f["forest"], "<b>Figure 5.</b> Each category vs all other categories of the same factor. Left: "
                             "adjusted for age group, sex, education, race/ethnicity and region. Right: also adjusted for all other factors asked of both groups "
                             "(factors asked only of Muslims: for all factors). Above 1: more often favorable toward "
                             "Jews. Lines: 95% CI; arrows: CI extends past the axis.", 6.7),
        ("p", f"With everything held constant, two factors still matter in both groups: views of other religions "
              f"(Muslims favorable toward all three: {sim(oth, 'All three', M)['PR']:.2f}, 95% CI "
              f"{sim(oth, 'All three', M)['lo']:.2f}–{sim(oth, 'All three', M)['hi']:.2f}; toward none: "
              f"{sim(oth, 'None', M)['PR']:.2f}, {sim(oth, 'None', M)['lo']:.2f}–{sim(oth, 'None', M)['hi']:.2f}) "
              f"and the Very elevated stereotype level (Muslims {sim(st, 'Very elevated', M)['PR']:.2f}, "
              f"{sim(st, 'Very elevated', M)['lo']:.2f}–{sim(st, 'Very elevated', M)['hi']:.2f}). Israel, contact and "
              "Holocaust views are close to 1, except opinion of Israel among non-Muslims.", "body"),

        ("p", "Methods", "h1"),
        ("p", "Outcome: favorable toward Jews (Q7A) vs any other answer. Muslims and non-Muslims were analyzed "
              "separately with survey weights. Each category is compared with all other categories of its factor. "
              "Prevalence ratios come from weighted logistic regressions (marginal standardization), adjusted for "
              "age, sex, education, race/ethnicity and region, and in Figure 5 also for the other factors. 95% CIs "
              "from 200 bootstrap resamples. Table A2 tests whether each association differs between groups.", "body"),
        ("p", "Limitations: the data are cross-sectional, so these are associations, not causes. Ratings of other "
              "religions come from the same question as the outcome, so a general tendency to rate groups favorably, "
              "or not to rate them, is part of that association.", "body"),

        ("pagebreak",),
        ("p", "Appendix", "h1"),
        ("p", "Table A1. Codings of opinions of Christians, Hindus and Buddhists", "h2"),
        ("table", [["Coding", "Parameters", "Pseudo-R², Muslims", "Pseudo-R², non-Muslims"]] +
         [[r["Coding"], str(r["parameters"]), f"{r['pseudo_R2']:.3f}", f"{rn['pseudo_R2']:.3f}"]
          for (_, r), (_, rn) in zip(co.iterrows(), con.iterrows())], 1, (), (), [3.6, 0.9, 1.1, 1.2]),
        ("p", "Variation in favorability toward Jews explained (weighted pseudo-R²), each model with "
              "demographics.", "cap"),
        ("p", "Table A2. Does each association differ between Muslims and non-Muslims?", "h2"),
        ("table", [["Factor", "Pseudo-R², Muslims", "Pseudo-R², non-Muslims", "p, difference"]] +
         [[nice[k], f"{r['r2_alone_muslim']:.3f}", f"{r['r2_alone_nonmuslim']:.3f}", A.fmt_p(r["p_difference"])]
          for k, r in tests.iterrows()], 1, (), (), [3.0, 1.2, 1.3, 1.0]),
        ("p", "Pseudo-R²: variation explained by the factor alone. p: test that the association differs "
              "between Muslims and non-Muslims.", "cap"),
        ("fig", f["a2"], "<b>Figure A1.</b> Weighted % favorable, giving no rating, or unfavorable toward Jews, by key "
                         "factors. Unlabeled segments are under 7%.", 6.5),
        ("fig", f["a3a"], "<b>Figure A2a.</b> Opinion of Jews by answer to each antisemitic statement (most endorsed "
                          "by Muslims first).", 6.5),
        ("fig", f["a3b"], "<b>Figure A2b.</b> As A2a, less endorsed statements.", 6.5),
    ]
    return s


def main():
    R = pickle.load(open(OUT / "fav_doc_results.pkl", "rb"))
    f = figures(R)
    render_docx(story(R, f), DOCX)
    print("Wrote", DOCX)


if __name__ == "__main__":
    main()
