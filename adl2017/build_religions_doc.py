"""
Doc with the descriptive and prevalence-ratio figures by religion.

    ../.venv/bin/python run_religions.py
    ../.venv/bin/python build_religions_doc.py   -> ../outputs/ADL_2017_by_religion.docx
"""
from __future__ import annotations

import pandas as pd

from build_report import render_docx
from run_all import OUT

FIG = OUT / "figures" / "religions"
DOCX = OUT / "ADL_2017_by_religion.docx"
ADJ = "age group, sex, education, race/ethnicity and region"


def main():
    T = OUT / "tables"
    rd = lambda f: pd.read_csv(T / f, keep_default_na=False, na_values=[""])
    n = pd.read_csv(T / "religions_n.csv", index_col=0).iloc[:, 0].to_dict()
    ovr = rd("religions_pr_one_vs_rest.csv")
    com = rd("religions_pr_vs_christians.csv")
    o = ovr[ovr.variant == "adj"].set_index(["group", "level"])
    c = com[com.variant == "adj"].set_index(["group", "level"])
    pr = lambda t, g, l: f"PR {t.loc[(g, l), 'RR']:.2f}, 95% CI {t.loc[(g, l), 'RR_lo']:.2f}–{t.loc[(g, l), 'RR_hi']:.2f}"
    pct = lambda t, g, l, k="pct": f"{t.loc[(g, l), k]:.0f}%"

    intro = (
        "These figures repeat the write-up's descriptive and prevalence-ratio figures with each religion shown "
        f"separately. Muslims (n = {n['Muslim']}) are defined as in the write-up. Everyone else comes from the "
        "general-population sample, grouped by their answer to the religion question (Q68): Christian "
        f"(n = {n['Christian']:,}), Jewish ({n['Jewish']}), no religion (none/atheist/agnostic, "
        f"{n['None/atheist/agnostic']}), other religion ({n['Other']}) and don't know/refused ({n['DK/refused']}). "
        f"Buddhist ({n['Buddhist']}) and Hindu ({n['Hindu']}) respondents have a weight of zero in the delivered "
        "data, so they appear only in the unweighted Figure A1. Adjusted estimates use the same five demographics "
        f"({ADJ}), weights and bootstrap (300 replicates) as the write-up.")
    compare = (
        "<b>Two ways to compare.</b> 'Each religion vs everyone else' (Figures 3 and 4) extends the write-up's "
        "Muslims vs non-Muslims to every group: Christians vs non-Christians, Jews vs non-Jews, and so on. The "
        "Muslim estimates are exactly the write-up's. For the other religions, 'everyone else' is the rest of the "
        "general-population sample, so it stands for all other US adults, with Muslims at their population share. "
        "These comparisons answer whether a group differs from the rest of the country. Each group has a "
        "different comparison group, though. Non-Christians are mostly people with no religion, while everyone "
        "else in every other comparison is about 70% Christian. So the ratios are not directly comparable across "
        "groups. Figure 6 therefore also compares every group with one common reference, Christians, in a "
        "single model. Figure 5 shows each group's adjusted distribution from the same model, with all groups "
        "standardized to the same population.")
    bullets = [
        "<b>Muslims stand out in every comparison.</b> Adjusted, Muslims are about ten times as likely as "
        f"everyone else to be at the Very elevated level ({pr(o, 'Muslim', 'Very elevated')}), and similarly compared with "
        f"Christians ({pr(c, 'Muslim', 'Very elevated')}).",
        "<b>Christians are close to the rest of the country.</b> Compared with non-Christians they are somewhat "
        f"less often at None ({pr(o, 'Christian', 'None')}) and more often at Some "
        f"({pr(o, 'Christian', 'Some')}), but they are not more often at Very elevated "
        f"({pr(o, 'Christian', 'Very elevated')}).",
        f"<b>Jews and people with no religion endorse the fewest stereotypes.</b> Adjusted, {pct(c, 'Jewish', 'None')} "
        f"of Jews and {pct(c, 'None/atheist/agnostic', 'None')} of those with no religion are at None, against "
        f"{pct(c, 'Christian', 'None')} of Christians and {pct(c, 'Muslim', 'None')} of Muslims (Figure 5). No Jewish respondent is at Elevated or Very elevated. People with "
        "no religion are less than half as likely as everyone else to be at Elevated "
        f"({pr(o, 'None/atheist/agnostic', 'Elevated')}).",
        "<b>Other religion and don't know/refused sit near the middle, with wide intervals.</b> The other-religion "
        f"group may be more often at Moderate ({pr(o, 'Other', 'Moderate')}) and Elevated "
        f"({pr(o, 'Other', 'Elevated')}), but both intervals include 1. With 77–168 respondents, these groups and Jews have wide intervals, "
        "especially at the higher levels.",
    ]
    f = lambda name: FIG / f"{name}.png"
    s = [("p", "ADL 2017: antisemitism level by religion", "title"),
         ("p", "Descriptive and prevalence-ratio figures with every religion shown separately", "sub"),
         ("p", intro, "body"), ("p", compare, "body")]
    s += [("bullet", b) for b in bullets]
    s += [
        ("pagebreak",),
        ("p", "Descriptive figures", "h1"),
        ("fig", f("figR1_distribution"), "<b>Figure 1.</b> (a) Weighted % of each group at each antisemitism "
                                         "level (number of the 11 stereotypes rated 'probably true'); segments "
                                         "under 5% are not labelled. (b) Weighted mean number of stereotypes, "
                                         "with 95% CI.", 6.7),
        ("fig", f("figR2_items"), "<b>Figure 2.</b> Weighted % rating each statement 'probably true', by group. "
                                  "Statements are sorted by the Muslim percentage.", 6.5),
        ("pagebreak",),
        ("p", "Each religion vs everyone else", "h1"),
        ("fig", f("figR3_pr_one_vs_rest"), "<b>Figure 3.</b> Prevalence ratio for being at each level, each group "
                                           "vs everyone else. For Muslims, everyone else is non-Muslims, as in the "
                                           "write-up; for the other groups, it is the rest of the general-"
                                           f"population sample. Open: unadjusted. Filled: adjusted for {ADJ}. "
                                           "Lines: 95% bootstrap CI; arrows mark intervals that extend past the "
                                           "axis. No Jewish respondent is at Elevated or Very elevated, so no ratio can "
                                           "be estimated there.", 6.7),
        ("fig", f("figR4_rd_one_vs_rest"), "<b>Figure 4.</b> The same comparisons as differences in percentage "
                                           "points (group % minus everyone else's %).", 6.7),
        ("pagebreak",),
        ("p", "All religions on a common footing", "h1"),
        ("fig", f("figR5_adjusted_distribution"), "<b>Figure 5.</b> Weighted % at each level, observed (open) and "
                                                  f"adjusted for {ADJ} (filled). Adjusted values come from one model "
                                                  "per level with all six groups; every respondent is assigned to "
                                                  "each group in turn and the predictions are averaged over the "
                                                  "whole weighted sample, so all groups share one demographic "
                                                  "profile. Lines: 95% CI (observed: linearization; adjusted: "
                                                  "bootstrap).", 6.7),
        ("fig", f("figR6_pr_vs_christians"), "<b>Figure 6.</b> Prevalence ratio for being at each level, each group "
                                             "vs Christians, from the same models as Figure 5. Open: unadjusted. "
                                             "Filled: adjusted. Lines: 95% bootstrap CI.", 6.7),
        ("pagebreak",),
        ("p", "Appendix", "h1"),
        ("fig", f("figRA_distribution_unweighted"), "<b>Figure A1.</b> Unweighted distribution of antisemitism "
                                                    "level (a) and mean number of stereotypes (b), including "
                                                    "Buddhist and Hindu respondents, who have zero weight in the "
                                                    "data. With n = 27 and n = 3, these two groups are shown for "
                                                    "completeness only.", 6.7),
    ]
    render_docx(s, DOCX)
    print("Wrote", DOCX)


if __name__ == "__main__":
    main()
