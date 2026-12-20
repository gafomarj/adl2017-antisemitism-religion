"""
Short summary doc: factors associated with the number of stereotypes endorsed, for Muslims, Christians and all others.

    ../.venv/bin/python run_stereo_factors.py
    ../.venv/bin/python build_stereo_doc.py   -> ../outputs/ADL_2017_stereotype_factors.docx
"""
from __future__ import annotations

import pandas as pd

from build_report import render_docx
from run_all import OUT

FIG = OUT / "figures" / "writeup3"
DOCX = OUT / "ADL_2017_stereotype_factors.docx"


def main():
    Tb = OUT / "tables"
    a = pd.read_csv(Tb / "stereo_factors_demographics.csv").set_index(["group", "factor", "level"])
    f = pd.read_csv(Tb / "stereo_factors_all.csv").set_index(["group", "factor", "level"])
    r2 = pd.read_csv(Tb / "stereo_factors_partial_r2.csv", index_col=0)
    v = lambda g, fac, lev, t=f: f"{t.loc[(g, fac, lev), 'diff']:+.1f}"
    full = {g: r2[f"R2 full {g}"].iloc[0] for g in ["Muslim", "Christian", "Neither"]}

    intro = ("For Muslims (n = 826), Christians (n = 2,552) and all others (neither Muslim nor Christian, n = 950; "
             "the 77 Jewish respondents are left out), we asked which answers go with endorsing more of the 11 "
             "stereotypes (0–11). For each answer, the figure shows how many more or fewer stereotypes those "
             "respondents endorse than everyone else in their group, adjusted for demographics (left) and for "
             "demographics and all other factors together (right).")
    bullets = [
        "<b>Views of Jews, Israel and the Holocaust matter most, in all three groups.</b> With everything adjusted, "
        f"calling the Holocaust a myth or exaggerated goes with {v('Muslim', 'Holocaust views', 'Myth or exaggerated')} "
        f"stereotypes for Muslims, {v('Christian', 'Holocaust views', 'Myth or exaggerated')} for Christians and "
        f"{v('Neither', 'Holocaust views', 'Myth or exaggerated')} for all others. An unfavorable opinion of Jews goes "
        f"with {v('Muslim', 'Opinion of Jews', 'Unfavorable')}, {v('Christian', 'Opinion of Jews', 'Unfavorable')} and "
        f"{v('Neither', 'Opinion of Jews', 'Unfavorable')}. Saying Israel's actions strongly shape one's view of Jews "
        f"goes with {v('Muslim', 'Israel shapes view of Jews', 'Major influence')}, "
        f"{v('Christian', 'Israel shapes view of Jews', 'Major influence')} and "
        f"{v('Neither', 'Israel shapes view of Jews', 'Major influence')}.",
        "<b>These links are mostly stronger among Muslims</b>, except an unfavorable view of Israel "
        f"({v('Muslim', 'Opinion of Israel', 'Unfavorable')} for Muslims, "
        f"{v('Christian', 'Opinion of Israel', 'Unfavorable')} for Christians).",
        "<b>Contact matters less:</b> never having met a Jewish person goes with about "
        f"{v('Christian', 'Contact with Jews', 'Never met one')} to {v('Neither', 'Contact with Jews', 'Never met one')} "
        "stereotypes. Religious attendance, main source of information and, for Muslims, ethnic origin, feeling the "
        "need to hide being Muslim and opinion of Trump show little or nothing once everything is adjusted.",
        "<b>Demographics are weaker and differ by group.</b> Older Muslims endorse more stereotypes (65+: "
        f"{v('Muslim', 'Age group', '65+', a)} adjusted for demographics, {v('Muslim', 'Age group', '65+')} fully "
        "adjusted). Black Muslims endorse fewer, but Black Christians and others more. Less schooling goes with more "
        "stereotypes among Christians, and men endorse slightly more in every group.",
        f"<b>Together these factors explain {100 * full['Muslim']:.0f}% of the variation for Muslims, "
        f"{100 * full['Christian']:.0f}% for Christians and {100 * full['Neither']:.0f}% for all others</b>; the five "
        "demographics on their own add only 3–4%. These are cross-sectional associations: several factors (opinion "
        "of Jews, Holocaust views) may be consequences of holding stereotypes as much as causes.",
    ]
    cap = ("<b>Figure 1.</b> Adjusted difference in the mean number of stereotypes endorsed (0–11) between "
           "respondents at each answer and everyone else in their group (one-vs-rest): Muslims blue, Christians "
           "green, all others orange. (a) Views of Jews, Israel and religion; (b) demographics and three questions "
           "asked of the Muslim oversample only. Left: adjusted for age group, sex, education, race/ethnicity and "
           "region (for a demographic, the other four). Right: also adjusted for every other factor shown. Weighted "
           "linear regression; lines are 95% confidence intervals (linearized, strata = original samples); arrows "
           "mark intervals that extend past the axis. Within (a) and (b), factors are ordered by how much of the "
           "variation they explain.")
    s = [("p", "What goes with endorsing more antisemitic stereotypes? Muslims, Christians and all others", "title"),
         ("p", "ADL 2017 US survey", "sub"),
         ("p", intro, "body")]
    s += [("bullet", b) for b in bullets]
    s += [("pagebreak",),
          ("fig", FIG / "stereo_all_factors_a.png", "<b>Figure 1a.</b> Views of Jews, Israel and religion "
                                                     "(caption under Figure 1b).", 6.5),
          ("pagebreak",),
          ("fig", FIG / "stereo_all_factors_b.png", cap, 6.0)]
    render_docx(s, DOCX)
    print("Wrote", DOCX)


if __name__ == "__main__":
    main()
