"""
Word file with the three-group versions of the ADL_2017 write-up figures and one paragraph on the groups.

    ../.venv/bin/python run_three_groups.py
    ../.venv/bin/python build_three_doc.py   -> ../outputs/ADL_2017_three_groups_figures.docx
"""
from __future__ import annotations

import pickle

from build_report import render_docx
from run_all import OUT

FIG = OUT / "figures" / "three_groups"
DOCX = OUT / "ADL_2017_three_groups_figures.docx"
ADJ = "age group, sex, education, race/ethnicity and region"


def main():
    R = pickle.load(open(OUT / "three_results.pkl", "rb"))
    n, rel = R["n"], R["neither_religion"]
    order = ["None/atheist/agnostic", "DK/refused", "Other", "Jewish", "Buddhist", "Hindu"]
    names = {"None/atheist/agnostic": "no religion", "DK/refused": "don't know or refused", "Other": "other religion",
             "Jewish": "Jewish", "Buddhist": "Buddhist", "Hindu": "Hindu"}
    parts = ", ".join(f"{names[k]} {rel[k]:,}" for k in order if rel.get(k))
    f = lambda name: FIG / f"{name}.png"
    para = (f"The general-population sample is split by self-reported religion (Q68) into Christians (n = "
            f"{n['Christian']:,}) and respondents who are neither Muslim nor Christian (n = {n['Neither']:,}: {parts}). "
            f"Muslims (n = {n['Muslim']}) are defined as in the write-up, including the 21 general-sample respondents "
            "who identified as Muslim. Christians were not oversampled, so they keep the general-population weights; "
            "as before, weights are rescaled within each group to sum to its size. Each model includes all three "
            "groups, with indicators for Muslims and Christians, so both are compared with the 'neither' group, "
            f"adjusted for {ADJ}; adjusted percentages are standardized to the whole sample. Jewish respondents stay "
            "in the 'neither' group, as they were in the write-up's non-Muslim group. The second set of figures "
            "compares Muslims with Christians directly, using the same models with Christians as the reference. "
            "Muslims are blue, Christians teal and the 'neither' group orange throughout.")
    s = [
        ("p", "ADL 2017 write-up figures with Christians as a separate group", "title"),
        ("p", para, "body"),
        ("p", "Muslims and Christians compared with neither", "h1"),
        ("fig", f("fig1_distribution"), "<b>Figure 1.</b> Weighted distribution of antisemitism level (a) and of the "
                                        "0–11 stereotype count (b), by group. Error bars: 95% CI.", 6.7),
        ("fig", f("fig2_items"), "<b>Figure 2.</b> Weighted % rating each statement 'probably true', by group, sorted "
                                 "by the Muslim percentage.", 6.3),
        ("fig", f("fig3_prevalence_ratios"), "<b>Figure 3.</b> Muslims and Christians vs neither, at each level: (a) "
                                             "prevalence ratio, (b) difference in percentage points. Open: unadjusted. "
                                             f"Filled: adjusted for {ADJ}. Lines: 95% bootstrap CI.", 6.7),
        ("fig", f("fig4_adjusted_distribution"), "<b>Figure 4.</b> (a) Observed weighted % at each level. (b) Adjusted "
                                                 "%: predicted with every respondent assigned to each group in turn, "
                                                 "averaged over the weighted sample. Error bars: 95% CI.", 6.7),
        ("fig", f("fig5_covariates"), "<b>Figure 5.</b> Adjusted prevalence ratios for every term in the models (being "
                                      "at that level vs any other level). Group terms vs neither (colored) and Muslims "
                                      "vs Christians (open); each covariate level vs its reference. Lines: 95% "
                                      "bootstrap CI.", 6.7),
        ("fig", f("fig6_confounding"), "<b>Figure 6.</b> Muslim and Christian prevalence ratios (vs neither) at each "
                                       "level under different adjustment sets. '+ X only' adjusts for X alone; 'Full – "
                                       "X' for all but X. Open: unadjusted. Dashed: fully adjusted. Panels have their "
                                       "own scales.", 6.7),
        ("fig", f("figA1_weighted_vs_unweighted"), "<b>Figure A1.</b> Adjusted prevalence ratios vs neither, unweighted "
                                                   "(open) and weighted (filled).", 6.3),
        ("fig", f("figA2_distribution_unweighted"), "<b>Figure A2.</b> Unweighted distribution of antisemitism level "
                                                    "and stereotype count, by group.", 6.7),
        ("fig", f("figB1_odds_ratios"), "<b>Figure B1.</b> Odds ratios for being at each level vs any other level, "
                                        "Muslims and Christians vs neither, weighted. Lines: 95% CI (linearization).",
         6.3),
        ("fig", f("figB2_alternative_comparisons"), "<b>Figure B2.</b> Alternative comparisons, weighted odds ratios vs "
                                                    "neither: (a) multinomial model, each level rather than None; "
                                                    "(b) binary models, at or above each level.", 6.7),
        ("fig", f("figB3_confounding_odds_ratios"), "<b>Figure B3.</b> Muslim and Christian odds ratios (vs neither) "
                                                    "at each level under different adjustment sets (compare Figure 6).",
         6.7),
        ("fig", f("figB4_covariates_odds_ratios"), "<b>Figure B4.</b> All odds ratios from the adjusted, weighted "
                                                   "logistic models (compare Figure 5), including Muslims vs Christians "
                                                   "(open). Lines: 95% CI (linearization).",
         6.7),
        ("fig", f("figC1_sensitivity"), "<b>Figure C1.</b> Adjusted prevalence ratios vs neither under alternative "
                                        "specifications. The first five panels are the levels; the last is Elevated or "
                                        "higher (6+). Dashed: main analysis.", 6.7),
        ("pagebreak",),
        ("p", "Muslims compared with Christians", "h1"),
        ("fig", f("figM3_prevalence_ratios"), "<b>Figure M3.</b> Muslims vs Christians at each level: (a) prevalence "
                                              "ratio, (b) difference in percentage points. Open: unadjusted. Filled: "
                                              f"adjusted for {ADJ}. Lines: 95% bootstrap CI (compare Figure 3).", 6.7),
        ("fig", f("figM6_confounding"), "<b>Figure M6.</b> Muslim vs Christian prevalence ratio at each level under "
                                        "different adjustment sets. Open: unadjusted. Dashed: fully adjusted (compare "
                                        "Figure 6).", 6.7),
        ("fig", f("figMA1_weighted_vs_unweighted"), "<b>Figure MA1.</b> Adjusted prevalence ratios, Muslims vs "
                                                    "Christians, unweighted (open) and weighted (filled).", 6.3),
        ("fig", f("figMB1_odds_ratios"), "<b>Figure MB1.</b> Odds ratios for being at each level vs any other level, "
                                         "Muslims vs Christians, weighted. Lines: 95% CI (linearization).", 6.3),
        ("fig", f("figMB2_alternative_comparisons"), "<b>Figure MB2.</b> Alternative comparisons, weighted odds ratios, "
                                                     "Muslims vs Christians: (a) multinomial model, each level rather "
                                                     "than None; (b) binary models, at or above each level.", 6.7),
        ("fig", f("figMB3_confounding_odds_ratios"), "<b>Figure MB3.</b> Muslim vs Christian odds ratio at each level "
                                                     "under different adjustment sets.", 6.7),
        ("fig", f("figMC1_sensitivity"), "<b>Figure MC1.</b> Adjusted prevalence ratios, Muslims vs Christians, under "
                                         "alternative specifications. Dashed: main analysis.", 6.7),
    ]
    render_docx(s, DOCX)
    print("Wrote", DOCX)


if __name__ == "__main__":
    main()
