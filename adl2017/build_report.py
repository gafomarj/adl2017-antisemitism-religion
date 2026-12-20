"""
Build the write-up from ../outputs/results.pkl and ../outputs/figures, as a PDF and as an
editable Word file (.docx; upload it to Google Drive to get a Google Doc).

    ../.venv/bin/python build_report.py          # PDF and .docx
    ../.venv/bin/python build_report.py pdf      # PDF only

The same content functions feed both renderers: in .docx mode the helpers P(), bullets(),
figure(), table(), Spacer(), PageBreak() and KeepTogether() return plain blocks that
render_docx() turns into Word paragraphs, pictures and tables.
"""
from __future__ import annotations

import pickle
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

import adl_core as A

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = OUT / "figures"

# --- fonts: Arial if available (full Unicode), else built-in Helvetica --------
FONT, FONT_B, FONT_I = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
for base in ["/System/Library/Fonts/Supplemental", "/Library/Fonts", "/usr/share/fonts/truetype/msttcorefonts"]:
    p = Path(base)
    if (p / "Arial.ttf").exists() and (p / "Arial Bold.ttf").exists():
        pdfmetrics.registerFont(TTFont("Arial", str(p / "Arial.ttf")))
        pdfmetrics.registerFont(TTFont("Arial-Bold", str(p / "Arial Bold.ttf")))
        pdfmetrics.registerFont(TTFont("Arial-Italic", str(p / "Arial Italic.ttf")))
        from reportlab.lib.fonts import addMapping
        addMapping("Arial", 0, 0, "Arial"); addMapping("Arial", 1, 0, "Arial-Bold")
        addMapping("Arial", 0, 1, "Arial-Italic"); addMapping("Arial", 1, 1, "Arial-Bold")
        FONT, FONT_B, FONT_I = "Arial", "Arial-Bold", "Arial-Italic"
        break

INK = colors.HexColor("#191919")
INK2 = colors.HexColor("#555555")
RULE = colors.HexColor("#c8c8c8")
BAND = colors.HexColor("#f3f3f3")

S = {
    "title": ParagraphStyle("title", fontName=FONT_B, fontSize=17, leading=21, textColor=INK, spaceAfter=4),
    "sub": ParagraphStyle("sub", fontName=FONT, fontSize=9.5, leading=13, textColor=INK2, spaceAfter=14),
    "h1": ParagraphStyle("h1", fontName=FONT_B, fontSize=12.5, leading=16, textColor=INK, spaceBefore=12,
                         spaceAfter=5),
    "h2": ParagraphStyle("h2", fontName=FONT_B, fontSize=10.5, leading=14, textColor=INK, spaceBefore=8,
                         spaceAfter=3),
    "body": ParagraphStyle("body", fontName=FONT, fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=6,
                           alignment=TA_LEFT),
    "bullet": ParagraphStyle("bullet", fontName=FONT, fontSize=9.6, leading=13.6, textColor=INK, leftIndent=12,
                             bulletIndent=2, spaceAfter=3),
    "cap": ParagraphStyle("cap", fontName=FONT, fontSize=8.4, leading=11.2, textColor=INK2, spaceBefore=3,
                          spaceAfter=12),
    "cell": ParagraphStyle("cell", fontName=FONT, fontSize=7.8, leading=9.6, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName=FONT_B, fontSize=7.8, leading=9.6, textColor=INK),
}


TARGET = "pdf"   # set by main(); "pdf" -> reportlab flowables, "docx" -> plain blocks
_RL_Spacer, _RL_PageBreak, _RL_KeepTogether = Spacer, PageBreak, KeepTogether


def Spacer(*a):  # noqa: N802
    return _RL_Spacer(*a) if TARGET == "pdf" else None


def PageBreak():  # noqa: N802
    return _RL_PageBreak() if TARGET == "pdf" else ("pagebreak",)


def KeepTogether(items):  # noqa: N802
    return _RL_KeepTogether(items) if TARGET == "pdf" else list(items)


def P(text, style="body"):
    if TARGET == "docx":
        return ("p", text, style)
    return Paragraph(text, S[style])


def bullets(items):
    if TARGET == "docx":
        return [("bullet", t) for t in items]
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


LARGE_TEXT = {"fig5_covariates", "fig6_confounding", "figB3_confounding_odds_ratios", "figB4_covariates_odds_ratios",
              "figC1_sensitivity"}


def figure(name, caption, width=6.9 * inch):
    """Dense multi-panel figures use the larger-text versions rendered for slides."""
    from PIL import Image as PILImage
    path = (FIG / "slides" if name in LARGE_TEXT else FIG) / f"{name}.png"
    if TARGET == "docx":
        return ("fig", path, caption, width / inch)
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width, height=width * h / w)
    return KeepTogether([img, P(caption, "cap")])


S["cellr"] = ParagraphStyle("cellr", parent=S["cell"], alignment=2)
S["cellbr"] = ParagraphStyle("cellbr", parent=S["cellb"], alignment=2)
S["cellbc"] = ParagraphStyle("cellbc", parent=S["cellb"], alignment=1)


def table(rows, col_widths, header_rows=1, section_rows=(), spans=(), align_right_from=1):
    """spans: list of ((col0,row0),(col1,row1)) cell ranges to merge (e.g. group headers)."""
    if TARGET == "docx":
        return ("table", rows, header_rows, tuple(section_rows), tuple(spans), [w / inch for w in col_widths])
    def style_for(i, j):
        bold = i < header_rows or i in section_rows
        right = j >= align_right_from
        if spans and i == 0 and j >= align_right_from:
            return S["cellbc"]
        return S[("cellb" if bold else "cell") + ("r" if right else "")]
    def cell(i, j, c):
        c = str(c)
        if c.startswith("<nb>"):  # non-bold value inside a bold (section) row
            st = S["cellr"] if j >= align_right_from else S["cell"]
            return Paragraph(c[4:], st)
        return Paragraph(c, style_for(i, j))
    data = [[cell(i, j, c) for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(data, colWidths=col_widths, repeatRows=header_rows)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]
    for r in section_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), BAND))
    for (c0, r0), (c1, r1) in spans:
        style.append(("SPAN", (c0, r0), (c1, r1)))
        style.append(("LINEBELOW", (c0, r0), (c1, r1), 0.4, RULE))
    t.setStyle(TableStyle(style))
    return t


def fmt_or(r, est="OR", lo="CI_low", hi="CI_high"):
    d = 2 if r[est] < 1 else 1
    return f"{r[est]:.{d}f} ({r[lo]:.{d}f}–{r[hi]:.{d}f})"


def fmt_rr(r):
    return fmt_or(r, "RR", "RR_lo", "RR_hi")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 7.5)
    canvas.setFillColor(INK2)
    canvas.drawString(0.8 * inch, 0.5 * inch, "ADL 2017 US survey: antisemitic stereotypes among Muslims and non-Muslims")
    canvas.drawRightString(letter[0] - 0.8 * inch, 0.5 * inch, f"{doc.page}")
    canvas.restoreState()


def main(target="pdf"):
    global TARGET
    TARGET = target
    R = pickle.load(open(OUT / "results.pkl", "rb"))
    levels, ranges = R["levels"], R["ranges"]
    lt = R["lev_titles"]
    ng = R["n_group"]
    dw = R["dist_w"].set_index(["group", "level"])
    du = R["dist_u"].set_index(["group", "level"])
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
    item = R["item_pct"]
    conf = R["conf"]
    sens = R["sens"]
    elev = f"{levels[3]} or higher"
    L0, L1, L2, L3, L4 = levels
    pe = {g: dw.loc[(g, L3), "pct"] + dw.loc[(g, L4), "pct"] for g in ["Muslim", "Non-Muslim"]}

    def cf(model, lev):
        return conf[(conf.model == model) & (conf.level == lev)]["RR"].iloc[0]

    main_s = sens[sens.spec == R["sens_primary"]].set_index("level")["RR"]
    alt = sens[(sens.spec != R["sens_primary"]) & (sens.spec != "Unweighted")]
    max_dev = 100 * max(abs(r["RR"] / main_s[r["level"]] - 1) for _, r in alt.iterrows())
    adj_sum = pa["pct_muslim"].sum()

    story = []
    story += [P("Antisemitic stereotypes among US Muslims and non-Muslims", "title"),
              P(f"Analysis of the ADL 2017 US survey (general-population sample and Muslim oversample) "
                f"&nbsp;·&nbsp; {date.today():%d %B %Y}", "sub")]

    # ------------------------------------------------------------------ summary
    story.append(P("Summary", "h1"))
    story += bullets([
        f"Muslims (n = {ng['Muslim']}) endorsed more of the 11 stereotypes than non-Muslims "
        f"(n = {ng['Non-Muslim']:,}): weighted mean {R['mean_index']['Muslim']:.1f} vs "
        f"{R['mean_index']['Non-Muslim']:.1f}. {dw.loc[('Muslim', L0), 'pct']:.0f}% of Muslims and "
        f"{dw.loc[('Non-Muslim', L0), 'pct']:.0f}% of non-Muslims endorsed none; {pe['Muslim']:.0f}% and "
        f"{pe['Non-Muslim']:.0f}% endorsed six or more.",
        f"After adjustment for age, sex, education, race/ethnicity and region, Muslims were "
        f"{pa.loc[L0, 'RR']:.2f} times as likely as non-Muslims to endorse no stereotypes, and "
        f"{pa.loc[L2, 'RR']:.1f}, {pa.loc[L3, 'RR']:.1f} and {pa.loc[L4, 'RR']:.1f} times as likely to be at the "
        f"Moderate, Elevated and Very elevated levels. Adjusted, {ca.loc[elev, 'pct_muslim']:.0f}% of Muslims and "
        f"{ca.loc[elev, 'pct_nonmuslim']:.0f}% of non-Muslims endorsed six or more stereotypes (prevalence ratio "
        f"{ca.loc[elev, 'RR']:.1f}).",
        f"Adjustment changed the estimates little. It lowered the Moderate ratio ({pu.loc[L2, 'RR']:.1f} to "
        f"{pa.loc[L2, 'RR']:.1f}), mainly through race/ethnicity, and raised the Elevated ({pu.loc[L3, 'RR']:.1f} to "
        f"{pa.loc[L3, 'RR']:.1f}) and Very elevated ({pu.loc[L4, 'RR']:.1f} to {pa.loc[L4, 'RR']:.1f}) ratios, mainly "
        f"through age.",
        f"Odds ratios show the same pattern but sit further from 1 (adjusted: {oa.loc[L0, 'OR']:.2f} for None, "
        f"{oa.loc[L4, 'OR']:.1f} for Very elevated), because several levels are common. Prevalence ratios are the main "
        f"measure here; odds ratios are in Table 2 and Appendix B.",
        f"Results change by at most {max_dev:.0f}% under different handling of the 21 general-sample Muslims, "
        f"population-share weighting, or added covariates. Unweighted estimates are further from 1 (Appendix A).",
    ])

    # ------------------------------------------------------------------ data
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
        f"rescaled within each group to average 1. Keeping their original weights, dropping them, or leaving them "
        f"in the non-Muslim group changes the adjusted prevalence ratios by at most {max_dev:.0f}% (Appendix C). "
        f"Of the 21, 9 are Black; the oversample is 12% Black."))
    story.append(P(
        "<b>Antisemitism measure.</b> Respondents rated 11 statements about Jews (Q8A–Q8K) as 'probably true' or "
        "'probably false'. The index is the number rated 'probably true' (0–11); 'don't know' counts as not "
        "endorsing, which reproduces the file's Q7_11ptScale exactly. The index was grouped into five levels: "
        "None (0), Some (1–2), Moderate (3–5), Elevated (6–8) and Very elevated (9–11). Elevated or higher corresponds "
        "to ADL's conventional 6+ cut-off (Index6Plus in the file)."))

    # ------------------------------------------------------------------ methods
    story.append(P("Methods", "h1"))
    story.append(P(
        "<b>Descriptive statistics</b> are reported as counts, unweighted percentages and weighted percentages, "
        "first for the dataset as delivered (combined, general sample, oversample; original weights) and then for "
        "the analysis groups (Muslim, non-Muslim; analysis weights). Full tables are in "
        "<i>outputs/tables/all_tables.xlsx</i>."))
    story.append(P(
        "<b>Models.</b> The question is how likely Muslims are, compared with non-Muslims, to be at each level. "
        "For each of the five levels, a weighted logistic regression models being at that level versus any other "
        "level, with a Muslim indicator. Each model was fit without covariates (unadjusted) and with age group, "
        "sex, education (years of schooling), race/ethnicity and Census region (adjusted). These are background "
        "characteristics that can affect both religious identity and attitudes. Refused or don't-know answers are "
        "kept as their own category, so no respondents are dropped. Religious attendance and political attitudes "
        "were left out of the main model because they are part of, or follow from, religious identity; attendance "
        "is added in a sensitivity analysis."))
    story.append(P(
        "<b>Effect measures.</b> Adjusted percentages come from marginal standardization: each respondent's "
        "predicted probability is computed with the Muslim indicator set to 1 and to 0, and each set is averaged "
        "with weights over the full sample. Their ratio is the adjusted prevalence ratio and their difference the "
        "adjusted percentage-point difference. Without covariates these equal the observed weighted percentages. "
        "The data are cross-sectional, so 'risk' means prevalence. Prevalence ratios are the main measure because "
        f"the levels are common: {dw.loc[('Non-Muslim', L0), 'pct']:.0f}% of non-Muslims are at None, and there "
        f"the odds ratio ({ou.loc[L0, 'OR']:.2f}) is much further from 1 than the prevalence ratio "
        f"({pu.loc[L0, 'RR']:.2f}). Odds ratios are reported alongside."))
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
        "observed). Figure 6 shows the Muslim prevalence ratio re-estimated after adding each covariate alone and "
        "after removing each covariate from the full model. The odds-ratio versions are in Appendix B. Appendix B gives two other ways to compare the "
        "groups across levels: each level against None (multinomial model) and at or above each level."))

    # ------------------------------------------------------------------ results
    story.append(P("Results", "h1"))
    story.append(P("Sample characteristics", "h2"))
    gt = R["group_tests"].set_index("Variable")

    def smd(v):
        return gt.loc[v, "SMD"]

    dgw = R["desc_group"]

    def wpct(var, levs, g):
        return sum(dgw.loc[(var, l), (g, "wt %")] for l in levs)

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
    dg = R["desc_group"]
    def smd_cell(var, in_section=True):
        """SMD, bold with * when p < 0.001. '<nb>' marks a section-row value that should not be bold."""
        v, p = gt.loc[var, "SMD"], gt.loc[var, "p"]
        if p < 0.001:
            return f"{v:.2f}*" if in_section else f"<b>{v:.2f}*</b>"
        return f"<nb>{v:.2f}" if in_section else f"{v:.2f}"

    rows = [["", f"Non-Muslim (n = {ng['Non-Muslim']:,})", "", f"Muslim (n = {ng['Muslim']})", "", "SMD"],
            ["", "n", "wt %", "n", "wt %", ""]]
    sec = []
    for var in ["Antisemitism level"] + A.MAIN_COVARIATES:
        sec.append(len(rows))
        rows.append([var, "", "", "", "", smd_cell(var)])
        for lev in dg.loc[var].index:
            r = dg.loc[(var, lev)]
            rows.append(["&nbsp;&nbsp;&nbsp;" + lev, f"{int(r[('Non-Muslim', 'n')]):,}",
                         f"{r[('Non-Muslim', 'wt %')]:.1f}", f"{int(r[('Muslim', 'n')]):,}",
                         f"{r[('Muslim', 'wt %')]:.1f}", ""])
    r = dg.loc[("as_index", "mean (SD)")]
    rows.append(["Stereotypes endorsed, mean (SD)", "", r[("Non-Muslim", "wt %")], "", r[("Muslim", "wt %")],
                 smd_cell("as_index", in_section=False)])
    story.append(P("<b>Table 1.</b> Characteristics of the analysis groups. n = unweighted count; wt % = "
                   "weighted column percentage. Education is years of schooling. SMD = standardized mean "
                   "difference (multi-category version for categorical variables; above 0.1 is usually read as a "
                   "meaningful imbalance). Bold with * = p &lt; 0.001, survey-weighted Wald test of association "
                   "between the variable and group (linearized variance, the two samples as strata).", "cap"))
    story.append(table(rows, [2.3 * inch, 0.9 * inch, 0.8 * inch, 0.9 * inch, 0.8 * inch, 0.65 * inch],
                       header_rows=2,
                       section_rows=sec, spans=[((1, 0), (2, 0)), ((3, 0), (4, 0))]))
    story.append(Spacer(1, 10))

    story.append(P("Distribution of stereotype endorsement", "h2"))
    fi, fg = "Too much power in international financial markets", "Too much control over the US government"
    fb = "People hate Jews because of the way Jews behave"
    story.append(P(
        f"Half of non-Muslims ({dw.loc[('Non-Muslim', L0), 'pct']:.0f}%) endorsed none of the stereotypes, "
        f"compared with {dw.loc[('Muslim', L0), 'pct']:.0f}% of Muslims (Figure 1). Muslims are more likely than "
        f"non-Muslims to be at every level from Moderate upward. Every individual item was endorsed more often by "
        f"Muslims (Figure 2). The largest gaps are for statements about Jewish power and control: "
        f"{item.loc[fi, 'Muslim']:.0f}% vs {item.loc[fi, 'Non-Muslim']:.0f}% for financial markets, "
        f"{item.loc[fg, 'Muslim']:.0f}% vs {item.loc[fg, 'Non-Muslim']:.0f}% for the US government. The smallest gap "
        f"is for 'People hate Jews because of the way Jews behave' ({item.loc[fb, 'Muslim']:.0f}% vs "
        f"{item.loc[fb, 'Non-Muslim']:.0f}%)."))
    story.append(figure("fig1_distribution",
                        "<b>Figure 1.</b> Weighted distribution of antisemitism level (a) and of the 0–11 stereotype "
                        "count (b), by group. Error bars are 95% confidence intervals."))
    story.append(figure("fig2_items",
                        "<b>Figure 2.</b> Weighted percentage rating each statement about Jews 'probably true', by "
                        "group. Items are sorted by the Muslim percentage.", width=6.0 * inch))

    story.append(P("Muslims vs non-Muslims at each level", "h2"))
    story.append(P(
        f"Muslims were less likely than non-Muslims to be at the None and Some levels and more likely to be at "
        f"each higher level (Figure 3, Table 2). The prevalence ratio rises from {pa.loc[L0, 'RR']:.2f} at None to "
        f"{pa.loc[L4, 'RR']:.1f} at Very elevated. In percentage points, the largest differences are at None "
        f"({pa.loc[L0, 'RD']:+.0f}) and Elevated ({pa.loc[L3, 'RD']:+.0f}). Adjusted and unadjusted estimates are close "
        f"at every level."))
    story.append(figure("fig3_prevalence_ratios",
                        "<b>Figure 3.</b> Muslims vs non-Muslims at each level: (a) prevalence ratio and (b) difference "
                        "in percentage points. Open markers: unadjusted (observed weighted percentages). Filled: "
                        "adjusted for age group, sex, education, race/ethnicity and region. Lines are 95% bootstrap "
                        "confidence intervals."))
    rows = [["Level", "Muslim %", "Non-Muslim %", "Prevalence ratio, unadjusted", "Prevalence ratio, adjusted",
             "Difference, pts", "Odds ratio, adjusted"]]
    for lev in levels:
        rows.append([lt[lev], f"{pa.loc[lev, 'pct_muslim']:.1f}", f"{pa.loc[lev, 'pct_nonmuslim']:.1f}",
                     fmt_rr(pu.loc[lev]), fmt_rr(pa.loc[lev]), f"{pa.loc[lev, 'RD']:+.1f}", fmt_or(oa.loc[lev])])
    rows.append([f"{L3} or higher (6+)", f"{ca.loc[elev, 'pct_muslim']:.1f}", f"{ca.loc[elev, 'pct_nonmuslim']:.1f}",
                 fmt_rr(cu.loc[elev]), fmt_rr(ca.loc[elev]), f"{ca.loc[elev, 'RD']:+.1f}",
                 fmt_or(rw["at_or_above_adjusted"].set_index("level").loc[elev])])
    story.append(KeepTogether([
        P("<b>Table 2.</b> Muslims vs non-Muslims at each level (weighted). Percentages and difference are "
          "adjusted (standardized). 95% CIs in parentheses. Odds ratios: at the level vs any other level.", "cap"),
        table(rows, [1.15 * inch, 0.6 * inch, 0.75 * inch, 1.15 * inch, 1.15 * inch, 0.75 * inch, 1.15 * inch],
)]))
    story.append(Spacer(1, 10))
    story.append(P(
        f"Adjusted percentages are close to the observed ones (Figure 4). The standard population is the whole "
        f"weighted sample, which is mostly non-Muslim, so non-Muslims' adjusted percentages barely move. Each level "
        f"has its own model, so the adjusted percentages for a group need not sum exactly to 100 "
        f"(Muslims: {adj_sum:.1f})."))
    story.append(figure("fig4_adjusted_distribution",
                        "<b>Figure 4.</b> (a) Observed weighted percentage at each level. (b) Adjusted percentage: "
                        "predicted with every respondent assigned to each group in turn, averaged over the weighted "
                        "sample. Error bars: 95% CIs (b: bootstrap)."))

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
        f"({cci(L4, 'Age group: 18-24')}). Every covariate effect is much smaller than the Muslim vs non-Muslim "
        f"difference at the Elevated and Very elevated levels."))
    story.append(P(
        f"Figure 6 shows how each covariate moves the Muslim prevalence ratio. Age raised the ratios at the high "
        f"end: adding age alone moved the Very elevated ratio from {cf('Unadjusted', L4):.1f} to "
        f"{cf('+ Age group only', L4):.1f}. Muslims are younger, and the youngest respondents were "
        f"much less likely to be at Very elevated. Race/ethnicity lowered the Moderate ratio ({cf('Unadjusted', L2):.1f} to "
        f"{cf('+ Race/ethnicity only', L2):.1f} when added alone): Muslims are more often Black, and Black "
        f"respondents were more likely to be at Moderate. Region alone lowered the Very elevated ratio "
        f"({cf('Unadjusted', L4):.1f} to {cf('+ Region only', L4):.1f}). The None and Some ratios barely changed "
        f"under any adjustment set, and no set brings any ratio near 1."))
    story.append(figure("fig5_covariates",
                        "<b>Figure 5.</b> Adjusted prevalence ratios for every variable in the weighted models, by "
                        "level (being at that level vs any other level). Each covariate level is compared with its "
                        "reference category, in brackets. The Muslim vs non-Muslim ratio is in blue. Lines: 95% "
                        "bootstrap CIs; arrows mark intervals that extend past the axis. Odds ratios: Figure B4."))
    story.append(figure("fig6_confounding",
                        "<b>Figure 6.</b> Muslim vs non-Muslim prevalence ratio at each level under different "
                        "adjustment sets. '+ X only' adjusts for X alone; 'Full – X' adjusts for all covariates "
                        "except X. Dashed lines mark the unadjusted (gray) and fully adjusted (black) estimates. Each "
                        "panel has its own scale. 95% CIs from 200 bootstrap resamples. Appendix B shows the same "
                        "analysis for odds ratios."))

    story.append(P("Limitations", "h1"))
    story += bullets([
        "The data are cross-sectional and from early 2017. The estimates describe associations, adjusted for the "
        "listed demographics. They do not isolate a causal effect of religion.",
        "Some potentially important variables are absent: nativity, country of origin, income, and political "
        "ideology. Muslims refused demographic questions more often, which limits adjustment.",
        "Muslims answered 'don't know' to 12% of the stereotype items, compared with 6% for non-Muslims. Counting "
        "'don't know' as not endorsing (the ADL convention) therefore makes the gap between groups smaller than it "
        "would be if 'don't know' were excluded.",
        "The oversample design (frame, calibration targets) is not documented in the file. The analysis uses the "
        "weights as supplied.",
    ])

    # ------------------------------------------------------------------ appendix A
    story.append(PageBreak())
    story.append(P("Appendix A. Weighted vs unweighted estimates", "h1"))
    story.append(P(
        f"Unweighted estimates are further from 1 at every level except Moderate. Weighting narrows the gap: it "
        f"lowers the Muslim share at Very elevated ({du.loc[('Muslim', L4), 'pct']:.1f}% unweighted vs "
        f"{dw.loc[('Muslim', L4), 'pct']:.1f}% weighted) and raises the non-Muslim share at Elevated "
        f"({du.loc[('Non-Muslim', L3), 'pct']:.1f}% vs {dw.loc[('Non-Muslim', L3), 'pct']:.1f}%). The direction and "
        f"ordering of the results do not change."))
    story.append(figure("figA1_weighted_vs_unweighted",
                        "<b>Figure A1.</b> Adjusted prevalence ratios, unweighted (open) vs weighted (filled)."))
    rows = [["Level", "Unweighted, unadjusted", "Unweighted, adjusted", "Weighted, unadjusted", "Weighted, adjusted"]]
    sec = [1]
    rows.append(["Prevalence ratio (95% CI)", "", "", "", ""])
    for lev in levels:
        rows.append([f"&nbsp;&nbsp;&nbsp;{lt[lev]}", fmt_rr(upu.loc[lev]), fmt_rr(upa.loc[lev]), fmt_rr(pu.loc[lev]),
                     fmt_rr(pa.loc[lev])])
    sec.append(len(rows))
    rows.append(["Odds ratio (95% CI)", "", "", "", ""])
    uoa, uou = ru[f"{comp}_adjusted"].set_index("level"), ru[f"{comp}_unadjusted"].set_index("level")
    for lev in levels:
        rows.append([f"&nbsp;&nbsp;&nbsp;{lt[lev]}", fmt_or(uou.loc[lev]), fmt_or(uoa.loc[lev]), fmt_or(ou.loc[lev]),
                     fmt_or(oa.loc[lev])])
    story.append(KeepTogether([
        P("<b>Table A1.</b> Muslims vs non-Muslims at each level, with and without weights.", "cap"),
        table(rows, [1.85 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch], section_rows=sec)]))
    story.append(Spacer(1, 10))
    story.append(figure("figA2_distribution_unweighted",
                        "<b>Figure A2.</b> Unweighted distribution of antisemitism level and stereotype count."))

    # ------------------------------------------------------------------ appendix B
    story.append(P("Appendix B. Odds ratios and alternative comparisons", "h1"))
    vr = rw["vs_reference_adjusted"].set_index("level")
    story.append(P(
        f"Figure B1 gives odds ratios for the main comparison (at each level vs any other level). They follow the "
        f"prevalence ratios but are further from 1 wherever a level is common. Figure B2 shows two other "
        f"comparisons. In a multinomial model with None as the reference, the adjusted odds of being at a level "
        f"rather than at None rise from {vr.loc[L1, 'OR']:.1f} (Some) to {vr.loc[L4, 'OR']:.0f} (Very elevated). These are "
        f"larger than the other measures because Muslims are both more likely to be at the higher level and less "
        f"likely to be at None. The 'at or above' models compare cumulative levels. Figures B3 and B4 repeat Figures 6 and 5 on the "
        f"odds-ratio scale."))
    story.append(figure("figB1_odds_ratios",
                        "<b>Figure B1.</b> Odds ratios for being at each level vs any other level, Muslims vs "
                        "non-Muslims, weighted. Lines: 95% CIs (linearization).", width=5.6 * inch))
    story.append(figure("figB2_alternative_comparisons",
                        "<b>Figure B2.</b> Alternative comparisons, weighted odds ratios. (a) Multinomial model: odds "
                        "of each level rather than None. (b) Binary models: odds of being at or above each level."))
    story.append(figure("figB3_confounding_odds_ratios",
                        "<b>Figure B3.</b> Muslim odds ratio at each level under different adjustment sets "
                        "(compare Figure 6)."))
    story.append(figure("figB4_covariates_odds_ratios",
                        "<b>Figure B4.</b> All odds ratios from the adjusted, weighted logistic models (compare "
                        "Figure 5). Lines: 95% CIs (linearization)."))

    # ------------------------------------------------------------------ appendix C
    story.append(P("Appendix C. Sensitivity analyses", "h1"))
    story.append(P(
        "Figure C1 repeats the adjusted analysis under alternative choices: no weights; the 21 general-sample "
        "Muslims kept with their original weights, excluded, or left in the non-Muslim group as in the delivered "
        "file; Muslim weights scaled so Muslims are 1.1% of the weighted total (their approximate share of US "
        "adults); and marital status and religious attendance added as covariates. Other than the unweighted "
        f"analysis, no specification moves a prevalence ratio by more than {max_dev:.0f}%."))
    story.append(figure("figC1_sensitivity",
                        "<b>Figure C1.</b> Adjusted Muslim vs non-Muslim prevalence ratios under alternative "
                        "specifications. The first five panels are each level; the last is Elevated or higher (6+). "
                        "Filled marker and dashed line: main analysis. Each panel has its own scale. 95% CIs from "
                        "200 bootstrap resamples."))

    # ------------------------------------------------------------------ appendix D
    story.append(PageBreak())
    story.append(P("Appendix D. Descriptive statistics for the dataset as delivered", "h1"))
    story.append(P(
        "Original sample membership and original weights. The 21 general-sample Muslims are in the general sample "
        "here. The combined weighted column mixes two samples that are each weighted to their own population, so it "
        "is not an estimate for any population. Q7_11ptScale is the file's stereotype count; Index6Plus is the "
        "file's 6+ indicator."))
    da = R["desc_asis"]
    na = R["n_asis"]
    groups = ["Combined", "General sample", "Muslim oversample"]
    rows = [[""] + sum([[f"{g} (n = {na[g]:,})", ""] for g in groups], []), [""] + ["n", "wt %"] * 3]
    sec = []
    for var in dict.fromkeys(da.index.get_level_values(0)):
        sub = da.loc[var]
        if list(sub.index) == ["mean (SD)"]:
            r = sub.loc["mean (SD)"]
            lab = {"Q7_11ptScale": "Q7_11ptScale, mean (SD)", "Index6Plus (as delivered)": "Index6Plus, proportion (SD)",
                   "Age": "Age in years, mean (SD)"}.get(var, var)
            rows.append([lab] + sum([["", r[(g, "wt %")]] for g in groups], []))
            continue
        sec.append(len(rows))
        rows.append([var] + [""] * 6)
        for lev in sub.index:
            r = sub.loc[lev]
            rows.append(["&nbsp;&nbsp;&nbsp;" + lev] + sum([[f"{int(r[(g, 'n')]):,}", f"{r[(g, 'wt %')]:.1f}"]
                                                            for g in groups], []))
    story.append(table(rows, [1.84 * inch] + [0.55 * inch, 1.03 * inch] * 3, header_rows=2, section_rows=sec,
                       spans=[((1, 0), (2, 0)), ((3, 0), (4, 0)), ((5, 0), (6, 0))]))
    story.append(Spacer(1, 10))
    ia = R["items_asis"]
    rows = [["Stereotype ('probably true')"] + groups]
    for lab in A.TF_ITEMS.values():
        r = ia.loc[(lab, "Probably true")]
        rows.append([lab] + [f"{r[(g, 'wt %')]:.1f}" for g in groups])
    story.append(KeepTogether([
        P("<b>Table D2.</b> Weighted % rating each statement 'probably true', dataset as delivered.", "cap"),
        table(rows, [3.0 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch])]))
    story.append(P("Files", "h1"))
    story.append(P(
        "Code: <i>code/</i> (run <i>run_all.py</i>, then <i>build_report.py</i> and <i>build_deck.py</i>). Tables: "
        "<i>outputs/tables/all_tables.xlsx</i>. Figures: <i>outputs/figures/</i>. Notebook: "
        "<i>outputs/ADL_2017_Muslim_antisemitism_analysis.ipynb</i>."))

    if TARGET == "docx":
        path = OUT / "ADL_2017_Muslim_antisemitism_writeup.docx"
        render_docx(story, path)
        print("Wrote", path)
        return
    doc = SimpleDocTemplate(str(OUT / "ADL_2017_Muslim_antisemitism_report.pdf"), pagesize=letter,
                            leftMargin=0.8 * inch, rightMargin=0.8 * inch, topMargin=0.75 * inch,
                            bottomMargin=0.8 * inch, title="Antisemitic stereotypes among US Muslims and non-Muslims",
                            author="")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("Wrote", OUT / "ADL_2017_Muslim_antisemitism_report.pdf")


# ---------------------------------------------------------------------------
# Word renderer
# ---------------------------------------------------------------------------

def _runs(par, text, size=None, color=None, italic=False):
    """Add text with <b>, <i> markup and HTML entities as Word runs."""
    import re
    from docx.shared import Pt, RGBColor
    text = (text.replace("&nbsp;", "\u00a0").replace("&lt;", "<").replace("&gt;", ">")
            .replace("&amp;", "&"))
    bold = ital = False
    for tok in re.split(r"(</?[bi]>)", text):
        if tok in ("<b>", "</b>"):
            bold = tok == "<b>"
            continue
        if tok in ("<i>", "</i>"):
            ital = tok == "<i>"
            continue
        if not tok:
            continue
        r = par.add_run(tok)
        r.bold = bold or None
        r.italic = (ital or italic) or None
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)


def _flatten(items):
    for it in items:
        if it is None:
            continue
        if isinstance(it, list):
            yield from _flatten(it)
        else:
            yield it


def render_docx(story, path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.9)
    sec.top_margin = sec.bottom_margin = Inches(0.8)
    st = doc.styles["Normal"]
    st.font.name = "Arial"
    st.font.size = Pt(10.5)
    for name in ("Title", "Heading 1", "Heading 2"):
        doc.styles[name].font.name = "Arial"

    def shade(cell, hexcolor):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hexcolor)
        tcPr.append(shd)

    for blk in _flatten(story):
        kind = blk[0]
        if kind == "p":
            _, text, style = blk
            if style == "title":
                p = doc.add_paragraph(style="Title")
                _runs(p, text)
            elif style == "h1":
                p = doc.add_paragraph(style="Heading 1")
                _runs(p, text)
            elif style == "h2":
                p = doc.add_paragraph(style="Heading 2")
                _runs(p, text)
            elif style in ("sub", "cap"):
                p = doc.add_paragraph()
                _runs(p, text, size=9, color="555555")
            else:
                p = doc.add_paragraph()
                _runs(p, text)
        elif kind == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            _runs(p, blk[1])
        elif kind == "fig":
            _, fpath, caption, w_in = blk
            doc.add_picture(str(fpath), width=Inches(min(6.7, w_in)))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            p = doc.add_paragraph()
            _runs(p, caption, size=9, color="555555")
        elif kind == "table":
            _, rows, header_rows, section_rows, spans, widths = blk
            nr, nc = len(rows), len(rows[0])
            t = doc.add_table(rows=nr, cols=nc)
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            scale = min(1.0, 6.7 / sum(widths))
            for i, row in enumerate(rows):
                for j, val in enumerate(row):
                    c = t.cell(i, j)
                    c.width = Inches(widths[j] * scale)
                    c.text = ""
                    p = c.paragraphs[0]
                    bold = i < header_rows or i in section_rows
                    sval = str(val)
                    if sval.startswith("<nb>"):
                        bold, sval = False, sval[4:]
                    _runs(p, f"<b>{sval}</b>" if bold and sval else sval, size=8.5)
                    if j > 0:
                        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    if i < header_rows:
                        shade(c, "E8EDF4")
                    elif i in section_rows:
                        shade(c, "F3F3F3")
            for (c0, r0), (c1, r1) in spans:
                a, b = t.cell(r0, c0), t.cell(r1, c1)
                txt = a.text
                m = a.merge(b)
                m.text = ""
                _runs(m.paragraphs[0], f"<b>{txt}</b>", size=8.5)
                m.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.add_paragraph()
        elif kind == "pagebreak":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.save(str(path))


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] or ["pdf", "docx"]
    for t in targets:
        main(t)
