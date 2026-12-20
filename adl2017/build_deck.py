"""
Build the slide deck natively in Keynote (macOS) by generating and running an AppleScript.

    ../.venv/bin/python build_deck.py

Writes outputs/ADL_2017_Muslim_antisemitism_deck.key and a PDF preview, and saves the
generated AppleScript (outputs/deck_build.applescript) so it can be re-run or edited.
Requires Keynote; reads ../outputs/results.pkl and ../outputs/figures/slides/*.png.

Keynote's scripting interface cannot set shape fills, so colored blocks (title background,
stat cards, flow boxes, level bars) are small PNGs drawn here with Pillow. Titles and
bullets use the theme's own placeholders, so the deck stays editable in Keynote.
"""
from __future__ import annotations

import pickle
import shutil
import subprocess
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = OUT / "figures" / "slides"
ASSETS = OUT / "figures" / "slides" / "deck_assets"
NAME = "ADL_2017_Muslim_antisemitism_deck"

# Canvas: Keynote wide = 1920 x 1080 points. Layout is written in inches on a 13.333 x 7.5
# grid and multiplied by PPI.
PPI = 144
W_IN, H_IN = 13.333, 7.5
M = 0.6  # side margin, inches

NAVY = (0x14, 0x21, 0x3D)
INK = (0x19, 0x19, 0x19)
INK2 = (0x5F, 0x5F, 0x5F)
BLUE = (0x25, 0x7D, 0xE0)
ORANGE = (0xF4, 0x72, 0x30)
TINT = (0xF0, 0xF4, 0xF9)
WHITE = (0xFF, 0xFF, 0xFF)
ICE = (0xCA, 0xDC, 0xFC)
LEVEL_FILLS = [(0x84, 0xB9, 0xF3), (0x51, 0x9C, 0xED), (0x23, 0x70, 0xCD), (0x17, 0x57, 0xAC), (0x0E, 0x3D, 0x7E)]

F_REG, F_BOLD, F_MED = "HelveticaNeue", "HelveticaNeue-Bold", "HelveticaNeue-Medium"


def pt(v):
    return int(round(v * PPI))


def col(rgb):
    return "{" + ", ".join(str(c * 257) for c in rgb) + "}"


def q(s: str) -> str:
    """AppleScript string literal; newlines become paragraph breaks."""
    s = s.replace("\\", "\\\\").replace('"', '\\"')
    paras = []
    for p in s.split("\n"):   # "\n" = new paragraph; "\u2028" = line break inside a paragraph
        paras.append(" & (character id 8232) & ".join(f'"{x}"' for x in p.split("\u2028")))
    return " & return & ".join(paras)


def block(name, w_in, h_in, rgb, radius_in=0.12):
    """Solid (optionally rounded) color block as a PNG, 2x resolution."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / f"{name}.png"
    sc = 2
    w, h = pt(w_in) * sc, pt(h_in) * sc
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=int(pt(radius_in) * sc), fill=rgb + (255,))
    im.save(path)
    return path


class Script:
    """Accumulates AppleScript that builds one Keynote document."""

    def __init__(self):
        self.lines = []
        self.n = 0

    def add(self, s):
        self.lines.append(s)

    # -- slides ------------------------------------------------------------
    def new_slide(self, layout, footer=True):
        self.n += 1
        if self.n == 1:
            self.add(f'set s to slide 1 of doc\nset base layout of s to slide layout "{layout}" of doc')
        else:
            self.add(f'set s to make new slide at end of slides of doc with properties '
                     f'{{base layout:slide layout "{layout}" of doc}}')
        if footer:
            self.text("ADL 2017 US survey  ·  Muslims vs non-Muslims", M, H_IN - 0.5, 6, 20, INK2)
            self.text(str(self.n), W_IN - M - 0.6, H_IN - 0.5, 0.6, 20, INK2)

    def title(self, title, kicker=None, size=46):
        self.add(f"set ti to default title item of s\n"
                 f"set object text of ti to {q(title)}\n"
                 f"set position of ti to {{{pt(M)}, {pt(0.78)}}}\n"
                 f"set width of ti to {pt(W_IN - 2 * M)}\n"
                 f"set height of ti to {pt(0.85)}\n"
                 f"set size of object text of ti to {size}\n"
                 f'set font of object text of ti to "{F_BOLD}"\n'
                 f"set color of object text of ti to {col(INK)}")
        if kicker:
            self.text(kicker.upper(), M, 0.38, 8, 22, BLUE, F_BOLD)

    def body(self, items, x, y, w, h, size=30):
        """Theme bullet list (default body item of a 'Title & Bullets' slide)."""
        txt = "\n".join(items)
        self.add(f"set bi to default body item of s\n"
                 f"set object text of bi to {q(txt)}\n"
                 f"set position of bi to {{{pt(x)}, {pt(y)}}}\n"
                 f"set width of bi to {pt(w)}\n"
                 f"set height of bi to {pt(h)}\n"
                 f"set size of object text of bi to {size}\n"
                 f"set color of object text of bi to {col(INK)}")

    def text(self, txt, x, y, w, size, color=INK, font=F_REG, para_fmt=None):
        """Free text item. para_fmt: {paragraph index (1-based): (font, size, color)}."""
        self.add(f"tell s to set t to make new text item with properties {{object text:{q(txt)}}}\n"
                 f'set font of object text of t to "{font}"\n'
                 f"set size of object text of t to {size}\n"
                 f"set color of object text of t to {col(color)}\n"
                 f"set width of t to {pt(w)}\n"
                 f"set position of t to {{{pt(x)}, {pt(y)}}}")
        for i, (f, sz, c) in (para_fmt or {}).items():
            self.add(f'set font of paragraph {i} of object text of t to "{f}"\n'
                     f"set size of paragraph {i} of object text of t to {sz}\n"
                     f"set color of paragraph {i} of object text of t to {col(c)}")

    def image(self, path, x, y, w, h, fit=True):
        if fit:
            iw, ih = Image.open(path).size
            sc = min(w / iw, h / ih)
            pw, ph = iw * sc, ih * sc
            x, y, w, h = x + (w - pw) / 2, y + (h - ph) / 2, pw, ph
        self.add(f'tell s to make new image with properties {{file:POSIX file "{path}", '
                 f"position:{{{pt(x)}, {pt(y)}}}, width:{pt(w)}, height:{pt(h)}}}")

    def notes(self, txt):
        self.add(f"set presenter notes of s to {q(txt)}")

    def table(self, rows, x, y, col_w, row_h, size=24, section_rows=()):
        nr, nc = len(rows), len(rows[0])
        self.add(f"tell s to set tb to make new table with properties {{row count:{nr}, column count:{nc}}}\n"
                 f"set header row count of tb to 1\nset header column count of tb to 0\n"
                 f"set footer row count of tb to 0")
        for j, cw in enumerate(col_w):
            self.add(f"set width of column {j + 1} of tb to {pt(cw)}")
        for i in range(nr):
            self.add(f"set height of row {i + 1} of tb to {pt(row_h)}")
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                self.add(f"set value of cell {j + 1} of row {i + 1} of tb to {q(str(v))}")
        self.add(f'tell tb\nset font name of every cell to "{F_REG}"\nset font size of every cell to {size}\n'
                 f"set text color of every cell to {col(INK)}\nset vertical alignment of every cell to center\n"
                 f"set alignment of every cell to right\n"
                 f"set alignment of every cell of column 1 to left\n"
                 f'set font name of every cell of row 1 to "{F_BOLD}"\n'
                 f"set background color of every cell of row 1 to {col(NAVY)}\n"
                 f"set text color of every cell of row 1 to {col(WHITE)}\nend tell")
        for r in section_rows:
            self.add(f'tell tb\nset font name of every cell of row {r + 1} to "{F_BOLD}"\n'
                     f"set background color of every cell of row {r + 1} to {col(TINT)}\nend tell")
        self.add(f"set position of tb to {{{pt(x)}, {pt(y)}}}")

    def figure_slide(self, title, fig, caption, kicker, notes=None, top=1.6, bottom=0.62):
        self.new_slide("Title Only")
        self.title(title, kicker)
        cap_h = 0.42
        box_h = H_IN - top - bottom - cap_h - 0.1
        self.image(FIG / f"{fig}.png", M, top, W_IN - 2 * M, box_h)
        self.text(caption, M, H_IN - bottom - cap_h, W_IN - 2 * M, 22, INK2)
        if notes:
            self.notes(notes)

    def render(self, key_path, pdf_path, img_dir):
        body = "\n".join(self.lines)
        return f'''tell application "Keynote"
    activate
    set doc to make new document with properties {{document theme:theme "Basic White", width:1920, height:1080}}
    tell doc
{body}
    end tell
    save doc in POSIX file "{key_path}"
    export doc to POSIX file "{pdf_path}" as PDF
    export doc to POSIX file "{img_dir}" as slide images with properties {{image format:PNG}}
    close doc saving no
end tell
'''


def fmt_or(r, est="OR", lo="CI_low", hi="CI_high"):
    d = 2 if r[est] < 1 else 1
    return f"{r[est]:.{d}f} ({r[lo]:.{d}f}–{r[hi]:.{d}f})"


def fmt_rr(r):
    return fmt_or(r, "RR", "RR_lo", "RR_hi")


def build_script():
    R = pickle.load(open(OUT / "results.pkl", "rb"))
    levels, ranges = R["levels"], R["ranges"]
    lt = R["lev_titles"]
    L0, L1, L2, L3, L4 = levels
    ng = R["n_group"]
    comp = R["settings"]["comparison"]
    dw = R["dist_w"].set_index(["group", "level"])
    oa = R["res_w"][f"{comp}_adjusted"].set_index("level")
    pa = R["risk_w"]["adjusted"].set_index("level")
    pu = R["risk_w"]["unadjusted"].set_index("level")
    ca = R["risk_cum_w"]["adjusted"].set_index("level")
    item = R["item_pct"]
    conf = R["conf"]
    dg = R["desc_group"]
    elev = f"{L3} or higher"
    pe = {g: dw.loc[(g, L3), "pct"] + dw.loc[(g, L4), "pct"] for g in ["Muslim", "Non-Muslim"]}

    def cf(model, lev):
        return conf[(conf.model == model) & (conf.level == lev)]["RR"].iloc[0]

    K = Script()

    # 1 -- title -----------------------------------------------------------------
    K.new_slide("Blank", footer=False)
    K.image(block("bg_navy", W_IN, H_IN, NAVY, 0), 0, 0, W_IN, H_IN, fit=False)
    K.text("Antisemitic stereotypes among\u2028US Muslims and non-Muslims", 0.9, 2.1, 11.5, 88, WHITE, F_BOLD)
    K.text("ADL 2017 US survey  ·  general-population sample and Muslim oversample", 0.9, 4.45, 11.5, 36, ICE)
    K.text(f"{date.today():%B %Y}", 0.9, 6.2, 6, 26, ICE)
    K.notes("Comparison of endorsement of 11 antisemitic stereotypes between Muslim and non-Muslim respondents in "
            "the 2017 ADL US survey. Weighted results unless stated.")

    # 2 -- key findings ------------------------------------------------------------
    K.new_slide("Title Only")
    K.title("Muslims are less likely to endorse no stereotypes and far more likely to endorse many", "Key findings")
    cards = [
        (f"{pa.loc[L0, 'pct_muslim']:.0f}% vs {pa.loc[L0, 'pct_nonmuslim']:.0f}%",
         "endorse none of 11 stereotypes\u2028(Muslims vs non-Muslims, adjusted)"),
        (f"{ca.loc[elev, 'pct_muslim']:.0f}% vs {ca.loc[elev, 'pct_nonmuslim']:.0f}%",
         f"endorse 6 or more (adjusted)\u2028prevalence ratio {ca.loc[elev, 'RR']:.1f} "
         f"({ca.loc[elev, 'RR_lo']:.1f}–{ca.loc[elev, 'RR_hi']:.1f})"),
        (f"{pa.loc[L0, 'RR']:.2f} → {pa.loc[L4, 'RR']:.1f}",
         "adjusted prevalence ratio, Muslims vs\u2028non-Muslims, from None to Extreme"),
    ]
    cw, gap, y0, ch = 3.85, 0.3, 1.95, 2.6
    card = block("card_tint", cw, ch, TINT)
    for k, (big, small) in enumerate(cards):
        x = M + k * (cw + gap)
        K.image(card, x, y0, cw, ch, fit=False)
        K.text(big, x + 0.3, y0 + 0.35, cw - 0.6, 64, BLUE, F_BOLD)
        K.text(small, x + 0.3, y0 + 1.5, cw - 0.6, 26, INK)
    K.text("Adjusting for age, sex, education, race/ethnicity and region changes the estimates little.\n"
           "Odds ratios show the same pattern but sit further from 1 because several levels are common.\n"
           "Results hold without weights, under each way of handling the 21 general-sample Muslims, and with "
           "extra covariates.", M, 4.95, W_IN - 2 * M, 28, INK)
    K.notes(f"Weighted mean stereotypes endorsed: {R['mean_index']['Muslim']:.1f} (Muslims) vs "
            f"{R['mean_index']['Non-Muslim']:.1f} (non-Muslims). Adjusted prevalence ratios: "
            + ", ".join(f"{l} {pa.loc[l, 'RR']:.2f}" for l in levels) + ".")

    # 3 -- data ----------------------------------------------------------------------
    K.new_slide("Title & Bullets")
    K.title(f"Two samples, regrouped by self-reported religion: {ng['Muslim']} Muslims and "
            f"{ng['Non-Muslim']:,} non-Muslims", "Data")
    bw, bh, ax_, aw = 3.5, 1.15, 8.2, 3.6
    K.image(block("box_tint", bw, bh, TINT), M, 1.9, bw, bh, fit=False)
    K.image(block("box_tint", bw, bh, TINT), M, 3.55, bw, bh, fit=False)
    K.image(block("box_orange", aw, bh, ORANGE), ax_, 1.9, aw, bh, fit=False)
    K.image(block("box_blue", aw, bh, BLUE), ax_, 3.55, aw, bh, fit=False)
    K.text(f"General-population sample\nn = {R['n_asis']['General sample']:,}  ·  Jan 16–26, 2017",
           M + 0.25, 2.03, bw - 0.4, 28, INK, F_REG, {1: (F_BOLD, 28, INK)})
    K.text(f"Muslim oversample\nn = {R['n_asis']['Muslim oversample']:,}  ·  Jan 31–Feb 22, 2017",
           M + 0.25, 3.68, bw - 0.4, 28, INK, F_REG, {1: (F_BOLD, 28, INK)})
    K.text(f"Non-Muslims\nn = {ng['Non-Muslim']:,}", ax_ + 0.25, 2.03, aw - 0.4, 28, WHITE, F_REG,
           {1: (F_BOLD, 28, WHITE)})
    K.text(f"Muslims\nn = {ng['Muslim']}", ax_ + 0.25, 3.68, aw - 0.4, 28, WHITE, F_REG, {1: (F_BOLD, 28, WHITE)})
    arrows = ASSETS / "flow_arrows.png"
    aw_in, ah_in = ax_ - (M + bw) - 0.2, 2.8
    sc = 2
    im = Image.new("RGBA", (pt(aw_in) * sc, pt(ah_in) * sc), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    Wp, Hp = im.size

    def arrow(x0, y0, x1, y1, c, wd=6):
        import math
        d.line([(x0, y0), (x1, y1)], fill=c, width=wd)
        a = math.atan2(y1 - y0, x1 - x0)
        for da in (2.6, -2.6):
            d.line([(x1, y1), (x1 + 26 * math.cos(a + da), y1 + 26 * math.sin(a + da))], fill=c, width=wd)

    y_top = (1.9 + bh / 2 - 1.75) / ah_in * Hp
    y_bot = (3.55 + bh / 2 - 1.75) / ah_in * Hp
    arrow(10, y_top, Wp - 14, y_top, (0xB0, 0xB0, 0xB0))
    arrow(10, y_bot, Wp - 14, y_bot, (0xB0, 0xB0, 0xB0))
    arrow(10, y_top + 40, Wp - 14, y_bot - 40, BLUE)
    im.save(arrows)
    K.image(arrows, M + bw + 0.1, 1.75, aw_in, ah_in, fit=False)
    K.text(f"{R['n_moved']} self-identified\u2028Muslims moved", 4.3, 3.45, 1.9, 22, BLUE, F_BOLD)
    K.body([
        "Each sample carries its own weight, scaled to its sample size. Main results are weighted.",
        f"The {R['n_moved']} moved respondents get weight 1 (the oversample mean); their original weights were "
        "calibrated to general-population targets.",
        "30 Buddhist and Hindu general-sample respondents have weight 0; they count only in unweighted results.",
    ], M, 5.0, W_IN - 2 * M, 1.8, size=26)
    K.notes("Muslim = Q68 religion is Muslim. Weights rescaled within each group to mean 1 after the move. Kish "
            f"design effects: {R['kish']['General']:.2f} (general), {R['kish']['Oversample']:.2f} (oversample).")

    # 4 -- measure ---------------------------------------------------------------------
    K.new_slide("Title & Bullets")
    K.title("Antisemitism is measured as the number of 11 stereotypes rated 'probably true'", "Measure")
    K.body([
        "Q8A–Q8K, e.g. 'Jews have too much power in the business world', 'Jews are more loyal to Israel than "
        "to this country'.",
        "Score = count of 'probably true' (0–11). 'Don't know' counts as not endorsing, matching the file's "
        "Q7_11ptScale.",
        "Grouped into five levels. Elevated or higher equals ADL's usual 6+ cut-off.",
    ], M, 1.85, 5.7, 4.5, size=30)
    x0, y0, bw2, chh = 6.85, 1.95, 1.1, 3.6
    for k, (lev, rng) in enumerate(zip(levels, ranges)):
        x = x0 + k * (bw2 + 0.12)
        hgt = 1.2 + k * 0.6
        K.image(block(f"level{k}", bw2, hgt, LEVEL_FILLS[k], 0.1), x, y0 + chh - hgt, bw2, hgt, fit=False)
        K.text(rng, x + 0.12, y0 + chh - hgt + 0.12, bw2 - 0.2, 34, INK if k == 0 else WHITE, F_BOLD)
        K.text(lev, x, y0 + chh + 0.1, bw2 + 0.2, 26, INK, F_BOLD)
    K.text("Stereotypes endorsed, by level", x0, y0 + chh + 0.6, 6, 22, INK2)

    # 5 -- sample characteristics ----------------------------------------------------------
    K.new_slide("Title & Bullets")
    K.title("Muslim respondents are younger and more often Black, Asian or of another race", "Who is in each group")

    def wt(var, levs, g):
        return sum(dg.loc[(var, l), (g, "wt %")] for l in levs)

    spec = [("Age under 35", "Age group", ["18-24", "25-34"]), ("Age 65+", "Age group", ["65+"]),
            ("Male", "Sex", ["Male"]), ("White", "Race/ethnicity", ["White"]),
            ("Black", "Race/ethnicity", ["Black"]), ("Asian", "Race/ethnicity", ["Asian"]),
            ("Hispanic", "Race/ethnicity", ["Hispanic"]),
            ("16+ years of schooling", "Education", ["16-17 yrs", "18+ yrs"]),
            ("Northeast or Midwest", "Region", ["Northeast", "Midwest"])]
    rows = [["Weighted %", f"Non-Muslim (n = {ng['Non-Muslim']:,})", f"Muslim (n = {ng['Muslim']})"]]
    for lab, var, levs in spec:
        rows.append([lab, f"{wt(var, levs, 'Non-Muslim'):.0f}%", f"{wt(var, levs, 'Muslim'):.0f}%"])
    K.table(rows, M, 1.85, [3.0, 2.25, 2.25], 0.43, size=26)
    gt = R["group_tests"].set_index("Variable")
    K.body([
        f"Standardized differences: race/ethnicity {gt.loc['Race/ethnicity', 'SMD']:.2f}, age "
        f"{gt.loc['Age group', 'SMD']:.2f}, region {gt.loc['Region', 'SMD']:.2f}, education "
        f"{gt.loc['Education', 'SMD']:.2f}, sex {gt.loc['Sex', 'SMD']:.2f} (above 0.1 = meaningful).",
        "All are significant (p < 0.05, survey-weighted tests); the models adjust for them.",
        "Muslims declined demographic questions more often (12% gave no age vs 4%); refusals are kept as their "
        "own category.",
    ], 8.55, 1.9, 4.2, 4.4, size=26)

    # 6-7 -- descriptive figures ---------------------------------------------------------
    K.figure_slide("Half of non-Muslims endorse no stereotypes; a third of Muslims endorse six or more",
                   "fig1_distribution",
                   "Weighted % of each group at each level (left) and at each stereotype count (right). "
                   "Error bars: 95% CI.", "Raw distributions",
                   notes=f"None: {dw.loc[('Non-Muslim', L0), 'pct']:.0f}% of non-Muslims vs "
                         f"{dw.loc[('Muslim', L0), 'pct']:.0f}% of Muslims. Elevated or Extreme: "
                         f"{pe['Non-Muslim']:.0f}% vs {pe['Muslim']:.0f}%.")
    fi = "Too much power in international financial markets"
    K.figure_slide("Muslims endorse every stereotype more often, most of all claims about Jewish power",
                   "fig2_items", "Weighted % rating each statement 'probably true'. Sorted by the Muslim percentage.",
                   "Individual items",
                   notes=f"Financial markets: {item.loc[fi, 'Muslim']:.0f}% vs {item.loc[fi, 'Non-Muslim']:.0f}%. "
                         "Smallest gap: 'People hate Jews because of the way Jews behave'.")

    # 8 -- main result ------------------------------------------------------------------------
    K.figure_slide(f"Muslims are {pa.loc[L0, 'RR']:.2f} times as likely to endorse none, and "
                   f"{pa.loc[L4, 'RR']:.0f} times as likely to be at the Extreme level",
                   "fig3_prevalence_ratios",
                   "Being at each level vs any other level. Open: unadjusted. Filled: adjusted for age group, sex, "
                   "education, race/ethnicity and region. Lines: 95% bootstrap CI.", "Main result",
                   notes="Prevalence ratios come from weighted logistic models by marginal standardization. Without "
                         "covariates they equal the observed weighted percentages.")

    # 9 -- table --------------------------------------------------------------------------------
    K.new_slide("Title Only")
    K.title("Muslims vs non-Muslims at each level (adjusted, weighted)", "Main result: table")
    rows = [["Level", "Muslim %", "Non-Muslim %", "Prevalence ratio (95% CI)", "Difference, pts",
             "Odds ratio (95% CI)"]]
    for lev in levels:
        rows.append([lt[lev], f"{pa.loc[lev, 'pct_muslim']:.1f}", f"{pa.loc[lev, 'pct_nonmuslim']:.1f}",
                     fmt_rr(pa.loc[lev]), f"{pa.loc[lev, 'RD']:+.1f}", fmt_or(oa.loc[lev])])
    rows.append(["Elevated or higher (6+)", f"{ca.loc[elev, 'pct_muslim']:.1f}",
                 f"{ca.loc[elev, 'pct_nonmuslim']:.1f}", fmt_rr(ca.loc[elev]), f"{ca.loc[elev, 'RD']:+.1f}",
                 fmt_or(R["res_w"]["at_or_above_adjusted"].set_index("level").loc[elev])])
    K.table(rows, M, 1.85, [2.9, 1.4, 1.7, 2.65, 1.65, 1.83], 0.55, size=26)
    K.text("Percentages are adjusted (standardized to the whole weighted sample). Odds ratios compare being at the "
           "level with being at any other level; they sit further from 1 than prevalence ratios when a level is "
           "common.", M, 6.0, W_IN - 2 * M, 22, INK2)

    # 10-13 -- figures ----------------------------------------------------------------------------
    K.figure_slide("Adjusting for demographics leaves the percentages almost unchanged",
                   "fig4_adjusted_distribution",
                   "Right: predicted % with every respondent assigned to each group in turn, averaged over the "
                   "weighted sample. 95% bootstrap CI.", "Adjusted percentages")
    K.figure_slide("More schooling, being female and being White go with fewer stereotypes", "fig5_covariates",
                   "Adjusted prevalence ratios for every variable (at each level vs any other level); each covariate "
                   "level vs its reference. Muslim ratio in blue.", "Adjustment variables", top=1.5,
                   notes="Same method as the Muslim estimate (marginal standardization). 16+ years of schooling: about "
                         "1.5-1.6 times as likely to endorse none, half as likely to be at Elevated. Women 1.2 times as "
                         "likely to endorse none. Black and Hispanic respondents about 0.7 times as likely as White "
                         "respondents to endorse none. 18-24 much less likely to be at Extreme. Odds-ratio version is "
                         "in the report, Appendix B.")
    K.figure_slide("Age raises the ratios at the high end; race/ethnicity lowers the Moderate ratio",
                   "fig6_confounding",
                   "Muslim prevalence ratio adding each covariate alone, and dropping each from the full model. "
                   "Dashed: unadjusted (gray), fully adjusted (black). Panels have their own scales.",
                   "How each adjustment moves the estimate",
                   notes=f"Age alone: Extreme {cf('Unadjusted', L4):.1f} to {cf('+ Age group only', L4):.1f}. "
                         f"Race alone: Moderate {cf('Unadjusted', L2):.1f} to {cf('+ Race/ethnicity only', L2):.1f}. "
                         f"Region alone: Extreme {cf('Unadjusted', L4):.1f} to {cf('+ Region only', L4):.1f}.")
    K.figure_slide("Estimates are stable across weighting and sample-handling choices", "figC1_sensitivity",
                   "Adjusted prevalence ratios under alternative specifications. Filled marker and dashed line: main "
                   "analysis.", "Robustness", top=1.5)

    # Part 2 -- favorability toward Jews among Muslims ---------------------------------------
    fav_section(K)
    K.figure_slide("Unweighted estimates are further from 1; the pattern across levels is the same",
                   "figA1_weighted_vs_unweighted", "Adjusted prevalence ratios with and without survey weights.",
                   "Appendix: weighted vs unweighted")
    K.figure_slide("Odds ratios follow the same pattern, further from 1", "figB1_odds_ratios",
                   "Odds ratios for being at each level vs any other level, unadjusted and adjusted, weighted.",
                   "Appendix: odds ratios")

    # methods / limitations ------------------------------------------------------------------
    K.new_slide("Title & Bullets")
    K.title("Methods", "Notes")
    K.body([
        "For each level, a weighted logistic regression of being at that level (vs any other level) on a Muslim "
        "indicator.",
        "Adjusted for age group, sex, education, race/ethnicity and region. Refusals kept as a category; nobody "
        "dropped.",
        "Prevalence ratios by marginal standardization over the weighted sample; bootstrap CIs within samples.",
        "Odds-ratio SEs by Taylor linearization with the two samples as strata (equivalent to R survey::svyglm).",
    ], M, 1.85, W_IN - 2 * M, 4.6, size=32)
    K.new_slide("Title & Bullets")
    K.title("Limitations", "Notes")
    K.body([
        "Cross-sectional data from early 2017. Associations, not causal effects of religion.",
        "No data on nativity, country of origin, income or political ideology.",
        "Muslims said 'don't know' twice as often (12% vs 6% of items). Scoring 'don't know' as not endorsing "
        "narrows the gap.",
        "The oversample design is not documented in the file; weights are used as supplied.",
    ], M, 1.85, W_IN - 2 * M, 4.6, size=32)
    return K


def fav_section(K):
    """Section: what goes with favorability toward Jews among Muslims (reads ../outputs/fav_results.pkl,
    written by run_favorability.py)."""
    R = pickle.load(open(OUT / "fav_results.pkl", "rb"))
    og = R["opinion_by_group"].set_index("group")
    a = R["adj"].set_index(["factor", "level"])
    sp = R["split"].set_index(["factor", "level"])
    r2 = R["r2"].set_index("domain")
    V, ST, IS, IV, CT = ("Views of other religious groups", "Stereotype level", "Opinion of Israel",
                         "Israel shapes view of Jews", "Contact with Jews")
    lv = list(sp.loc[ST].index)

    def pr(f, l):
        r = a.loc[(f, l)]
        return f"{r['PR_all']:.2f} ({r['lo_all']:.2f}–{r['hi_all']:.2f})"

    # section title
    K.new_slide("Blank", footer=False)
    K.image(block("bg_navy", W_IN, H_IN, NAVY, 0), 0, 0, W_IN, H_IN, fit=False)
    K.text("Part 2", 0.9, 1.75, 6, 30, ICE, F_BOLD)
    K.text("What goes with favorability\u2028toward Jews among Muslims?", 0.9, 2.3, 11.5, 80, WHITE, F_BOLD)
    K.text(f"Opinion of Jews (Q7A)  ·  Muslim respondents only (n = {R['n']})", 0.9, 4.6, 11.5, 36, ICE)
    K.notes("Exploratory section. Eleven candidate factors measured in the survey, grouped into six domains, plus "
            "demographics. Weighted throughout; same weights and variance method as Part 1.")

    # outcome + approach
    K.new_slide("Title Only")
    K.title("Most Muslims view Jews favorably; the rest split evenly between unfavorable and no rating",
            "Favorability toward Jews", size=42)
    cards = [(k, f"{og.loc['Muslim', k]:.0f}%", f"of Muslims\u2028({og.loc['Non-Muslim', k]:.0f}% of non-Muslims)")
             for k in ["Favorable", "Unfavorable", "No rating"]]
    cw, gap, y0, ch = 3.85, 0.3, 1.85, 2.3
    card = block("card_tint", cw, ch, TINT)
    for k, (lab, big, small) in enumerate(cards):
        x = M + k * (cw + gap)
        K.image(card, x, y0, cw, ch, fit=False)
        K.text(lab.upper(), x + 0.3, y0 + 0.25, cw - 0.6, 22, INK2, F_BOLD)
        K.text(big, x + 0.3, y0 + 0.6, cw - 0.6, 64, BLUE, F_BOLD)
        K.text(small, x + 0.3, y0 + 1.5, cw - 0.6, 24, INK)
    K.text("Outcome: favorable vs any other answer. 'No rating' = can't rate or don't recognize.\n"
           "Candidate factors: views of Christians, Hindus and Buddhists; stereotype level and Holocaust views; "
           "opinion of Israel and whether Israel shapes views of Jews; contact with Jews and main source of "
           "information; ethnic origin and religious attendance; feeling the need to hide being Muslim and opinion "
           "of Trump; plus age, sex, education, race/ethnicity and region.\n"
           "For each: % favorable, prevalence ratios adjusted for demographics and then for all factors together, "
           "and how much of the variation each domain accounts for.", M, 4.4, W_IN - 2 * M, 24, INK)
    K.notes("Weighted %. Prevalence ratios by marginal standardization from weighted logistic models, bootstrap CIs "
            "within strata (200 resamples). Explanatory power: weighted McFadden pseudo-R2.")

    # domains
    K.figure_slide("How Muslims rate other religious groups accounts for the most; stereotypes come second",
                   "figF1_fav_domains",
                   "Weighted McFadden pseudo-R². Light: the domain on its own. Dark: what the domain adds to a model "
                   "with every other domain. Right panel: Muslims who rated Jews either way.", "What accounts for it",
                   notes=f"Full model pseudo-R2 {R['r2_full']:.2f} (favorable vs not), {R['r2_raters_full']:.2f} "
                         f"(favorable vs unfavorable). Views of other religions alone {r2.loc['Views of other religions', 'alone']:.2f}; "
                         f"stereotypes and Holocaust {r2.loc['Stereotypes & Holocaust', 'alone']:.2f}; Israel "
                         f"{r2.loc['Israel', 'alone']:.2f}. Among raters, stereotypes matter as much as views of other "
                         "religions, because much of their effect is on unfavorable rather than no-rating answers.")

    # split
    K.figure_slide("Unfavorable views of Jews come with unfavorable views of other religions and with many "
                   "stereotypes", "figF3_fav_split",
                   "Weighted % of Muslims favorable, giving no rating, or unfavorable toward Jews, by each factor. "
                   "Segments under 7% unlabeled.", "Unfavorable vs no rating", top=1.75,
                   notes=f"Muslims unfavorable to at least one of Christians, Hindus, Buddhists: "
                         f"{sp.loc[(V, 'Unfavorable to one or more'), 'Unfavorable']:.0f}% unfavorable to Jews. Those "
                         f"who gave no rating for one of those groups: {sp.loc[(V, 'No rating for one or more'), 'No rating']:.0f}% "
                         f"gave no rating for Jews. Extreme stereotype level: "
                         f"{sp.loc[(ST, lv[-1]), 'Unfavorable']:.0f}% unfavorable. Never met a Jewish person: "
                         f"{sp.loc[(CT, 'Never met one'), 'Unfavorable']:.0f}% unfavorable.")

    # the 11 stereotype statements
    ia = R["item_adj"]
    it = ia[ia.level == "Probably true"].set_index("factor")
    isp = R["item_split"].set_index(["factor", "level"])
    order = R["item_order"]
    eq = R["item_equal"]
    lo_alone = it["PR_demo"].idxmin()
    for k, (fig, part) in enumerate([("figF4a_item_split", order[:6]), ("figF4b_item_split", order[6:])]):
        fav_t = [isp.loc[(f, "Probably true"), "Favorable"] for f in part]
        fav_f = [isp.loc[(f, "Probably false"), "Favorable"] for f in part]
        unf_t = [isp.loc[(f, "Probably true"), "Unfavorable"] for f in part]
        K.figure_slide(("Endorsing any one statement goes with lower favorability toward Jews" if k == 0 else
                        "Endorsers of the less common statements are more often unfavorable"),
                       fig,
                       f"Weighted % of Muslims favorable, giving no rating, or unfavorable toward Jews, by answer to each "
                       f"stereotype statement (Q8). Most-endorsed statements first. Segments under 7% unlabeled.",
                       f"Stereotype statements ({k + 1} of 2)", top=1.6,
                       notes=f"Favorable toward Jews: {min(fav_t):.0f}-{max(fav_t):.0f}% of those who say 'probably "
                             f"true' vs {min(fav_f):.0f}-{max(fav_f):.0f}% of those who say 'probably false'. Unfavorable "
                             f"among endorsers: {min(unf_t):.0f}-{max(unf_t):.0f}%. "
                             + ("The less common statements are endorsed mostly by people who endorse many statements, "
                                "so their endorsers are more often unfavorable. " if k == 1 else "")
                             + "'Don't know' answers go with giving no rating for Jews.")
    K.figure_slide("No single statement matters once the others are counted; the number endorsed does",
                   "figF5_item_forest",
                   "Prevalence ratio for being favorable toward Jews, 'probably true' vs 'probably false'. Open: each "
                   "statement in its own model. Filled: all 11 in one model. Both adjust for demographics. "
                   "% = Muslims endorsing.", "Which statements matter",
                   notes=f"Alone, every statement goes with lower favorability (ratios {it['PR_demo'].min():.2f} to "
                         f"{it['PR_demo'].max():.2f}; strongest: {lo_alone}). Together, the ratios move toward 1 and "
                         f"none is clearly different from the rest: test that all 11 have the same effect, "
                         f"chi2 = {eq[0]:.1f} on {eq[1]} df, p = {eq[2]:.2f}. Pseudo-R2 with demographics: "
                         f"{R['item_r2']['demographics']:.2f}; + stereotype level {R['item_r2']['stereotype level']:.2f}; "
                         f"+ all 11 statements (true / don't know) {R['item_r2']['11 items']:.2f}.")

    # forest
    K.figure_slide("After full adjustment, Israel and contact matter little", "figF2_fav_forest",
                   "Prevalence ratio for being favorable toward Jews, each level vs its reference. Open: adjusted for "
                   "demographics. Filled: also adjusted for all other factors. Lines: 95% bootstrap CI.",
                   "Adjusted associations: other religions and stereotypes hold up",
                   notes=f"Fully adjusted: unfavorable to another religion {pr(V, 'Unfavorable to one or more')}; no "
                         f"rating for another religion {pr(V, 'No rating for one or more')}; Extreme stereotypes "
                         f"{pr(ST, lv[-1])}; unfavorable to Israel {pr(IS, 'Unfavorable')}; Israel has a major influence "
                         f"{pr(IV, 'Major influence')}; never met a Jewish person {pr(CT, 'Never met one')}. Not shown: "
                         "ethnic origin, religious attendance and main source of information (no association). "
                         f"Trump-favorable Muslims were somewhat more favorable to Jews: {pr('Opinion of Trump', 'Favorable')}.")

    # takeaways
    K.new_slide("Title & Bullets")
    K.title("Favorability toward Jews tracks how Muslims see religious groups in general", "Part 2: summary")
    K.body([
        f"Favorable to Christians, Hindus and Buddhists: {sp.loc[(V, 'Favorable to all three'), 'Favorable']:.0f}% "
        f"favorable to Jews. Unfavorable to at least one: {sp.loc[(V, 'Unfavorable to one or more'), 'Favorable']:.0f}%.",
        f"Stereotypes matter at the high end: {min(sp.loc[(ST, l), 'Favorable'] for l in lv[:3]):.0f}–"
        f"{max(sp.loc[(ST, l), 'Favorable'] for l in lv[:3]):.0f}% favorable up to 5 stereotypes, "
        f"{sp.loc[(ST, lv[-1]), 'Favorable']:.0f}% at 9 or more. The number endorsed matters, not which ones.",
        f"Israel, contact and Holocaust views go with favorability on their own, but much less once the factors "
        f"above are held fixed. Unfavorable to Israel: adjusted ratio {a.loc[(IS, 'Unfavorable'), 'PR_all']:.2f}.",
        "Ethnic origin, religious attendance and main source of information show no association.",
        "Cross-sectional: these attitudes go together; the data cannot show which comes first.",
    ], M, 1.85, W_IN - 2 * M, 4.7, size=28)


def main():
    K = build_script()
    key = OUT / f"{NAME}.key"
    pdf = OUT / f"{NAME}_preview.pdf"
    img_dir = OUT / "figures" / "slides" / "deck_preview"
    if key.is_dir():
        shutil.rmtree(key)
    elif key.exists():
        key.unlink()
    script = K.render(key, pdf, img_dir)
    sp = OUT / "deck_build.applescript"
    sp.write_text(script, encoding="utf-8")
    print(f"Running {sp.name} in Keynote ({K.n} slides)...")
    subprocess.run(["osascript", str(sp)], check=True)
    print("Wrote", key)
    print("Wrote", pdf)


if __name__ == "__main__":
    main()
