"""Shared paths, data loading, weighting helpers and chart style for the ADL 2017 analysis.

Every figure / analysis script imports from here, so each one runs on its own:
    python figures/fig_age.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DATA_FILE = PROJECT_DIR / "ADL 2017 Combined File selected data PLAY.xlsx"
OUT_DIR = CODE_DIR / "output"
FIG_DIR = OUT_DIR / "figures"      # PNGs used in the deck
TAB_DIR = OUT_DIR / "tables"       # CSV of the exact numbers plotted / reported
CACHE = OUT_DIR / "rawdata.pkl"
for d in (FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

W = "InternationalTotalWeight"     # survey weight (mean 1 within each sample)
MAIN, MUSLIM = 5, 6                # COUNTRY_2017 codes: 5 = USA - Main, 6 = USA - Muslim
SAMPLES = [(MAIN, "General population"), (MUSLIM, "US Muslims")]

TF_ITEMS = ["TFISRAELLOYAL", "TFPOWERBUS", "TFPOWERINT", "TFHOLOCAUST", "TFDONTCARE",
            "TFCONTROLGLOBAL", "TFCONTROLUSA", "TFJBETTER", "TFCONTROLMEDIA", "TFWARRESP", "TFBEHAVE"]
AGE_LABELS = {1: "18–24", 2: "25–34", 3: "35–49", 4: "50–64", 5: "65+"}   # New_Age codes (6 = refused)


def load_data(use_cache=True):
    """Respondent-level data from the 'Rawdata' sheet.

    The sheet has a variable-name header row, a question-label row (dropped) and a few
    summary rows at the bottom (dropped by keeping only COUNTRY_2017 in {5, 6}).
    Returns 4,405 rows: 3,600 general-population + 805 Muslim-sample respondents.
    """
    if use_cache and CACHE.exists():
        return pd.read_pickle(CACHE)
    df = pd.read_excel(DATA_FILE, sheet_name="Rawdata", header=0, skiprows=[1])
    df = df.drop(columns="Variable")
    df = df[df["COUNTRY_2017"].isin([MAIN, MUSLIM])].copy()
    df["COUNTRY_2017"] = df["COUNTRY_2017"].astype(int)
    df.to_pickle(CACHE)
    return df


def split(df):
    """(general population, Muslim sample). Analyze separately: weights are per-sample."""
    return df[df.COUNTRY_2017 == MAIN], df[df.COUNTRY_2017 == MUSLIM]


def wpct(d, cond):
    """Weighted % of rows in d where boolean Series `cond` is True (None if no weight)."""
    wt = d[W]
    if wt.sum() == 0:
        return np.nan
    return 100 * np.average(cond.loc[d.index].astype(float), weights=wt)


def wmean(d, col):
    return np.average(d[col], weights=d[W])


def save_table(df, name):
    path = TAB_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


# ---------- chart style ----------
# Two-series palette validated for colour-vision deficiency (blue / orange).
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
GRAY, INK, INK2, GRID = "#b9b8b2", "#0b0b0b", "#52514e", "#ecebe7"
SAMPLE_COLORS = {MAIN: BLUE, MUSLIM: ORANGE}

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15, "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=1)
    ax.set_axisbelow(True)


def legend(ax, **kw):
    ax.legend(frameon=False, fontsize=14, **kw)


def save_fig(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(CODE_DIR)}")
    return path


def wci(d, cond):
    """Weighted % with an approximate 95% CI using Kish's effective sample size."""
    wt = d[W]
    if wt.sum() == 0:
        return np.nan, np.nan, np.nan
    p = np.average(cond.loc[d.index].astype(float), weights=wt)
    n_eff = wt.sum() ** 2 / (wt ** 2).sum()
    se = np.sqrt(p * (1 - p) / n_eff)
    return 100 * p, 100 * max(p - 1.96 * se, 0), 100 * min(p + 1.96 * se, 1)


# Region of origin, coded from the free-text ETHNICITY_USA_STRING (Muslim sample only).
ORIGIN_MAP = {"Arab": "Arab", "Lebanese": "Arab", "Syrian": "Arab", "Jordanian": "Arab", "Egyptian": "Arab",
              "Asian Indian": "South Asian", "Indian": "South Asian", "Bangladeshi": "South Asian",
              "Pakistani": "South Asian", "Afghan": "South Asian",
              "Somali": "Somali / African", "African": "Somali / African",
              "Iranian": "Iranian / Persian", "Persian": "Iranian / Persian"}


def muslim_recodes(U):
    """Collapsed subgroup variables for the Muslim sample. Unlisted codes (don't know / refused) become NaN."""
    U = U.copy()
    U["origin"] = U.ETHNICITY_USA_STRING.astype(str).str.strip().str.title().map(ORIGIN_MAP).fillna("Other / not recorded")
    U["race"] = U.CombRace_USAONLY.map({1: "White", 2: "Black", 4: "Asian", 3: "Other / DK", 5: "Other / DK", 6: "Other / DK"})
    U["age"] = U.New_Age.map(AGE_LABELS)
    U["gender"] = U.GENDER.map({1: "Men", 2: "Women"})
    U["educ"] = U.ED_Age2.map({1: "0–12 yrs", 2: "13–15 yrs", 3: "16–17 yrs", 4: "18+ yrs"})
    U["attend"] = U.RELATTEND.map({1: "Daily", 2: "Weekly or more", 3: "Weekly or more", 4: "Monthly or less", 5: "Monthly or less", 6: "Never"})
    U["contact"] = U.JEWINTERACT.map({1: "Often", 2: "Often", 3: "Rarely", 4: "Rarely", 5: "Rarely", 6: "Never met a Jew"})
    U["jinfo"] = U.JEWINFO.map({1: "Television", 4: "Internet", 6: "Other people", 3: "Newspapers"})
    U["free"] = U.USMUS_PRACTICEISLAM.map({1: "Completely free", 2: "Some limits", 3: "Not free"})
    U["hide"] = U.USMUS_HIDEMUSLIM.map({1: "Yes", 2: "No"})
    U["lesssafe"] = U.USMUS_TRUMPLESSSAFE.map({1: "Agree", 2: "Agree", 3: "Disagree", 4: "Disagree"})
    U["extreme"] = U.USMUS_ISLAMEXTREMECONCERN.map({1: "Very", 2: "Somewhat", 3: "Not very / not at all", 4: "Not very / not at all"})
    U["trump"] = U.USMUS_TRUMPPOP.map({1: "Favorable", 2: "Favorable", 3: "Unfavorable", 4: "Unfavorable"})
    U["israelinf"] = U.ISRAELINF.map({1: "Major", 2: "Minor", 3: "None"})
    U["idx6"] = U.Index6Plus == 1
    U["israel_unf"] = U.ISRAELPOP == 2
    return U


# ---------- two-row subgroup grid (general population over Muslims), shared by the ADL and Pew scripts ----------
def subgroup_grid(samples, panels, outcome, ylab, name, weight=W, note_extra=""):
    """samples: [(label, DataFrame, colour)], drawn as rows. panels: [(title, column, [(category label, [codes])])].
    outcome: function DataFrame -> boolean Series. Every group is drawn and labelled with its unweighted n.
    Writes output/figures/<name>.png and output/tables/<name>.csv; returns the table."""
    def wp(d, cond):
        return 100 * np.average(cond.astype(float), weights=d[weight]) if len(d) and d[weight].sum() > 0 else np.nan
    rows = []
    for sname, D, _ in samples:
        for title, col, cats in panels:
            for lab, codes in cats:
                g = D[D[col].isin(codes)]
                rows.append(dict(sample=sname, panel=title.replace("\n", " "), variable=col, category=lab.replace("\n", " "),
                                 codes=str(codes), n=len(g), pct=wp(g, outcome(g))))
    t = pd.DataFrame(rows); save_table(t, name)

    fig, axs = plt.subplots(2, len(panels), figsize=(22, 8.0), sharey="row",
                            gridspec_kw={"width_ratios": [len(c) for _, _, c in panels], "hspace": 0.6, "wspace": 0.28})
    for r, (sname, D, color) in enumerate(samples):
        overall = wp(D, outcome(D))
        ymax = min(np.ceil(t[t["sample"] == sname].pct.max() * 1.35 / 10) * 10, 118)   # headroom for labels; ticks stop at 100
        for c, (title, col, cats) in enumerate(panels):
            ax = axs[r, c]
            sub = t[(t["sample"] == sname) & (t.panel == title.replace("\n", " "))]
            for i, (_, row) in enumerate(sub.iterrows()):
                if row.n == 0: continue
                ax.bar(i, row.pct, 0.7, color=color)
                ax.text(i, row.pct + ymax * 0.015, f"{row.n:,}", ha="center", va="bottom", fontsize=9.5, color=INK2,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
                ax.text(i, row.pct + ymax * 0.085, f"{row.pct:.0f}%", ha="center", va="bottom", fontsize=12.5)
            ax.axhline(overall, color=INK2, ls=":", lw=1)
            ax.set_xticks(range(len(cats))); ax.set_xticklabels([l for l, _ in cats], fontsize=11)
            ax.set_xlim(-0.6, len(cats) - 0.4); ax.set_ylim(0, ymax); grid(ax, "y")
            ax.set_yticks([v for v in ax.get_yticks() if 0 <= v <= min(ymax, 100)])
            ax.set_title(title, fontsize=13.5, color=INK2, pad=8)
            if c: ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        axs[r, 0].set_ylabel(ylab, fontsize=13)
        axs[r, 0].annotate(f"{sname}  (n = {len(D):,}; overall {overall:.0f}%, dotted line)", xy=(0, 1), xycoords="axes fraction",
                           xytext=(-50, 42), textcoords="offset points", fontsize=15, fontweight="bold", color=color, ha="left")
    fig.text(0.1, 0.0, "Weighted %. Small gray number above each bar = unweighted n for that group; treat groups under 50 with "
             "caution. Each row has its own scale." + note_extra, fontsize=11.5, color=INK2)
    save_fig(fig, name)
    return t
