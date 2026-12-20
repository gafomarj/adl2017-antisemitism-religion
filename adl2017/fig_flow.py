"""
Participant flow diagram (PRISMA/STROBE style) for the ADL 2017 data: rows in the delivered Excel file ->
respondents -> the three analysis groups -> the two comparisons -> the complete-answer subset used in Table C4.
Every count is computed from the data. Writes ../outputs/figures/writeup3/figS_flow.png and ../outputs/figures/figS_flow.pdf.

Run from code/:  ../.venv/bin/python fig_flow.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import adl_core as A
import adl_plots as P
import adl_three as T
from adl_plots import INK, INK2
from adl_plots3 import C3
from run_all import DATA, OUT

LINE = "#8c8c8c"
STAGE = "#eef1f5"


def counts():
    sheets = {}
    for s, sh in A.SAMPLE_SHEETS.items():
        d = pd.read_excel(DATA, sheet_name=sh)
        kept = pd.to_numeric(d["COUNTRY_2017"], errors="coerce").isin([5, 6])
        bad = d[~kept]
        n_label = int((bad["Variable"] == "Label").sum())
        sheets[s] = dict(sheet=sh, rows=len(d), kept=int(kept.sum()), label=n_label, other=len(bad) - n_label)
    df = T.build_three(A.load_raw(str(DATA)))
    rel = df.loc[df["group3"] == "Neither", "Religion (Q68)"].value_counts()
    dk = (df[list(A.TF_ITEMS)] == 3).any(axis=1)
    g = df["group3"].value_counts()
    miss = int(df[A.MAIN_COVARIATES].isna().any(axis=1).sum() + df[list(A.TF_ITEMS)].isna().any(axis=1).sum())
    return dict(sheets=sheets, n=len(df), g=g, rel=rel, miss=miss,
                over=int(((df["group3"] == "Muslim") & (df["sample"] == "Oversample")).sum()),
                moved=int(df["moved"].sum()),
                complete=df[~dk]["group3"].value_counts(), dk=df[dk]["group3"].value_counts())


def box(ax, x, y, w, h, title, body=(), edge=LINE, fill="white", dashed=False, tsize=8, bsize=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", lw=0.9, ec=edge,
                                fc=fill, ls=(0, (3, 2)) if dashed else "-", zorder=2))
    lines = [(title, True)] + [(b, False) for b in body]
    step = 0.16
    top = y + h / 2 + step * (len(lines) - 1) / 2
    for i, (t, bold) in enumerate(lines):
        ax.text(x + w / 2, top - i * step, t, ha="center", va="center", fontsize=tsize if bold else bsize,
                fontweight="bold" if bold else "normal", color=INK if bold else INK2, zorder=3)


def arrow(ax, p0, p1, dashed=False):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=LINE,
                                 ls=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=1))


def line(ax, xs, ys):
    ax.plot(xs, ys, color=LINE, lw=0.9, zorder=1, solid_capstyle="butt")


def stage(ax, y0, y1, label):
    ax.add_patch(FancyBboxPatch((0.02, y0), 0.3, y1 - y0, boxstyle="round,pad=0,rounding_size=0.05", lw=0,
                                fc=STAGE, zorder=0))
    ax.text(0.17, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=7.5, fontweight="bold",
            color=INK2)


def draw(c):
    P.set_style()
    W, H = 6.9, 8.3
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    gs, os_ = c["sheets"]["General"], c["sheets"]["Oversample"]
    cx = 2.55  # main column centre
    rx, rw = 4.75, 2.1  # side boxes

    # data as delivered
    stage(ax, 6.35, 8.2, "Data file")
    box(ax, 0.5, 7.4, 1.95, 0.72, "General population sample", [f"sheet '{gs['sheet']}'", f"{gs['rows']:,} rows"])
    box(ax, 2.65, 7.4, 1.95, 0.72, "Muslim oversample", [f"sheet '{os_['sheet']}'", f"{os_['rows']:,} rows"])
    line(ax, [1.475, 1.475], [7.4, 7.15])
    line(ax, [3.625, 3.625], [7.4, 7.15])
    line(ax, [1.475, 3.625], [7.15, 7.15])
    arrow(ax, (cx, 7.15), (cx, 6.95))
    box(ax, 1.3, 6.5, 2.5, 0.45, f"Rows read: {gs['rows'] + os_['rows']:,}")
    n_lab, n_oth = gs["label"] + os_["label"], gs["other"] + os_["other"]
    box(ax, rx, 5.85, rw, 0.62, f"Removed: {n_lab + n_oth} rows, not respondents",
        [f"{n_lab} column-label rows (one per sheet)", f"{n_oth} sample-count rows (footer)"])
    line(ax, [cx, cx], [6.5, 5.6])
    arrow(ax, (cx, 6.16), (rx, 6.16))
    arrow(ax, (cx, 5.6), (cx, 5.55))

    # respondents
    stage(ax, 4.05, 6.3, "Respondents")
    box(ax, 1.0, 4.95, 3.1, 0.6, f"Respondents: {c['n']:,}",
        [f"general sample {gs['kept']:,}  ·  Muslim oversample {os_['kept']:,}"])
    box(ax, rx, 4.12, rw, 0.78, f"Excluded for missing data: {c['miss']}",
        ["refused age, education or race kept", "as their own category; 'don't know' on a",
         "statement counted as not endorsing it"], bsize=6.6)
    line(ax, [cx, cx], [4.95, 3.85])
    arrow(ax, (cx, 4.51), (rx, 4.51))

    # groups
    stage(ax, 2.45, 4.0, "Groups (Q68)")
    gx = [0.5, 2.6, 4.7]
    gw, gy, gh = 1.95, 2.5, 1.05
    centres = [x + gw / 2 for x in gx]
    line(ax, [centres[0], centres[-1]], [3.85, 3.85])
    for xc in centres:
        arrow(ax, (xc, 3.85), (xc, gy + gh))
    g, rel = c["g"], c["rel"]
    tint = {k: v + "14" for k, v in C3.items()}
    box(ax, gx[0], gy, gw, gh, f"Muslims  n = {g['Muslim']:,}",
        [f"oversample {c['over']:,}", f"general sample {c['moved']}*"], edge=C3["Muslim"], fill=tint["Muslim"])
    box(ax, gx[1], gy, gw, gh, f"Christians  n = {g['Christian']:,}", ["general sample"],
        edge=C3["Christian"], fill=tint["Christian"])
    short = {"None/atheist/agnostic": "no religion", "DK/refused": "DK/refused", "Other": "other",
             "Jewish": "Jewish", "Buddhist": "Buddhist", "Hindu": "Hindu"}
    rr = [f"{short[k]} {int(v):,}" for k, v in rel.items() if v > 0]
    body = ["  ·  ".join(rr[i:i + 2]) for i in range(0, len(rr), 2)]
    box(ax, gx[2], gy, gw, gh, f"All others  n = {g['Neither']:,}", ["general sample"] + body, edge=C3["Neither"],
        fill=tint["Neither"], bsize=6.8)

    # comparisons
    stage(ax, 1.35, 2.4, "Comparisons")
    nonm = g["Christian"] + g["Neither"]
    box(ax, 0.5, 1.45, 2.95, 0.62, "Muslims vs non-Muslims",
        [f"{g['Muslim']:,} vs {nonm:,} (Christians + all others)"])
    box(ax, 3.7, 1.45, 2.95, 0.62, "Muslims vs Christians", [f"{g['Muslim']:,} vs {g['Christian']:,}"])

    # complete-answer subset
    stage(ax, 0.42, 1.3, "Sensitivity")
    for xc, k in zip(gx, ["Muslim", "Christian", "Neither"]):
        box(ax, xc, 0.5, gw, 0.66, f"Answered all 11: {c['complete'][k]:,}",
            [f"{c['dk'][k]:,} with any 'don't know'", "or refused (Table C4)"], edge=C3[k], dashed=True,
            bsize=6.8)
    ax.text(0.5, 0.25, f"* General-sample respondents who gave Muslim as their religion (Q68); analysed as Muslims, "
            "weight 1.", fontsize=6.8, color=INK2, va="center")
    return fig


if __name__ == "__main__":
    c = counts()
    fig = draw(c)
    (OUT / "figures" / "writeup3").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "writeup3" / "figS_flow.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "figures" / "figS_flow.pdf", bbox_inches="tight", pad_inches=0.04)
    print({k: (v if not hasattr(v, "to_dict") else v.to_dict()) for k, v in c.items()})
