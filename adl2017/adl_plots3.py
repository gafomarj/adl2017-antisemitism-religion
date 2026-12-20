"""
Figures for the three-group analysis (adl_three.py): Muslims (blue), Christians (teal) and respondents who
are neither (orange). Ratios compare Muslims and Christians with 'Neither'. Same style as adl_plots.
Palette checked with the dataviz validator (all checks pass; worst colour-blind separation dE 10).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import adl_plots as P
from adl_plots import AXIS, COMPARE, GRID, INK, INK2, _hgrid, _log_or_axis, _vgrid

C3 = {"Muslim": "#257de0", "Christian": "#0e8c7a", "Neither": "#f47230"}
G3 = ["Muslim", "Christian", "Neither"]
LAB = {"Muslim": "Muslims", "Christian": "Christians", "Neither": "Neither Muslim nor Christian"}
CMP = {"Muslim": "Muslims vs neither", "Christian": "Christians vs neither"}

# Which comparison the ratio figures draw. use_reference() switches it; the default is 'vs neither'.
CTX = {"groups": ["Muslim", "Christian"], "labels": dict(CMP), "long": "neither Muslim nor Christian",
       "short": "neither"}
REFS = {"Neither": {"groups": ["Muslim", "Christian"], "labels": dict(CMP), "long": "neither Muslim nor Christian",
                    "short": "neither"},
        "Christian": {"groups": ["Muslim"], "labels": {"Muslim": "Muslims vs Christians"}, "long": "Christians",
                      "short": "Christians"}}


# The write-up with both comparisons: Muslims vs non-Muslims (blue) and Muslims vs Christians (green)
REFS["Both"] = {"groups": ["vsN", "vsC"], "labels": {"vsN": "Muslims vs non-Muslims", "vsC": "Muslims vs Christians"},
                "colors": {"vsN": C3["Muslim"], "vsC": C3["Christian"]}, "long": "comparison group",
                "short": "comparison group", "pr_title": "a  Prevalence ratio, Muslims vs comparison group",
                "rd_label": "Percentage points (Muslim % minus comparison group %)",
                "or_xlabel": "Odds ratio, Muslims vs comparison group (log scale)"}


# Three comparisons together: vs non-Muslims (blue), vs Christians (green), vs all others (orange)
REFS["Three"] = dict(REFS["Both"], groups=["vsN", "vsC", "vsO"],
                     labels={"vsN": "Muslims vs non-Muslims", "vsC": "Muslims vs Christians",
                             "vsO": "Muslims vs all others"},
                     colors={"vsN": C3["Muslim"], "vsC": C3["Christian"], "vsO": C3["Neither"]},
                     factor_legend=True)

def use_reference(ref):
    CTX.clear()
    CTX.update(REFS[ref])


def _col(g):
    return CTX.get("colors", C3).get(g, C3.get(g, INK))


def S():
    return P._SCALE


# ---------------------------------------------------------------------------------------------
def _bars3(ax, dist, levels, ylabel, show_values=True):
    x = np.arange(len(levels))
    wd = 0.27
    for i, g in enumerate(G3):
        d = dist[dist["group"] == g].set_index("level").loc[levels]
        xs = x + (i - 1) * (wd + 0.015)
        ax.bar(xs, d["pct"], width=wd, color=C3[g], label=LAB[g], zorder=2)
        if "lo" in d and d["lo"].notna().all():
            ax.errorbar(xs, d["pct"], yerr=[d["pct"] - d["lo"], d["hi"] - d["pct"]], fmt="none", ecolor=INK,
                        elinewidth=0.7, capsize=1.5, zorder=3)
        if show_values:
            tops = d["hi"].fillna(d["pct"]) if "hi" in d else d["pct"]
            for xi, (v, t) in enumerate(zip(d["pct"], tops)):
                ax.text(xs[xi], t + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5 * S(), color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(levels)
    ax.set_ylabel(ylabel)
    _hgrid(ax)


def fig_distribution(dist, counts, levels, ranges, weighted=True):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.1, 1.25]})
    lab = "% of group" + (" (weighted)" if weighted else "")
    _bars3(axes[0], dist, levels, lab)
    axes[0].set_xticklabels([f"{l}\n({r})" for l, r in zip(levels, ranges)])
    axes[0].set_title("a  Antisemitism level")
    axes[0].set_ylim(0, max(dist["hi"].max(), dist["pct"].max()) * 1.15)
    ax = axes[1]
    x = np.arange(12)
    wd = 0.28
    for i, g in enumerate(G3):
        ax.bar(x + (i - 1) * (wd + 0.01), counts[g], width=wd, color=C3[g], label=LAB[g], zorder=2)
    ax.set_xticks(x)
    ax.set_xlabel("Number of stereotypes rated 'probably true' (0-11)")
    ax.set_ylabel(lab)
    ax.set_title("b  Stereotype count")
    _hgrid(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.99), frameon=False)
    return fig


def fig_items(item_pct):
    d = item_pct.sort_values("Muslim")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    y = np.arange(len(d))
    ax.hlines(y, d.min(axis=1), d.max(axis=1), color=GRID, linewidth=2.5, zorder=1)
    for g in G3:
        ax.scatter(d[g], y, s=40, color=C3[g], label=LAB[g], zorder=3, edgecolor="white", linewidth=1.1)
    for yi, v in enumerate(d["Muslim"]):
        ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=7 * S(), color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(d.index)
    ax.set_xlabel("% rating statement 'probably true' (weighted)")
    ax.set_xlim(0, min(100, d.max().max() + 10))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _vgrid(ax)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------
def _forest(ax, labels, series, log=True, lims=None, value_fmt=None):
    """Rows = labels (top to bottom). series: list of dicts with keys est/lo/hi (arrays aligned with labels),
    color, filled, label. Markers are offset within each row."""
    n = len(labels)
    y = np.arange(n)[::-1]
    k = len(series)
    offs = np.linspace(0.27, -0.27, k) if k > 1 else [0]
    for s, off in zip(series, offs):
        est, lo, hi = map(np.asarray, (s["est"], s["lo"], s["hi"]))
        kw = dict(mfc=s["color"] if s["filled"] else "white", mec=s["color"], color=s["color"])
        ax.errorbar(est, y + off, xerr=[est - lo, hi - est], fmt="o", ms=4.6, elinewidth=1.1, capsize=0,
                    zorder=3, label=s.get("label"), **kw)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    if log:
        allv = np.concatenate([np.asarray(s["lo"]) for s in series] + [np.asarray(s["hi"]) for s in series])
        lo_, hi_ = lims or (np.nanmin(allv) * 0.8, np.nanmax(allv) * 1.25)
        _log_or_axis(ax, lo_, hi_)
    else:
        ax.axvline(0, color=AXIS, lw=1, zorder=0)
        _vgrid(ax)


def _series(t, measure="RR", variants=(("unadj", "Unadjusted", False), ("adj", "Adjusted", True)), tabs=None,
            levels=None):
    """Four series (Muslim/Christian x two variants) from per-variant long tables (group, level, measure...)."""
    out = []
    for g in CTX["groups"]:
        for key, name, filled in variants:
            d = tabs[key]
            d = d[d["group"] == g].set_index("level").loc[levels]
            lo, hi = (f"{measure}_lo", f"{measure}_hi") if f"{measure}_lo" in d else ("CI_low", "CI_high")
            out.append(dict(est=d[measure], lo=d[lo], hi=d[hi], color=_col(g), filled=filled,
                            label=f"{CTX['labels'][g]}, {name.lower()}"))
    return out


def _legend(fig, variants, top=1.0):
    if CTX.get("factor_legend"):
        # factored: one entry per comparison (colour), one per variant (open/filled marker in grey)
        hd = [Line2D([], [], ls="-", lw=2, color=_col(g), label=CTX["labels"][g]) for g in CTX["groups"]]
        hd += [Line2D([], [], marker="o", ls="", color=INK, mfc=INK if filled else "white", mec=INK, label=name)
               for _, name, filled in variants]
        fig.legend(handles=hd, loc="lower center", ncol=len(hd), bbox_to_anchor=(0.5, top), frameon=False,
                   fontsize=8 * S(), handlelength=1.6, columnspacing=1.4)
        return
    hd = []
    for g in CTX["groups"]:
        for _, name, filled in variants:
            hd.append(Line2D([], [], marker="o", ls="-", color=_col(g), mfc=_col(g) if filled else "white", mec=_col(g),
                             label=f"{CTX['labels'][g]}, {name.lower()}"))
    fig.legend(handles=hd, loc="lower center", ncol=2, bbox_to_anchor=(0.5, top), frameon=False,
               fontsize=8 * S())


def fig_ratio_each(tabs, labels, levels, measure="RR", variants=(("unadj", "Unadjusted", False),
                                                                  ("adj", "Adjusted", True)), xlabel=None):
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    _forest(ax, labels, _series(None, measure, variants, tabs, levels))
    ax.set_xlabel(xlabel or (f"Prevalence ratio vs {CTX['long']} (log scale)" if measure == "RR"
                             else f"Odds ratio vs {CTX['long']} (log scale)"))
    fig.tight_layout()
    _legend(fig, variants)
    return fig


def fig_risk(unadj, adj, labels, levels):
    """(a) prevalence ratio, (b) difference in percentage points; Muslims and Christians vs neither."""
    tabs = {"unadj": unadj, "adj": adj}
    v = (("unadj", "Unadjusted", False), ("adj", "Adjusted", True))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    _forest(axes[0], labels, _series(None, "RR", v, tabs, levels))
    axes[0].set_xlabel("Prevalence ratio (log scale)")
    axes[0].set_title(CTX.get("pr_title", f"a  Prevalence ratio vs {CTX['short']}"))
    _forest(axes[1], labels, _series(None, "RD", v, tabs, levels), log=False)
    lim = max(abs(pd.concat([unadj, adj])["RD_lo"].min()), pd.concat([unadj, adj])["RD_hi"].max()) + 4
    axes[1].set_xlim(-lim, lim)
    axes[1].set_xlabel(CTX.get("rd_label", f"Percentage points (group % minus {CTX['short']} %)"))
    axes[1].set_title("b  Difference in percentage points")
    fig.tight_layout()
    _legend(fig, v)
    return fig


def fig_adjusted_distribution(obs, adj, levels):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    _bars3(axes[0], obs, levels, "% of group (weighted)")
    axes[0].set_title("a  Observed")
    _bars3(axes[1], adj, levels, "")
    axes[1].set_title("b  Adjusted for demographics (standardized)")
    axes[0].set_ylim(0, max(obs["hi"].max(), adj["hi"].max()) * 1.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.99), frameon=False)
    return fig


def fig_covariates(cov, covariates, refs, titles, est="RR", xlabel="Prevalence ratio (log scale), adjusted models",
                   extra_rows=(), group_rows=None, term_style=None):
    """group_rows replaces the default group rows; term_style maps term -> (colour, filled)."""
    term_style = term_style or {}
    """Every term of the adjusted models, one panel per level. Group terms coloured; covariates in ink."""
    lo_c, hi_c = (f"{est}_lo", f"{est}_hi") if f"{est}_lo" in cov else ("CI_low", "CI_high")
    levels = list(dict.fromkeys(cov["level"]))
    terms = list(dict.fromkeys(cov["term"]))
    rows = list(group_rows or [("Muslim (vs neither)", "Muslim"), ("Christian (vs neither)", "Christian")])
    rows += list(extra_rows)
    for c in covariates:
        rows.append((f"{c}  [ref: {refs[c]}]", None))
        rows += [("   " + t.split(": ", 1)[1], t) for t in terms if t.startswith(c + ": ")]
    n = len(rows)
    fig, axes = plt.subplots(1, len(levels), figsize=(1.75 * len(levels) + 1.9, 0.2 * n + 1.1), sharey=True)
    lo = max(0.07, cov[lo_c].min() * 0.8)
    hi = min(150, cov[hi_c].max() * 1.3)
    y = np.arange(n)[::-1]
    for ax, lev in zip(axes, levels):
        d = cov[cov["level"] == lev].set_index("term")
        for (lab, t), yy in zip(rows, y):
            if t is None or t not in d.index:
                continue
            r = d.loc[t]
            col, filled = term_style.get(t, (C3.get(t.split(" vs ")[0], INK), " vs " not in t))
            cl, ch = max(r[lo_c], lo * 1.08), min(r[hi_c], hi / 1.08)
            ax.errorbar(r[est], yy, xerr=[[r[est] - cl], [ch - r[est]]], fmt="o", ms=4, color=col, elinewidth=1,
                        capsize=0, zorder=3, mfc=col if filled else "white", mec=col)
            if r[lo_c] < cl:
                ax.plot(cl, yy, marker="<", ms=4, color=col, zorder=3)
            if r[hi_c] > ch:
                ax.plot(ch, yy, marker=">", ms=4, color=col, zorder=3)
        _log_or_axis(ax, lo, hi, sparse=True)
        ax.set_title(titles.get(lev, lev), fontsize=9 * S())
        ax.tick_params(axis="x", labelsize=7.5 * S())
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows])
    for lab in axes[0].get_yticklabels():
        tx = lab.get_text()
        if "[ref:" in tx or tx.startswith("Muslim") or tx.startswith("Christian"):
            lab.set_fontweight("bold")
            lab.set_color(INK)
    axes[0].tick_params(axis="y", length=0)
    fig.supxlabel(xlabel, fontsize=9 * S(), color=INK2)
    fig.tight_layout()
    return fig


def fig_panels(tab, panel_col, row_col, titles, est="RR", primary=None, xlabel="", ncol=None, open_rows=()):
    """One panel per value of panel_col (levels), rows = row_col (adjustment sets or specifications),
    Muslim and Christian estimates in each row. Dashed lines: the primary row's estimates."""
    lo_c, hi_c = (f"{est}_lo", f"{est}_hi") if f"{est}_lo" in tab else ("CI_low", "CI_high")
    panels = list(dict.fromkeys(tab[panel_col]))
    rows = list(dict.fromkeys(tab[row_col]))
    ncol = ncol or len(panels)
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.95 * ncol + 2.0, nrow * (0.3 * len(rows) + 0.9)),
                             sharey=True, squeeze=False)
    y = np.arange(len(rows))[::-1]
    for k, ax in enumerate(axes.flat):
        if k >= len(panels):
            ax.axis("off")
            continue
        p = panels[k]
        d = tab[(tab[panel_col] == p) & tab["group"].isin(CTX["groups"])]
        gs = CTX["groups"]
        for g, off in zip(gs, [0.14, -0.14] if len(gs) == 2 else [0.0]):
            dg = d[d["group"] == g].set_index(row_col).loc[rows]
            if primary is not None:
                ax.axvline(dg.loc[primary, est], color=_col(g), ls=(0, (2, 2)), lw=0.9, zorder=1)
            for yy, (r, v) in zip(y, dg.iterrows()):
                filled = r not in open_rows
                ax.errorbar(v[est], yy + off, xerr=[[v[est] - v[lo_c]], [v[hi_c] - v[est]]], fmt="o", ms=4.2,
                            mfc=_col(g) if filled else "white", mec=_col(g), color=_col(g), elinewidth=1, capsize=0,
                            zorder=3)
        _log_or_axis(ax, d[lo_c].min() * 0.85, d[hi_c].max() * 1.15, dense=True)
        ax.set_title(titles.get(p, p), fontsize=9 * S())
        ax.tick_params(axis="x", labelsize=7 * S())
        ax.set_yticks(y)
        ax.set_yticklabels(rows)
        ax.tick_params(axis="y", length=0)
    fig.supxlabel(xlabel, fontsize=9 * S(), color=INK2)
    hd = [Line2D([], [], marker="o", ls="-", color=_col(g), label=CTX["labels"][g]) for g in CTX["groups"]]
    fig.tight_layout()
    fig.legend(handles=hd, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.99), frameon=False)
    return fig


def fig_or_alt(tabs, ref_label):
    """Alternative comparisons (odds ratios): (a) multinomial vs lowest level, (b) at or above each level."""
    v = (("unadj", "Unadjusted", False), ("adj", "Adjusted", True))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, comp, ttl in [(axes[0], "vs_reference", f"a  Each level vs '{ref_label}' (multinomial)"),
                          (axes[1], "at_or_above", "b  At or above each level (binary)")]:
        t = {k: tabs[f"{comp}_{k}"] for k in ("unadj", "adj")}
        levels = list(dict.fromkeys(t["adj"]["level"]))
        labels = [f"{l} vs {ref_label}" for l in levels] if comp == "vs_reference" else levels
        _forest(ax, labels, _series(None, "OR", v, t, levels))
        ax.set_title(ttl)
        ax.set_xlabel(CTX.get("or_xlabel", f"Odds ratio vs {CTX['short']} (log scale)"))
    fig.tight_layout()
    _legend(fig, v)
    return fig
