"""
Figures for the ADL 2017 analysis. Each function returns a matplotlib Figure.
Colors: Muslims = blue, non-Muslims = orange (fixed by entity across all figures).
OR plots: filled dark marker = primary estimate (adjusted / weighted),
open gray marker = comparison estimate (unadjusted / unweighted).
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

GROUP_COLORS = {"Muslim": "#257de0", "Non-Muslim": "#f47230"}
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
COMPARE = "#9a9a9a"


_SCALE = 1.0


def set_style(scale: float = 1.0):
    """scale > 1 enlarges all text (used for slide versions of the figures)."""
    global _SCALE
    _SCALE = scale
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9 * scale,
        "axes.titlesize": 10 * scale,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9 * scale,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8.5 * scale,
        "ytick.labelsize": 8.5 * scale,
        "legend.frameon": False,
        "legend.fontsize": 8.5 * scale,
        "figure.dpi": 110,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "text.color": INK,
    })


def _hgrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _vgrid(ax):
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _log_or_axis(ax, lo, hi, dense=False, sparse=False):
    ax.set_xscale("log")
    if dense:  # narrow ranges: use 1-2-3-5 style ticks
        base = [1, 1.5, 2, 3, 5, 7]
        cand = sorted({b * 10 ** e for b in base for e in range(-2, 3)})
        ticks = [t for t in cand if lo <= t <= hi]
        if len(ticks) > 6:
            ticks = ticks[::2]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(lo, hi)
        if lo < 1 < hi:
            ax.axvline(1, color=AXIS, linewidth=1, zorder=0)
        _vgrid(ax)
        return
    if sparse:          # narrow panels: decades only
        cand = [0.01, 0.1, 1, 10, 100]
    elif hi / lo > 300:   # very wide range: 1-3-10 ticks keep labels apart
        cand = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300]
    else:
        cand = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200]
    ticks = [t for t in cand if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(lo, hi)
    ax.axvline(1, color=AXIS, linewidth=1, zorder=0)
    _vgrid(ax)


def _bar_pair(ax, dist, levels, ylabel, show_values=True):
    x = np.arange(len(levels))
    width = 0.38
    for i, g in enumerate(["Non-Muslim", "Muslim"]):
        d = dist[dist["group"] == g].set_index("level").loc[levels]
        xs = x + (i - 0.5) * (width + 0.02)
        ax.bar(xs, d["pct"], width=width, color=GROUP_COLORS[g], label=g, zorder=2)
        if d["lo"].notna().all():
            ax.errorbar(xs, d["pct"], yerr=[d["pct"] - d["lo"], d["hi"] - d["pct"]],
                        fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
        if show_values:
            for xi, (v, top) in enumerate(zip(d["pct"], d["hi"].fillna(d["pct"]))):
                ax.text(xs[xi], top + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5 * _SCALE, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(levels)
    ax.set_ylabel(ylabel)
    _hgrid(ax)


def fig_distribution(dist: pd.DataFrame, df: pd.DataFrame, ranges: list, weighted=True):
    """(a) % in each antisemitism level by group, (b) full 0-11 distribution."""
    levels = list(df["as_level"].cat.categories)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    _bar_pair(ax, dist, levels, "% of group" + (" (weighted)" if weighted else ""))
    ax.set_xticklabels([f"{l}\n({r})" for l, r in zip(levels, ranges)])
    ax.set_title("a  Antisemitism level")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(dist["hi"].max(), dist["pct"].max()) * 1.15)

    ax = axes[1]
    w = df["weight"] if weighted else pd.Series(1.0, index=df.index)
    x = np.arange(12)
    width = 0.4
    for i, g in enumerate(["Non-Muslim", "Muslim"]):
        d = df[df["group"] == g]
        ww = w[d.index]
        pct = [100 * ww[d["as_index"] == k].sum() / ww.sum() for k in x]
        ax.bar(x + (i - 0.5) * (width + 0.02), pct, width=width, color=GROUP_COLORS[g], label=g, zorder=2)
    ax.set_xticks(x)
    ax.set_xlabel("Number of stereotypes rated 'probably true' (0-11)")
    ax.set_ylabel("% of group" + (" (weighted)" if weighted else ""))
    ax.set_title("b  Stereotype count")
    _hgrid(ax)
    fig.tight_layout()
    return fig


def fig_items(item_pct: pd.DataFrame):
    """Dot plot: % rating each stereotype 'probably true', by group.
    item_pct: index = item label, columns = ['Non-Muslim', 'Muslim'] (percent)."""
    d = item_pct.sort_values("Muslim")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    y = np.arange(len(d))
    ax.hlines(y, d.min(axis=1), d.max(axis=1), color=GRID, linewidth=2.5, zorder=1)
    for g in ["Non-Muslim", "Muslim"]:
        ax.scatter(d[g], y, s=42, color=GROUP_COLORS[g], label=g, zorder=3,
                   edgecolor="white", linewidth=1.2)
    for yi, (a, b) in enumerate(zip(d["Non-Muslim"], d["Muslim"])):
        ax.text(b + 1.5, yi, f"{b:.0f}%", va="center", fontsize=7.5 * _SCALE, color=INK2)
        ax.text(a - 1.5, yi, f"{a:.0f}%", va="center", ha="right", fontsize=7.5 * _SCALE, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(d.index)
    ax.set_xlabel("% rating statement 'probably true' (weighted)")
    ax.set_xlim(-9, min(100, d.max().max() + 12))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _vgrid(ax)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def _or_dots(ax, labels, est_a, est_b, name_a, name_b, lo, hi):
    """Two estimates per row: a = comparison (open gray), b = primary (filled ink)."""
    y = np.arange(len(labels))[::-1]
    off = 0.14
    for est, yy, kw, name in [(est_a, y + off, dict(mfc="white", mec=COMPARE, color=COMPARE), name_a),
                              (est_b, y - off, dict(mfc=INK, mec=INK, color=INK), name_b)]:
        ax.errorbar(est["OR"], yy, xerr=[est["OR"] - est["CI_low"], est["CI_high"] - est["OR"]],
                    fmt="o", ms=6, elinewidth=1.2, capsize=0, label=name, zorder=3, **kw)
        for xv, yv, hv in zip(est["OR"], yy, est["CI_high"]):
            ax.text(min(hv * 1.12, hi * 0.97), yv, f"{xv:.2f}" if xv < 1 else f"{xv:.1f}", va="center", fontsize=7.5 * _SCALE,
                    color=kw["mec"] if name == name_a else INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    _log_or_axis(ax, lo, hi)
    ax.set_xlabel("Odds ratio, Muslims vs non-Muslims (log scale)")


OR_XLABEL = ("Odds ratio, Muslims vs non-Muslims (log scale)\n"
             "< 1: Muslims less likely to be at this level;  > 1: more likely")
RR_XLABEL = ("Prevalence ratio, Muslims vs non-Muslims (log scale)\n"
             "< 1: Muslims less likely to be at this level;  > 1: more likely")


def fig_or_each(a: pd.DataFrame, b: pd.DataFrame, labels: list, name_a="Unadjusted", name_b="Adjusted",
                title=None, xlabel=OR_XLABEL):
    """Main OR figure: odds of being AT each level (vs any other level), Muslims vs non-Muslims.
    a = comparison estimates (open gray), b = primary estimates (filled)."""
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    allv = pd.concat([a, b])
    lo = allv["CI_low"].min() * 0.7
    hi = allv["CI_high"].max() * 2.0
    _or_dots(ax, labels, a, b, name_a, name_b, lo, hi)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 0.985), frameon=False)
    return fig


def fig_risk(unadj: pd.DataFrame, adj: pd.DataFrame, labels: list):
    """Headline figure. (a) prevalence ratio, (b) difference in percentage points;
    unadjusted (open gray) and adjusted (filled) for each level."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5), sharey=True)
    ua, aa = [t.rename(columns={"RR": "OR", "RR_lo": "CI_low", "RR_hi": "CI_high"}) for t in (unadj, adj)]
    allv = pd.concat([ua, aa])
    _or_dots(axes[0], labels, ua, aa, "Unadjusted", "Adjusted", allv["CI_low"].min() * 0.7,
             allv["CI_high"].max() * 2.0)
    axes[0].set_xlabel("Prevalence ratio (log scale)")
    axes[0].set_title("a  Prevalence ratio, Muslims vs non-Muslims")
    ax = axes[1]
    y = np.arange(len(labels))[::-1]
    off = 0.14
    for t, yy, kw in [(unadj, y + off, dict(mfc="white", mec=COMPARE, color=COMPARE)),
                      (adj, y - off, dict(mfc=INK, mec=INK, color=INK))]:
        ax.errorbar(t["RD"], yy, xerr=[t["RD"] - t["RD_lo"], t["RD_hi"] - t["RD"]], fmt="o", ms=6,
                    elinewidth=1.2, capsize=0, zorder=3, **kw)
        for xv, yv, hv in zip(t["RD"], yy, t["RD_hi"]):
            ax.text(hv + 1.2, yv, f"{xv:+.0f}", va="center", fontsize=7.5 * _SCALE, color=kw["mec"])
    ax.axvline(0, color=AXIS, linewidth=1, zorder=0)
    lim = max(abs(unadj["RD_lo"].min()), abs(adj["RD_lo"].min()), unadj["RD_hi"].max(), adj["RD_hi"].max()) + 6
    ax.set_xlim(-lim, lim)
    _vgrid(ax)
    ax.set_xlabel("Percentage points (Muslim % minus non-Muslim %)")
    ax.set_title("b  Difference in percentage points")
    ax.tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 0.985), frameon=False)
    return fig


def fig_or_alt(res: dict, name_a="Unadjusted", name_b="Adjusted", key_a="unadjusted", key_b="adjusted",
               ref_label="None"):
    """Alternative comparisons: (a) multinomial, each level vs the lowest; (b) at or above each level."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    allv = pd.concat([res[f"{m}_{k}"] for m in ("vs_reference", "at_or_above") for k in (key_a, key_b)])
    lo = max(0.5, allv["CI_low"].min() * 0.7)
    hi = allv["CI_high"].max() * 2.2
    a, b = res[f"vs_reference_{key_a}"], res[f"vs_reference_{key_b}"]
    _or_dots(axes[0], [f"{l} vs {ref_label}" for l in a["level"]], a, b, name_a, name_b, lo, hi)
    axes[0].set_title(f"a  Each level vs '{ref_label}' (multinomial)")
    a, b = res[f"at_or_above_{key_a}"], res[f"at_or_above_{key_b}"]
    _or_dots(axes[1], list(a["level"]), a, b, name_a, name_b, lo, hi)
    axes[1].set_title("b  At or above each level (binary)")
    h, l = axes[1].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 0.985), frameon=False)
    return fig


def fig_adjusted_distribution(raw_dist: pd.DataFrame, adj_dist: pd.DataFrame, levels: list):
    """Observed vs model-adjusted (standardized) % in each level."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
    _bar_pair(axes[0], raw_dist, levels, "% of group (weighted)")
    axes[0].set_title("a  Observed")
    _bar_pair(axes[1], adj_dist, levels, "")
    axes[1].set_title("b  Adjusted for demographics (standardized)")
    axes[1].legend(loc="upper right")
    top = max(raw_dist["hi"].max(), adj_dist["hi"].max())
    axes[0].set_ylim(0, top * 1.15)
    fig.tight_layout()
    return fig


def fig_covariates(cov_or: pd.DataFrame, covariates: list, refs: dict,
                   xlabel="Odds ratio (log scale), adjusted models"):
    """Forest plot: every term in the adjusted multinomial model, one panel per level."""
    levels = list(dict.fromkeys(cov_or["level"]))
    terms = list(dict.fromkeys(cov_or["term"]))
    # build row list with headers
    rows = []  # (label, term or None)
    rows.append(("Muslim (vs non-Muslim)", "Muslim"))
    for c in covariates:
        rows.append((f"{c}  [ref: {refs[c]}]", None))
        for t in terms:
            if t.startswith(c + ": "):
                rows.append(("   " + t.split(": ", 1)[1], t))
    n = len(rows)
    fig, axes = plt.subplots(1, len(levels), figsize=(1.75 * len(levels) + 1.9, 0.2 * n + 1.1), sharey=True)
    # axis limits: clip very wide intervals at 0.1 / 100 and mark them with an arrow
    lo = max(0.07, cov_or["CI_low"].min() * 0.8)
    hi = min(150, cov_or["CI_high"].max() * 1.3)
    y = np.arange(n)[::-1]
    for ax, lev in zip(axes, levels):
        d = cov_or[cov_or["level"] == lev].set_index("term")
        for (lab, t), yy in zip(rows, y):
            if t is None or t not in d.index:
                continue
            r = d.loc[t]
            col = GROUP_COLORS["Muslim"] if t == "Muslim" else INK
            cl, ch = max(r["CI_low"], lo * 1.08), min(r["CI_high"], hi / 1.08)
            ax.errorbar(r["OR"], yy, xerr=[[r["OR"] - cl], [ch - r["OR"]]],
                        fmt="o", ms=4, color=col, elinewidth=1, capsize=0, zorder=3)
            if r["CI_low"] < cl:
                ax.plot(cl, yy, marker="<", ms=4, color=col, zorder=3)
            if r["CI_high"] > ch:
                ax.plot(ch, yy, marker=">", ms=4, color=col, zorder=3)
        _log_or_axis(ax, lo, hi, sparse=True)
        ax.set_title(cov_or.attrs.get("titles", {}).get(lev, lev), fontsize=9 * _SCALE)
        ax.tick_params(axis="x", labelsize=7.5 * _SCALE)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows])
    for lab in axes[0].get_yticklabels():
        if "[ref:" in lab.get_text() or lab.get_text().startswith("Muslim"):
            lab.set_fontweight("bold")
            lab.set_color(INK)
    axes[0].tick_params(axis="y", length=0)
    fig.supxlabel(xlabel, fontsize=9 * _SCALE, color=INK2)
    fig.tight_layout()
    return fig


def fig_confounding(conf: pd.DataFrame, xlabel="Odds ratio, Muslims vs non-Muslims (log scale)"):
    """Muslim OR at each level across adjustment sets."""
    levels = list(dict.fromkeys(conf["level"]))
    models = list(dict.fromkeys(conf["model"]))
    fig, axes = plt.subplots(1, len(levels), figsize=(1.75 * len(levels) + 1.9, 0.27 * len(models) + 1.2),
                             sharey=True)
    # note: each panel has its own x-range so shifts within a level are visible
    y = np.arange(len(models))[::-1]
    for ax, lev in zip(axes, levels):
        d = conf[conf["level"] == lev].set_index("model").loc[models]
        lo, hi = d["CI_low"].min() * 0.85, d["CI_high"].max() * 1.15
        unadj = d.loc["Unadjusted", "OR"]
        full = d.loc["Fully adjusted", "OR"]
        ax.axvline(unadj, color=COMPARE, linestyle=(0, (2, 2)), linewidth=0.9, zorder=1)
        ax.axvline(full, color=INK, linestyle=(0, (2, 2)), linewidth=0.9, zorder=1)
        for yy, (m, r) in zip(y, d.iterrows()):
            if m == "Unadjusted":
                kw = dict(mfc="white", mec=COMPARE, color=COMPARE)
            elif m == "Fully adjusted":
                kw = dict(mfc=INK, mec=INK, color=INK)
            else:
                kw = dict(mfc=GROUP_COLORS["Muslim"], mec=GROUP_COLORS["Muslim"], color=GROUP_COLORS["Muslim"])
            ax.errorbar(r["OR"], yy, xerr=[[r["OR"] - r["CI_low"]], [r["CI_high"] - r["OR"]]],
                        fmt="o", ms=5, elinewidth=1, capsize=0, zorder=3, **kw)
        _log_or_axis(ax, lo, hi, dense=True)
        ax.set_title(conf.attrs.get("titles", {}).get(lev, lev), fontsize=9 * _SCALE)
        ax.tick_params(axis="x", labelsize=7.5 * _SCALE)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(models)
    axes[0].tick_params(axis="y", length=0)
    fig.supxlabel(xlabel, fontsize=9 * _SCALE, color=INK2)
    fig.tight_layout()
    return fig


def fig_sensitivity(sens: pd.DataFrame, primary: str, xlabel="Adjusted odds ratio, Muslims vs non-Muslims (log scale)"):
    """Adjusted Muslim OR per level under alternative specifications (2 x 3 grid)."""
    levels = list(dict.fromkeys(sens["level"]))
    specs = list(dict.fromkeys(sens["spec"]))
    ncol = 3
    nrow = int(np.ceil(len(levels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, nrow * (0.3 * len(specs) + 0.9)), sharey=True)
    axes = np.atleast_2d(axes)
    y = np.arange(len(specs))[::-1]
    for k, ax in enumerate(axes.flat):
        if k >= len(levels):
            ax.axis("off")
            continue
        lev = levels[k]
        d = sens[sens["level"] == lev].set_index("spec").loc[specs]
        lo, hi = d["CI_low"].min() * 0.85, d["CI_high"].max() * 1.15
        ax.axvline(d.loc[primary, "OR"], color=INK, linestyle=(0, (2, 2)), linewidth=0.9, zorder=1)
        for yy, (s, r) in zip(y, d.iterrows()):
            kw = dict(mfc=INK, mec=INK, color=INK) if s == primary else dict(mfc="white", mec=INK2, color=INK2)
            ax.errorbar(r["OR"], yy, xerr=[[r["OR"] - r["CI_low"]], [r["CI_high"] - r["OR"]]],
                        fmt="o", ms=5, elinewidth=1, capsize=0, zorder=3, **kw)
        _log_or_axis(ax, lo, hi, dense=True)
        ax.set_title(sens.attrs.get("titles", {}).get(lev, lev), fontsize=9 * _SCALE)
        ax.tick_params(axis="x", labelsize=7.5 * _SCALE)
        ax.set_yticks(y)
        ax.set_yticklabels(specs)
        ax.tick_params(axis="y", length=0)
    fig.supxlabel(xlabel, fontsize=9 * _SCALE, color=INK2)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Favorability toward Jews among Muslims (adl_fav.py)
# ---------------------------------------------------------------------------
OPINION_COLORS = {"Favorable": "#1f8a70", "No rating": "#c9c9c9", "Unfavorable": "#c2452d"}


def fig_fav_domains(r2_main: pd.DataFrame, r2_raters: pd.DataFrame | None, titles=("Favorable vs not", "Raters only")):
    """Pseudo-R2 by domain: alone (light) and unique contribution in the full model (dark).
    r2_raters=None draws one panel."""
    panels = [r2_main] if r2_raters is None else [r2_main, r2_raters]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels) + (1.6 if len(panels) == 1 else 0), 3.7),
                             sharey=True, squeeze=False)
    axes = axes[0]
    order = r2_main.sort_values("alone")["domain"].tolist()
    y = np.arange(len(order))
    shades = [("#9cc3ee", GROUP_COLORS["Muslim"]), ("#f9c6a8", GROUP_COLORS["Non-Muslim"])]
    for (light, dark), ax, r, ttl in zip(shades, axes, panels, titles):
        r = r.set_index("domain").loc[order]
        ax.barh(y + 0.19, r["alone"], height=0.36, color=light, label="Domain alone", zorder=2)
        ax.barh(y - 0.19, r["unique"], height=0.36, color=dark,
                label="Unique share in the full model", zorder=2)
        for yy, a, u in zip(y, r["alone"], r["unique"]):
            ax.text(a + 0.006, yy + 0.19, f"{a:.2f}", va="center", fontsize=7.5 * _SCALE, color=INK2)
            ax.text(u + 0.006, yy - 0.19, f"{u:.2f}", va="center", fontsize=7.5 * _SCALE, color=INK)
        ax.set_yticks(y, order)
        ax.set_xlim(0, max(pp["alone"].max() for pp in panels) * 1.18)
        ax.set_title(ttl)
        ax.set_xlabel("McFadden pseudo-R² (weighted)")
        _vgrid(ax)
        ax.tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.06))
    fig.tight_layout()
    return fig


def _fav_forest_ax(ax, adj, factors, n_rows, lo_lim, hi_lim):
    rows = []
    for f in factors:
        rows.append(("head", f, None))
        for _, r in adj[adj.factor == f].iterrows():
            rows.append(("lev", r["level"], r))
    ys = np.arange(n_rows)[::-1][:len(rows)]
    labels = []
    for y, (kind, lab, r) in zip(ys, rows):
        if kind == "head":
            labels.append(lab)
            continue
        labels.append("    " + lab + ("  (ref.)" if r["ref"] else ""))
        if r["ref"] is True:
            ax.plot(1, y, marker="|", color=INK2, ms=7)
            continue
        for est, lo, hi, dy, kw in [
            (r["PR_demo"], r["lo_demo"], r["hi_demo"], 0.17, dict(mfc="white", mec=COMPARE, color=COMPARE)),
            (r["PR_all"], r["lo_all"], r["hi_all"], -0.17,
             dict(mfc=GROUP_COLORS["Muslim"], mec=GROUP_COLORS["Muslim"], color=GROUP_COLORS["Muslim"]))]:
            ax.plot([max(lo, lo_lim), min(hi, hi_lim)], [y + dy] * 2, lw=1.4, color=kw["color"], zorder=2)
            if lo < lo_lim:
                ax.plot(lo_lim, y + dy, marker="<", ms=5, color=kw["color"], zorder=3)
            ax.plot(est, y + dy, "o", ms=5.2, mfc=kw["mfc"], mec=kw["mec"], mew=1.3, zorder=3)
    ax.set_yticks(ys, labels)
    for t, (kind, _, _) in zip(ax.get_yticklabels(), rows):
        if kind == "head":
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.set_ylim(-0.7, n_rows - 0.3)
    _log_or_axis(ax, lo_lim, hi_lim, dense=True)
    _vgrid(ax)
    ax.tick_params(axis="y", length=0)


def fig_fav_forest(adj: pd.DataFrame, columns: list, lims=(0.25, 1.6), xlabel="Prevalence ratio (log scale)"):
    """Prevalence ratios for being favorable toward Jews, each level vs its factor's reference.
    columns: list of factor lists, one per panel. Open gray: adjusted for demographics only.
    Filled blue: also adjusted for every other factor."""
    counts = [sum(1 + (adj.factor == f).sum() for f in col) for col in columns]
    n_rows = max(counts)
    h = 0.2 * n_rows + 1.0
    fig, axes = plt.subplots(1, len(columns), figsize=(5.2 * len(columns), h))
    for ax, col in zip(np.atleast_1d(axes), columns):
        _fav_forest_ax(ax, adj, col, n_rows, *lims)
        ax.set_xlabel(xlabel)
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], marker="o", ls="-", color=COMPARE, mfc="white", mec=COMPARE, label="Adjusted for demographics"),
          Line2D([], [], marker="o", ls="-", color=GROUP_COLORS["Muslim"], mfc=GROUP_COLORS["Muslim"],
                 label="Adjusted for demographics and all other factors")]
    fig.legend(handles=hd, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0 + 0.3 / h))
    fig.tight_layout(w_pad=2.5)
    return fig


def fig_fav_split(split: pd.DataFrame, factors: list, titles: dict | None = None, ncols: int = 1,
                  width=None, row_h=0.36, level_names: dict | None = None, col_headers: list | None = None):
    """100% stacked bars: favorable / no rating / unfavorable toward Jews at each level of each factor.
    With ncols=2 the factors fill a grid row by row; panels in a row share a bar height."""
    titles = titles or {}
    grid = [factors[i:i + ncols] for i in range(0, len(factors), ncols)]
    row_n = [max(len(split[split.factor == f]) for f in r) for r in grid]
    level_names = level_names or {}
    width = width or (9.6 if ncols == 1 else 13.5)
    fig = plt.figure(figsize=(width, row_h * sum(row_n) + 0.6 * len(grid) + 0.4))
    gs = fig.add_gridspec(len(grid), ncols, height_ratios=row_n)
    axes = []
    for i, (r, nmax) in enumerate(zip(grid, row_n)):
        for j, f in enumerate(r):
            ax = fig.add_subplot(gs[i, j])
            axes.append(ax)
            d = split[split.factor == f].iloc[::-1]
            y = np.arange(len(d)) + (nmax - len(d))
            left = np.zeros(len(d))
            for k in ["Favorable", "No rating", "Unfavorable"]:
                v = d[k].to_numpy()
                ax.barh(y, v, left=left, height=0.72, color=OPINION_COLORS[k], edgecolor="white", linewidth=1.5,
                        label=k, zorder=2)
                for yy, l0, vv in zip(y, left, v):
                    if vv >= 7:
                        ax.text(l0 + vv / 2, yy, f"{vv:.0f}", ha="center", va="center", fontsize=7.8 * _SCALE,
                                color="white" if k != "No rating" else INK, fontweight="bold")
                left += v
            ax.set_yticks(y, [f"{level_names.get(l, l)}  (n={n})" for l, n in zip(d["level"], d["n"])])
            ax.set_ylim(-0.5, nmax - 0.5)
            ax.set_xlim(0, 100)
            ax.set_title(titles.get(f, f), fontsize=9 * _SCALE)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            last = i == len(grid) - 1
            ax.set_xticks([0, 25, 50, 75, 100] if last else [])
            if last:
                ax.set_xlabel("Weighted %, by opinion of Jews")
            else:
                ax.spines["bottom"].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2.5)
    if col_headers:
        top = max(a.get_position().y1 for a in axes)
        for j, hd in enumerate(col_headers):
            pos = axes[j].get_position()
            fig.text((pos.x0 + pos.x1) / 2, top + 0.045, hd, ha="center", va="bottom", fontsize=10 * _SCALE,
                     fontweight="bold", color=list(GROUP_COLORS.values())[j])
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.55, top + 0.075))
    else:
        fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.03))
    return fig


def fig_item_forest(adj: pd.DataFrame, order: list, endorse: dict, width: float = 11):
    """Prevalence ratio for being favorable toward Jews, 'probably true' vs 'probably false', per statement.
    Open gray: each statement alone (plus demographics). Filled blue: all 11 statements together."""
    d = adj[adj.level == "Probably true"].set_index("factor").loc[order]
    n = len(d)
    fig, ax = plt.subplots(figsize=(width, 0.3 * n + 1.2))
    ys = np.arange(n)[::-1]
    for y, (name, r) in zip(ys, d.iterrows()):
        for est, lo, hi, dy, kw in [
            (r["PR_demo"], r["lo_demo"], r["hi_demo"], 0.15, dict(mfc="white", mec=COMPARE, color=COMPARE)),
            (r["PR_all"], r["lo_all"], r["hi_all"], -0.15,
             dict(mfc=GROUP_COLORS["Muslim"], mec=GROUP_COLORS["Muslim"], color=GROUP_COLORS["Muslim"]))]:
            ax.plot([lo, hi], [y + dy] * 2, lw=1.4, color=kw["color"], zorder=2)
            ax.plot(est, y + dy, "o", ms=5.5, mfc=kw["mfc"], mec=kw["mec"], mew=1.3, zorder=3)
    ax.set_yticks(ys, [f"{k}  ({endorse[k]:.0f}%)" for k in d.index])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 1.25)
    ax.xaxis.set_major_locator(FixedLocator([0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axvline(1, color=AXIS, linewidth=1, zorder=0)
    _vgrid(ax)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Prevalence ratio for being favorable toward Jews,\n'probably true' vs 'probably false' (log scale)")
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], marker="o", ls="-", color=COMPARE, mfc="white", mec=COMPARE,
                 label="Each statement alone (+ demographics)"),
          Line2D([], [], marker="o", ls="-", color=GROUP_COLORS["Muslim"], mfc=GROUP_COLORS["Muslim"],
                 label="All 11 statements together (+ demographics)")]
    fig.legend(handles=hd, loc="upper center", ncol=1 if width < 9 else 2,
               bbox_to_anchor=(0.5, 1.0 + (0.5 if width < 9 else 0.3) / (0.3 * n + 1.2)))
    fig.tight_layout()
    return fig



# ---------------------------------------------------------------------------
# Simple figures for the favorability write-up
# ---------------------------------------------------------------------------
HIGHLIGHT = "#0e3d7e"


def fig_religion_bars(rel: pd.DataFrame, highlight="Jews"):
    """Weighted % of Muslims favorable toward each religious group, with 95% CI."""
    d = rel.sort_values("Favorable")
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    y = np.arange(len(d))
    cols = [HIGHLIGHT if g == highlight else "#84b9f3" for g in d["group"]]
    ax.barh(y, d["Favorable"], height=0.62, color=cols, zorder=2)
    ax.errorbar(d["Favorable"], y, xerr=[d["Favorable"] - d["lo"], d["hi"] - d["Favorable"]], fmt="none",
                ecolor=INK2, elinewidth=0.9, capsize=2.5, zorder=3)
    for yy, (_, r) in zip(y, d.iterrows()):
        ax.text(r["hi"] + 1.2, yy, f"{r['Favorable']:.0f}%", va="center", fontsize=9 * _SCALE,
                fontweight="bold" if r["group"] == highlight else "normal", color=INK)
        ax.text(101, yy, f"{r['Unfavorable']:.0f}%  /  {r['No rating']:.0f}%", va="center", ha="left",
                fontsize=8 * _SCALE, color=INK2)
    ax.text(101, len(d) - 0.35, "Unfavorable / no rating", fontsize=7.5 * _SCALE, color=INK2, va="bottom")
    ax.set_yticks(y, d["group"])
    for t in ax.get_yticklabels():
        if t.get_text() == highlight:
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("% of Muslims with a favorable opinion (weighted)")
    ax.tick_params(axis="y", length=0)
    _vgrid(ax)
    fig.tight_layout()
    return fig


def fig_fav_bars(labels, pct, n, overall, xlabel, title=None, size=(6.6, 2.6), pct2=None, n2=None, overall2=None):
    """Vertical bars: weighted % favorable toward Jews in each category. With pct2 (non-Muslims), paired bars
    (Muslims blue, non-Muslims orange); otherwise one series with the overall mean as a dashed line."""
    fig, ax = plt.subplots(figsize=size)
    x = np.arange(len(labels))
    series = [(pct, n, "Muslim")] + ([(pct2, n2, "Non-Muslim")] if pct2 is not None else [])
    wd = 0.62 if len(series) == 1 else 0.38
    for k, (v_, n_, g) in enumerate(series):
        xs = x if len(series) == 1 else x + (k - 0.5) * (wd + 0.02)
        ax.bar(xs, v_, width=wd, color=GROUP_COLORS[g], label=g + "s", zorder=2)
        for xx, v in zip(xs, v_):
            ax.text(xx, v + 1.5, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=(9 if len(series) == 1 else 8) * _SCALE, color=INK,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=4)
    if len(series) == 1:
        ax.hlines(overall, -0.5, len(labels) - 0.5, color=INK2, lw=0.9, ls="--", zorder=1)
        ax.set_xlim(-0.5, len(labels) - 0.5 + 0.9)
        ax.text(len(labels) - 0.42, overall, f"All\nMuslims\n{overall:.0f}%", ha="left", va="center",
                fontsize=8 * _SCALE, color=INK2)
        ax.set_xticks(x, [f"{l}\n(n = {k})" for l, k in zip(labels, n)])
    else:
        ax.set_xticks(x, [f"{l}\n(n = {a}; {b:,})" for l, a, b in zip(labels, n, n2)])
        ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.16))
        if overall is not None:
            ax.set_xlim(-0.5, len(labels) - 0.5 + 1.05)
            xe = len(labels) - 0.5
            lines = [(overall, "Muslim", "All Muslims"), (overall2, "Non-Muslim", "All non-Muslims")]
            for val, g, lab in lines:
                if val is None:
                    continue
                ax.hlines(val, -0.5, xe, color=GROUP_COLORS[g], lw=1.0, ls="--", zorder=1)
            # labels: the lower line's label below it, the higher line's label above it
            (lo_v, lo_g, lo_l), (hi_v, hi_g, hi_l) = sorted([l for l in lines if l[0] is not None])
            ax.text(xe + 0.06, lo_v - 1, f"{lo_l} {lo_v:.0f}%", ha="left", va="top", fontsize=7.5 * _SCALE, color=INK2)
            ax.text(xe + 0.06, hi_v + 1, f"{hi_l} {hi_v:.0f}%", ha="left", va="bottom", fontsize=7.5 * _SCALE,
                    color=INK2)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("% favorable toward Jews")
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    _hgrid(ax)
    fig.tight_layout()
    return fig


def fig_ovr_simple(ovr: pd.DataFrame, factors: list, titles: dict | None = None, lims=(0.1, 2.5)):
    """One-vs-rest prevalence ratios (fully adjusted), one marker per category.
    Blue: 95% CI excludes 1. Gray: it does not."""
    titles = titles or {}
    rows = []
    for f in factors:
        rows.append(("head", titles.get(f, f), None))
        for _, r in ovr[ovr.factor == f].iterrows():
            rows.append(("lev", r["level"], r))
    n = len(rows)
    fig, ax = plt.subplots(figsize=(6.6, 0.2 * n + 0.9))
    ys = np.arange(n)[::-1]
    labels = []
    lo_lim, hi_lim = lims
    for y, (kind, lab, r) in zip(ys, rows):
        if kind == "head":
            labels.append(lab)
            continue
        labels.append(f"    {lab}  (n = {r['n']})")
        sig = r["lo"] > 1 or r["hi"] < 1
        c = GROUP_COLORS["Muslim"] if sig else COMPARE
        ax.plot([max(r["lo"], lo_lim), min(r["hi"], hi_lim)], [y, y], lw=1.5, color=c, zorder=2)
        if r["lo"] < lo_lim:
            ax.plot(lo_lim, y, marker="<", ms=5, color=c, zorder=3)
        ax.plot(r["PR"], y, "o", ms=5.5, color=c, zorder=3)
    ax.set_yticks(ys, labels)
    for t, (kind, _, _) in zip(ax.get_yticklabels(), rows):
        if kind == "head":
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xscale("log")
    ax.set_xlim(lo_lim, hi_lim)
    ticks = [t for t in [0.1, 0.2, 0.5, 0.75, 1, 1.5, 2] if lo_lim <= t <= hi_lim]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axvline(1, color=AXIS, lw=1, zorder=0)
    _vgrid(ax)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Prevalence ratio: favorable toward Jews in this category vs all other categories\n"
                  "(adjusted for demographics and every other factor; log scale)")
    fig.tight_layout()
    return fig


def fig_religion_pair(rel: pd.DataFrame, order=None, highlight="Jews", fade=0.45):
    """Weighted % favorable toward each religious group, Muslims vs non-Muslims, with 95% CI.
    Groups ordered by the Muslim percentage; the Muslim bar for `highlight` is solid, all other bars faded."""
    m = rel[rel.group == "Muslim"].set_index("religion")
    order = order or list(m["Favorable"].sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    x = np.arange(len(order))
    wd = 0.36
    for k, g in enumerate(["Muslim", "Non-Muslim"]):
        d = rel[rel.group == g].set_index("religion").loc[list(order)]
        xs = x + (k - 0.5) * (wd + 0.03)
        for xx, (rg, r) in zip(xs, d.iterrows()):
            solid = g == "Muslim" and rg == highlight
            ax.bar(xx, r["Favorable"], width=wd, color=GROUP_COLORS[g], alpha=1 if solid else fade, zorder=2,
                   label=g + "s" if rg == order[0] else None)
            ax.errorbar(xx, r["Favorable"], yerr=[[r["Favorable"] - r["lo"]], [r["hi"] - r["Favorable"]]], fmt="none",
                        ecolor=INK2, elinewidth=0.8, capsize=2, zorder=3)
            ax.text(xx, r["hi"] + 1.5, f"{r['Favorable']:.0f}", ha="center", va="bottom", fontsize=8 * _SCALE,
                    color=INK, fontweight="bold" if solid else "normal")
    ax.set_xticks(x, [f"Opinion of\n{g}" for g in order])
    for t in ax.get_xticklabels():
        if t.get_text().endswith(highlight):
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("% favorable")
    leg = ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
    for h in leg.legend_handles:
        h.set_alpha(1)
    _hgrid(ax)
    fig.tight_layout()
    return fig


def fig_pair_bars(split: pd.DataFrame, panels: list, labels: dict | None = None, titles: dict | None = None):
    """% favorable toward Jews by category, Muslims vs non-Muslims side by side; one panel per factor."""
    labels, titles = labels or {}, titles or {}
    fig, axes = plt.subplots(1, len(panels), figsize=(6.8, 3.0), sharey=True,
                             gridspec_kw={"width_ratios": [len(split[(split.factor == f) & (split.group == "Muslim")])
                                                           for f in panels]})
    wd = 0.38
    for ax, f in zip(np.atleast_1d(axes), panels):
        lv = list(split[(split.factor == f) & (split.group == "Muslim")]["level"])
        x = np.arange(len(lv))
        for k, g in enumerate(["Muslim", "Non-Muslim"]):
            d = split[(split.factor == f) & (split.group == g)].set_index("level").loc[lv]
            xs = x + (k - 0.5) * (wd + 0.02)
            ax.bar(xs, d["Favorable"], width=wd, color=GROUP_COLORS[g], label=g + "s", zorder=2)
            for xx, v in zip(xs, d["Favorable"]):
                ax.text(xx, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5 * _SCALE, color=INK)
        ax.set_xticks(x, [labels.get(l, l) for l in lv])
        ax.set_title(titles.get(f, f), fontsize=9 * _SCALE)
        ax.set_ylim(0, 108)
        _hgrid(ax)
    np.atleast_1d(axes)[0].set_ylabel("% favorable toward Jews")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return fig


def fig_ovr_compare(ovr: pd.DataFrame, factors: list, titles: dict | None = None, lims=(0.1, 2.5),
                    xlabel=None):
    """Fully adjusted one-vs-rest prevalence ratios, Muslims (blue) and non-Muslims (orange) on one axis."""
    titles = titles or {}
    rows = []
    for f in factors:
        rows.append(("head", titles.get(f, f), None))
        for lev in ovr[(ovr.factor == f) & (ovr.group == "Muslim")]["level"]:
            rows.append(("lev", lev, ovr[(ovr.factor == f) & (ovr.level == lev)].set_index("group")))
    n = len(rows)
    fig, ax = plt.subplots(figsize=(6.6, 0.24 * n + 1.0))
    ys = np.arange(n)[::-1]
    lo_lim, hi_lim = lims
    for y, (kind, lab, r) in zip(ys, rows):
        if kind == "head":
            continue
        for g, dy in [("Muslim", 0.14), ("Non-Muslim", -0.14)]:
            if g not in r.index:
                continue
            e = r.loc[g]
            c = GROUP_COLORS[g]
            ax.plot([max(e["lo"], lo_lim), min(e["hi"], hi_lim)], [y + dy] * 2, lw=1.4, color=c, zorder=2)
            if e["lo"] < lo_lim:
                ax.plot(lo_lim, y + dy, marker="<", ms=4.5, color=c, zorder=3)
            ax.plot(e["PR"], y + dy, "o", ms=4.8, color=c, zorder=3)
    ax.set_yticks(ys, [lab if k == "head" else "    " + lab for k, lab, _ in rows])
    for t, (kind, _, _) in zip(ax.get_yticklabels(), rows):
        if kind == "head":
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xscale("log")
    ax.set_xlim(lo_lim, hi_lim)
    ax.xaxis.set_major_locator(FixedLocator([t for t in [0.1, 0.2, 0.5, 0.75, 1, 1.5, 2] if lo_lim <= t <= hi_lim]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axvline(1, color=AXIS, lw=1, zorder=0)
    _vgrid(ax)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel or ("Prevalence ratio: favorable toward Jews in this category vs all other categories\n"
                             "(adjusted for demographics and the other factors; log scale)"))
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], marker="o", color=GROUP_COLORS[g], label=g + "s") for g in ["Muslim", "Non-Muslim"]]
    fig.legend(handles=hd, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0 + 0.25 / (0.24 * n + 1.0)))
    fig.tight_layout()
    return fig



def fig_item_forest_compare(items: pd.DataFrame, order: list, endorse: dict, endorse2: dict, width=7.0):
    """'Probably true' vs any other answer, per statement. Open: statement alone; filled: all 11 together.
    Blue: Muslims; orange: non-Muslims. items has columns group, factor, PR_alone, lo_alone, hi_alone, PR_all, ..."""
    n = len(order)
    fig, ax = plt.subplots(figsize=(width, 0.5 * n + 1.3))
    ys = np.arange(n)[::-1]
    offs = [("Muslim", "alone", 0.27), ("Muslim", "all", 0.09), ("Non-Muslim", "alone", -0.09),
            ("Non-Muslim", "all", -0.27)]
    for y, name in zip(ys, order):
        for g, kind, dy in offs:
            r = items[(items.group == g) & (items.factor == name)].iloc[0]
            c = GROUP_COLORS[g]
            ax.plot([r[f"lo_{kind}"], r[f"hi_{kind}"]], [y + dy] * 2, lw=1.2, color=c, zorder=2,
                    alpha=0.55 if kind == "alone" else 1)
            ax.plot(r[f"PR_{kind}"], y + dy, "o", ms=4.6, mfc="white" if kind == "alone" else c, mec=c, mew=1.2,
                    zorder=3)
    ax.set_yticks(ys, [f"{k}\n({endorse[k]:.0f}% Muslims, {endorse2[k]:.0f}% non-Muslims)" for k in order])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xscale("log")
    ax.set_xlim(0.45, 1.3)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axvline(1, color=AXIS, linewidth=1, zorder=0)
    _vgrid(ax)
    ax.tick_params(axis="y", length=0, labelsize=7.5 * _SCALE)
    ax.set_xlabel("Prevalence ratio for being favorable toward Jews,\n'probably true' vs any other answer (log scale)")
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], marker="o", ls="-", color=GROUP_COLORS[g], mfc="white" if k == "alone" else GROUP_COLORS[g],
                 label=f"{g}s, {'statement alone' if k == 'alone' else 'all 11 together'}")
          for g in ["Muslim", "Non-Muslim"] for k in ["alone", "all"]]
    fig.legend(handles=hd, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0 + 0.55 / (0.5 * n + 1.3)))
    fig.tight_layout()
    return fig



def fig_items_alone(items: pd.DataFrame, wording: dict, endorse: dict, endorse2: dict, width=5.6):
    """Prevalence ratio for being favorable toward Jews, 'probably true' vs any other answer, each statement in
    its own model (with demographics). Muslims blue, non-Muslims orange. Rows sorted by the Muslim ratio."""
    m = items[items.group == "Muslim"].set_index("factor")
    order = list(m["PR"].sort_values().index)
    n = len(order)
    fig, ax = plt.subplots(figsize=(width, 0.52 * n + 1.1))
    ys = np.arange(n)[::-1]
    for y, name in zip(ys, order):
        for g, dy in [("Muslim", 0.12), ("Non-Muslim", -0.12)]:
            r = items[(items.group == g) & (items.factor == name)].iloc[0]
            c = GROUP_COLORS[g]
            ax.plot([r["lo"], r["hi"]], [y + dy] * 2, lw=1.4, color=c, zorder=2)
            ax.plot(r["PR"], y + dy, "o", ms=5, color=c, zorder=3)
    import textwrap
    ax.set_yticks(ys, ["\n".join(textwrap.wrap(wording[k], 38)) +
                       f"\n({endorse[k]:.0f}% of Muslims, {endorse2[k]:.0f}% of non-Muslims agree)" for k in order])
    for t in ax.get_yticklabels():
        t.set_fontstyle("italic")
        t.set_fontsize(7.6 * _SCALE)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 1.05)
    ax.xaxis.set_major_locator(FixedLocator([0.6, 0.7, 0.8, 0.9, 1]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axvline(1, color=AXIS, linewidth=1, zorder=0)
    _vgrid(ax)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Prevalence ratio for being favorable toward Jews,\n'probably true' vs any other answer (log scale)")
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], marker="o", color=GROUP_COLORS[g], label=g + "s") for g in ["Muslim", "Non-Muslim"]]
    fig.legend(handles=hd, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.0 + 0.3 / (0.52 * n + 1.1)))
    fig.tight_layout()
    return fig


def fig_items_two_panel(prs: pd.DataFrame, pct: pd.DataFrame, wording: dict, endorse: dict, endorse2: dict,
                        overall: dict, width=4.7, wrap=50):
    """One row per statement, sorted by % of Muslims who agree that are favorable toward Jews (high to low).
    Left: prevalence ratio for being favorable toward Jews, agree vs any other answer (each statement alone).
    Right: % favorable toward Jews among those who agree, with 95% CI; dashed lines = all respondents.
    Muslims blue, non-Muslims orange."""
    import textwrap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    order = list(pct[pct.group == "Muslim"].sort_values("pct", ascending=False)["factor"])
    n = len(order)
    h = 0.44 * n + 1.3
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(width, h), sharey=True,
                                   gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.08})
    ys = np.arange(n)[::-1]
    offs = [("Muslim", 0.15), ("Non-Muslim", -0.15)]
    for y, name in zip(ys, order):
        for g, dy in offs:
            c = GROUP_COLORS[g]
            r = prs[(prs.group == g) & (prs.factor == name)].iloc[0]
            axl.plot([r["lo"], r["hi"]], [y + dy] * 2, lw=1.3, color=c, zorder=2)
            axl.plot(r["PR"], y + dy, "o", ms=4.6, color=c, zorder=3)
            q = pct[(pct.group == g) & (pct.factor == name)].iloc[0]
            axr.barh(y + dy, q["pct"], height=0.28, color=c, zorder=2)
            axr.errorbar(q["pct"], y + dy, xerr=[[q["pct"] - q["lo"]], [q["hi"] - q["pct"]]], fmt="none",
                         ecolor=INK2, elinewidth=0.8, capsize=1.8, zorder=3)
            axr.text(2, y + dy, f"{q['pct']:.0f}%", va="center", ha="left", fontsize=6.8 * _SCALE,
                     color="white", fontweight="bold", zorder=4)
    labels = ["\n".join(textwrap.wrap(wording[k], wrap)) +
              f"\nAgree: {endorse[k]:.0f}% of Muslims, {endorse2[k]:.0f}% of non-Muslims" for k in order]
    axl.set_yticks(ys, labels)
    for t in axl.get_yticklabels():
        t.set_fontstyle("italic")
        t.set_fontsize(7.4 * _SCALE)
    axl.set_ylim(-0.6, n - 0.4)
    axl.set_xscale("log")
    axl.set_xlim(0.6, 1.05)
    axl.xaxis.set_major_locator(FixedLocator([0.6, 0.7, 0.8, 0.9, 1]))
    axl.xaxis.set_minor_locator(NullLocator())
    axl.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axl.axvline(1, color=AXIS, linewidth=1, zorder=0)
    axl.set_xlabel("Prevalence ratio, agree vs not\n(log scale; below 1 = less favorable)")
    axr.set_xlim(0, 108)
    axr.set_xticks([0, 25, 50, 75, 100])
    axr.set_xlabel("% favorable toward Jews\namong those who agree")
    for g in ["Muslim", "Non-Muslim"]:
        axr.axvline(overall[g], color=GROUP_COLORS[g], lw=1.0, ls="--", zorder=1)
    for ax in (axl, axr):
        _vgrid(ax)
        ax.tick_params(axis="y", length=0)
    axr.spines["left"].set_visible(False)
    hd = [Patch(color=GROUP_COLORS["Muslim"], label="Muslims"),
          Patch(color=GROUP_COLORS["Non-Muslim"], label="Non-Muslims"),
          Line2D([], [], color=GROUP_COLORS["Muslim"], ls="--", label=f"All Muslims {overall['Muslim']:.0f}%"),
          Line2D([], [], color=GROUP_COLORS["Non-Muslim"], ls="--",
                 label=f"All non-Muslims {overall['Non-Muslim']:.0f}%")]
    fig.subplots_adjust(top=1 - 0.35 / h, bottom=0.75 / h)
    top = axl.get_position().y1
    fig.legend(handles=hd, loc="lower center", ncol=2, bbox_to_anchor=(0.5, top + 0.005), fontsize=7.5 * _SCALE,
               columnspacing=1.2, handlelength=1.6)
    return fig


def fig_ovr_panels(panels: list, factors: list, titles: dict | None = None, lims=(0.05, 2.5), width=6.9,
                   row_h=0.15):
    """One-vs-rest prevalence ratios for every factor, in side-by-side panels that share rows.
    panels: [(DataFrame with group/factor/level/PR/lo/hi, panel title), ...]. Muslims blue, non-Muslims orange;
    a group missing for a factor is simply not drawn."""
    from matplotlib.lines import Line2D
    titles = titles or {}
    base = panels[0][0]
    rows = []
    for f in factors:
        rows.append(("head", titles.get(f, f), f))
        for lev in base[(base.factor == f) & (base.group == "Muslim")]["level"]:
            rows.append(("lev", lev, f))
    n = len(rows)
    h = row_h * n + 1.2
    fig, axes = plt.subplots(1, len(panels), figsize=(width, h), sharey=True, gridspec_kw={"wspace": 0.06})
    ys = np.arange(n)[::-1]
    lo_lim, hi_lim = lims
    for ax, (df, ttl) in zip(axes, panels):
        for y, (kind, lev, f) in zip(ys, rows):
            if kind == "head":
                ax.axhspan(y - 0.5, y + 0.5, color="#f3f3f3", zorder=0, lw=0)
                continue
            for g, dy in [("Muslim", 0.17), ("Non-Muslim", -0.17)]:
                r = df[(df.group == g) & (df.factor == f) & (df.level == lev)]
                if r.empty:
                    continue
                r = r.iloc[0]
                c = GROUP_COLORS[g]
                ax.plot([max(r["lo"], lo_lim), min(r["hi"], hi_lim)], [y + dy] * 2, lw=1.1, color=c, zorder=2)
                if r["lo"] < lo_lim:
                    ax.plot(lo_lim, y + dy, marker="<", ms=3.5, color=c, zorder=3)
                ax.plot(r["PR"], y + dy, "o", ms=3.6, color=c, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(lo_lim, hi_lim)
        ax.xaxis.set_major_locator(FixedLocator([t for t in [0.1, 0.25, 0.5, 1, 2] if lo_lim <= t <= hi_lim]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.axvline(1, color=AXIS, lw=1, zorder=1)
        _vgrid(ax)
        ax.tick_params(axis="y", length=0)
        ax.set_title(ttl, fontsize=8.5 * _SCALE, loc="center")
        ax.set_xlabel("Prevalence ratio (log scale)", fontsize=8 * _SCALE)
    axes[0].set_ylim(-0.5, n - 0.5)
    axes[0].set_yticks(ys, [lab if k == "head" else "   " + lab for k, lab, _ in rows])
    for t, (kind, _, _) in zip(axes[0].get_yticklabels(), rows):
        t.set_fontsize(7.2 * _SCALE)
        if kind == "head":
            t.set_fontweight("bold")
            t.set_color(INK)
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
    hd = [Line2D([], [], marker="o", ms=4, color=GROUP_COLORS[g], label=g + "s") for g in ["Muslim", "Non-Muslim"]]
    fig.subplots_adjust(top=1 - 0.45 / h, bottom=0.55 / h)
    top = axes[0].get_position().y1
    fig.legend(handles=hd, loc="lower center", ncol=2, bbox_to_anchor=(0.6, top + 0.018), fontsize=7.8 * _SCALE)
    return fig


def fig_items_three_panel(prs: pd.DataFrame, pct: pd.DataFrame, answers: pd.DataFrame, wording: dict,
                          overall: dict, width=7.0, row_in=0.6):
    """Antisemitic statements, one row each, sorted by % of agreeing Muslims who are favorable toward Jews.
    Left column: the statement, with two thin 100% bars underneath (Muslims above, non-Muslims below):
    probably true (group color), don't know (gray), probably false (light).
    Middle: prevalence ratio for being favorable toward Jews, agree vs any other answer (each statement alone).
    Right: % favorable toward Jews among those who agree, 95% CI; dashed lines = all respondents."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    DK, DIS = "#b9b9b9", "#e9e9e9"
    order = list(pct[pct.group == "Muslim"].sort_values("pct", ascending=False)["factor"])
    n = len(order)
    h = row_in * n + 1.15
    fig, (axt, axl, axr) = plt.subplots(1, 3, figsize=(width, h), sharey=True,
                                        gridspec_kw={"width_ratios": [3.15, 1.5, 1.75], "wspace": 0.07})
    ys = np.arange(n)[::-1]
    offs = [("Muslim", 0.1), ("Non-Muslim", -0.17)]
    track = 0.42  # share of the text column used by the mini bars
    for y, name in zip(ys, order):
        axt.text(0, y + 0.36, wording[name], ha="left", va="center", fontsize=7.4 * _SCALE, style="italic",
                 color=INK)
        for g, dy in offs:
            c = GROUP_COLORS[g]
            a = answers[(answers.group == g) & (answers.factor == name)].iloc[0]
            left = 1 - track  # bars right-justified in the text column
            for v, col in [(a["agree"], c), (a["dk"], DK), (a["disagree"], DIS)]:
                axt.barh(y + dy, v / 100 * track, left=left, height=0.13, color=col, lw=0, zorder=2)
                left += v / 100 * track
            lab = f"{a['agree']:.0f}% probably true" if name == order[0] else f"{a['agree']:.0f}%"
            axt.text(1 - track - 0.015, y + dy, lab, ha="right", va="center",
                     fontsize=6.0 * _SCALE, color=INK2)
            r = prs[(prs.group == g) & (prs.factor == name)].iloc[0]
            axl.plot([r["lo"], r["hi"]], [y + dy] * 2, lw=1.3, color=c, zorder=2)
            axl.plot(r["PR"], y + dy, "o", ms=4.4, color=c, zorder=3)
            q = pct[(pct.group == g) & (pct.factor == name)].iloc[0]
            axr.barh(y + dy, q["pct"], height=0.2, color=c, zorder=2)
            axr.errorbar(q["pct"], y + dy, xerr=[[q["pct"] - q["lo"]], [q["hi"] - q["pct"]]], fmt="none",
                         ecolor=INK2, elinewidth=0.8, capsize=1.6, zorder=3)
            axr.text(2, y + dy, f"{q['pct']:.0f}%", va="center", ha="left", fontsize=6.3 * _SCALE, color="white",
                     fontweight="bold", zorder=4)
    axt.set_xlim(0, 1)
    axt.set_ylim(-0.55, n - 0.35)
    axt.axis("off")
    axl.set_xscale("log")
    axl.set_xlim(0.6, 1.05)
    axl.xaxis.set_major_locator(FixedLocator([0.6, 0.7, 0.8, 0.9, 1]))
    axl.xaxis.set_minor_locator(NullLocator())
    axl.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axl.axvline(1, color=AXIS, linewidth=1, zorder=0)
    axl.set_xlabel("Ratio of % favorable toward Jews,\n'probably true' vs other answers (log)", fontsize=7.6 * _SCALE)
    axr.set_xlim(0, 108)
    axr.set_xticks([0, 25, 50, 75, 100])
    axr.set_xlabel("% favorable toward Jews among\nthose answering 'probably true'", fontsize=7.6 * _SCALE)
    for g in ["Muslim", "Non-Muslim"]:
        axr.axvline(overall[g], color=GROUP_COLORS[g], lw=1.0, ls="--", zorder=1)
    for ax in (axl, axr):
        _vgrid(ax)
        ax.tick_params(axis="y", length=0, labelleft=False)
        ax.tick_params(axis="x", labelsize=7.4 * _SCALE)
    axr.spines["left"].set_visible(False)
    hd = [Patch(color=GROUP_COLORS["Muslim"], label="Muslims"),
          Patch(color=GROUP_COLORS["Non-Muslim"], label="Non-Muslims"),
          Patch(color=DK, label="Don't know"), Patch(color=DIS, label="Probably false"),
          Line2D([], [], color=GROUP_COLORS["Muslim"], ls="--", label=f"All Muslims {overall['Muslim']:.0f}%"),
          Line2D([], [], color=GROUP_COLORS["Non-Muslim"], ls="--",
                 label=f"All non-Muslims {overall['Non-Muslim']:.0f}%")]
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.5 / h, bottom=0.6 / h)
    top = axl.get_position().y1
    fig.legend(handles=hd, loc="lower center", ncol=3, bbox_to_anchor=(0.5, top + 0.004), fontsize=7.2 * _SCALE,
               columnspacing=1.2, handlelength=1.5)
    return fig
