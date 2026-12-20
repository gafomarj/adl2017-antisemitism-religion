"""
Descriptive and prevalence-ratio figures with every religion (Q68) shown separately.

    ../.venv/bin/python run_religions.py   -> ../outputs/figures/religions/*.png, ../outputs/tables/religions_*.csv

Groups: Muslims (as in the write-up: oversample + the 21 general-sample respondents who said Muslim), then the
general-population sample by Q68 religion: Christian, Jewish, no religion (none/atheist/agnostic), other religion,
don't know/refused. Buddhist (n = 27) and Hindu (n = 3) respondents have weight 0 in the delivered data, so they
appear only in the unweighted figure.

Two kinds of prevalence ratio, both from weighted logistic models per level with marginal standardization and
percentile bootstrap CIs (300 replicates, resampled within the original samples), adjusted for the same five
demographics as the write-up:
  * one vs rest: each religion vs everyone else (Muslims vs non-Muslims is exactly the write-up's comparison;
    for the other religions 'everyone else' is the rest of the general-population sample, original weights,
    so it represents all other US adults including Muslims at their population share);
  * common reference: one model with all six groups, each compared with Christians; adjusted percentages are
    standardized to the whole weighted sample (as in the three-group analysis).
Weights are rescaled within each compared group to sum to its n, as in the main analysis. A group with no
respondents at a level gets a risk of 0 there (the limit of the logistic fit); its ratio is not shown.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import adl_core as A
import adl_plots as P
import adl_three as T
from adl_plots import AXIS, INK, INK2, _hgrid, _log_or_axis, _vgrid
from run_all import DATA, OUT, SETTINGS

FIG = OUT / "figures" / "religions"
TAB = OUT / "tables"
# order = display order; colours checked with the dataviz validator (all checks pass, worst CVD dE 15)
REL = ["Muslim", "Christian", "Jewish", "None/atheist/agnostic", "Other", "DK/refused"]
EXTRA = ["Buddhist", "Hindu"]  # weight 0: unweighted figure only
LAB = {"Muslim": "Muslims", "Christian": "Christians", "Jewish": "Jews", "None/atheist/agnostic": "No religion",
       "Other": "Other religion", "DK/refused": "Religion DK/refused", "Buddhist": "Buddhists", "Hindu": "Hindus"}
COL = {"Muslim": "#257de0", "Christian": "#0e8c7a", "Jewish": "#8a5cd6", "None/atheist/agnostic": "#f47230",
       "Other": "#c9409a", "DK/refused": "#7a6a12", "Buddhist": "#9a9a9a", "Hindu": "#9a9a9a"}
RAMP = ["#f2e6df", "#e3b9a3", "#cf8664", "#a9512f", "#6e2812"]   # sequential, None -> Extreme


def frame():
    S = SETTINGS
    df = T.build_three(A.load_raw(str(DATA)), S["bin_edges"], S["bin_labels"], S["move_general_muslims"],
                       S["moved_weight"], S["weight_scaling"])
    df["rel"] = np.where(df["muslim"] == 1, "Muslim", df["Religion (Q68)"].astype(str))
    w = df["weight_orig"].astype(float).copy()
    w[df["moved"]] = 1.0
    df["w0"] = w                      # original weights (moved Muslims 1.0), before any rescaling
    return df


def rescale(d, col):
    w = d["w0"].copy()
    for _, idx in d.groupby(col).groups.items():
        s = w.loc[idx].sum()
        w.loc[idx] = w.loc[idx] * len(idx) / s if s > 0 else 0.0
    return w


# --------------------------------------------------------------------------------------------- descriptives
def describe(d, groups, weighted=True):
    dist, means, items = [], [], {}
    for g in groups:
        x = d[d["rel"] == g]
        w = x["weight"].to_numpy(float) if weighted else np.ones(len(x))
        for lev in d["as_level"].cat.categories:
            p, lo, hi = A._wprop_ci((x["as_level"] == lev).to_numpy(float), w)
            dist.append({"group": g, "level": lev, "pct": 100 * p, "lo": 100 * lo, "hi": 100 * hi,
                         "n": int((x["as_level"] == lev).sum())})
        y = x["as_index"].to_numpy(float)
        m = np.average(y, weights=w)
        u = w * (y - m) / w.sum()
        se = np.sqrt(len(y) / (len(y) - 1) * np.sum((u - u.mean()) ** 2))
        means.append({"group": g, "n": len(x), "mean": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se})
        items[g] = [100 * np.average(x[c + "_true"], weights=w) for c in A.TF_ITEMS]
    return (pd.DataFrame(dist), pd.DataFrame(means),
            pd.DataFrame(items, index=list(A.TF_ITEMS.values())))


# --------------------------------------------------------------------------------------------- models
def std_risks(d, groups, ref, cov):
    """{level: {group: standardized risk}} from one weighted logistic model per level with indicators for
    every group but ref. Groups with no events at a level are dropped from that fit and get risk 0."""
    w_all = d["weight"].to_numpy(float)
    out = {}
    for lev, y in A._binary_targets(d, "each_level"):
        y = y.to_numpy(float)
        zero = [g for g in groups if g != ref and np.sum(w_all * y * (d["rel"] == g)) == 0]
        keep = ~d["rel"].isin(zero).to_numpy()
        dk = d[keep]
        live = [g for g in groups if g != ref and g not in zero]
        X = A.design_matrix(dk, cov, include_muslim=False)
        for i, g in enumerate(live):
            X.insert(1 + i, g, (dk["rel"] == g).astype(float))
        b = A.fit_logit(X, y[keep], w_all[keep], dk["stratum"], compute_se=False)["params"].to_numpy()
        # standardize over the whole sample (all groups, incl. any dropped), covariates as observed
        Xf = A.design_matrix(d, cov, include_muslim=False).reindex(columns=[c for c in X.columns if c not in live],
                                                                  fill_value=0.0)
        Xf = Xf.to_numpy(float)
        cols = list(X.columns)
        r = {}
        for g in groups:
            if g in zero:
                r[g] = 0.0
                continue
            Z = np.zeros((len(d), len(cols)))
            base = [c for c in cols if c not in live]
            Z[:, [cols.index(c) for c in base]] = Xf
            if g in live:
                Z[:, cols.index(g)] = 1.0
            r[g] = float(np.sum(w_all / (1 + np.exp(-(Z @ b)))) / w_all.sum())
        out[lev] = r
    return out


def risk_table(d, groups, ref, cov, n_boot=300, seed=2017):
    est = std_risks(d, groups, ref, cov)
    rng = np.random.default_rng(seed)
    strata = d["stratum"].to_numpy()
    idx_by = [np.flatnonzero(strata == h) for h in np.unique(strata)]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by])
        try:
            boots.append(std_risks(d.iloc[idx].reset_index(drop=True), groups, ref, cov))
        except np.linalg.LinAlgError:
            continue
    rows = []
    for lev, r in est.items():
        for g in groups:
            if g == ref:
                continue
            B = np.array([[b[lev][g], b[lev][ref]] for b in boots])
            with np.errstate(divide="ignore", invalid="ignore"):
                rr = B[:, 0] / B[:, 1]
            q = lambda a: np.nanpercentile(a, [2.5, 97.5])
            pl, ph = q(100 * B[:, 0])
            rl, rh = q(rr) if r[g] > 0 else (np.nan, np.nan)
            dl, dh = q(100 * (B[:, 0] - B[:, 1]))
            rows.append({"level": lev, "group": g, "ref": ref, "pct": 100 * r[g], "pct_lo": pl, "pct_hi": ph,
                         "pct_ref": 100 * r[ref], "RR": r[g] / r[ref] if r[g] > 0 else np.nan, "RR_lo": rl,
                         "RR_hi": rh, "RD": 100 * (r[g] - r[ref]), "RD_lo": dl, "RD_hi": dh,
                         "zero": r[g] == 0, "n_boot": len(B)})
    # reference rows (adjusted % for the reference group) for the distribution figure
    for lev, r in est.items():
        B = np.array([b[lev][ref] for b in boots])
        pl, ph = np.percentile(100 * B, [2.5, 97.5])
        rows.append({"level": lev, "group": ref, "ref": ref, "pct": 100 * r[ref], "pct_lo": pl, "pct_hi": ph,
                     "zero": False})
    return pd.DataFrame(rows)


def one_vs_rest(df, g, cov, n_boot):
    """Religion g vs everyone else. Muslims: the write-up frame (oversample + general sample). Others: the
    general-population sample only, original weights (rescaled within g and rest)."""
    if g == "Muslim":
        d = df.copy()
    else:
        d = df[(df["sample"] == "General") & (df["w0"] > 0)].copy()
    d["rel"] = np.where(d["rel"] == g, g, "Rest")
    d = d[d["w0"] > 0].reset_index(drop=True) if g != "Muslim" else d.reset_index(drop=True)
    d["weight"] = rescale(d, "rel")
    return risk_table(d, [g, "Rest"], "Rest", cov, n_boot)


# --------------------------------------------------------------------------------------------- figures
def ylabels(groups, n):
    return [f"{LAB[g]} (n = {n[g]:,})" for g in groups]


def fig_stacked(ax, dist, groups, n, levels, ranges):
    y = np.arange(len(groups))[::-1]
    for yi, g in zip(y, groups):
        left = 0.0
        d = dist[dist.group == g].set_index("level").loc[levels]
        for j, lev in enumerate(levels):
            v = d.loc[lev, "pct"]
            ax.barh(yi, v, left=left, height=0.66, color=RAMP[j], edgecolor="white", linewidth=1.2, zorder=2)
            if v >= 5:
                ax.text(left + v / 2, yi, f"{v:.0f}", ha="center", va="center", fontsize=7 * P._SCALE,
                        color="white" if j >= 2 else INK)
            left += v
    ax.set_yticks(y, ylabels(groups, n))
    ax.set_xlim(0, 100)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    hd = [plt.Rectangle((0, 0), 1, 1, color=RAMP[j], label=f"{l} ({r})") for j, (l, r) in enumerate(zip(levels, ranges))]
    return hd


def fig_distribution(dist, means, groups, n, levels, ranges, weighted=True):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.42 * len(groups) + 1.5), sharey=True,
                             gridspec_kw={"width_ratios": [2.1, 1], "wspace": 0.06})
    hd = fig_stacked(axes[0], dist, groups, n, levels, ranges)
    axes[0].set_xlabel("% of group" + (" (weighted)" if weighted else " (unweighted)"))
    axes[0].set_title("a  Antisemitism level")
    ax = axes[1]
    y = np.arange(len(groups))[::-1]
    m = means.set_index("group").loc[groups]
    for yi, g in zip(y, groups):
        r = m.loc[g]
        ax.errorbar(r["mean"], yi, xerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], fmt="o", ms=5,
                    color=COL[g], elinewidth=1.2, capsize=0, zorder=3)
        ax.text(r["hi"] + 0.15, yi, f"{r['mean']:.1f}", va="center", fontsize=7.5 * P._SCALE, color=INK2)
    ax.set_xlim(0, max(6.0, m["hi"].max() + 0.8))
    ax.set_xlabel("Mean number of stereotypes (0–11)")
    ax.set_title("b  Stereotype count")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _vgrid(ax)
    fig.legend(handles=hd, loc="lower center", ncol=5, bbox_to_anchor=(0.4, 0.99), frameon=False,
               fontsize=8 * P._SCALE, title=None)
    return fig


def fig_items(items, groups, n):
    d = items[groups].sort_values("Muslim", ascending=False)
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    vmax = 60
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("r", ["#ffffff"] + RAMP)
    ax.imshow(d.to_numpy(), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.iat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8 * P._SCALE,
                    color="white" if v > 0.55 * vmax else INK)
    ax.set_xticks(range(len(groups)), [f"{LAB[g]}\n(n = {n[g]:,})" for g in groups])
    ax.xaxis.tick_top()
    ax.set_yticks(range(d.shape[0]), d.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(groups)), minor=True)
    ax.set_yticks(np.arange(-0.5, d.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    return fig


def fig_levels(tab, groups, levels, titles, est, lo, hi, variants, xlabel, log=True, lims=None, ncol=3,
               ref_note=None, value_fmt=None):
    """Small multiples, one panel per level; rows = groups; one marker per variant (open/filled)."""
    nr = int(np.ceil((len(levels)) / ncol))
    fig, axes = plt.subplots(nr, ncol, figsize=(9.6, nr * (0.34 * len(groups) + 0.9) + 0.4), sharey=True)
    axes = axes.ravel()
    y = np.arange(len(groups))[::-1]
    k = len(variants)
    offs = np.linspace(0.16, -0.16, k) if k > 1 else [0.0]
    lo_lim, hi_lim = lims
    for ax, lev in zip(axes, levels):
        for (key, name, filled), off in zip(variants, offs):
            t = tab[(tab["variant"] == key) & (tab["level"] == lev)].set_index("group")
            for yi, g in zip(y, groups):
                if g not in t.index:
                    continue
                r = t.loc[g]
                c = COL[g]
                if bool(r.get("zero", False)) and log:
                    if filled or k == 1:
                        ax.text(lo_lim * 1.15, yi, "no respondents at this level", va="center", fontsize=6.6 * P._SCALE,
                                color=INK2, style="italic")
                    continue
                e, l_, h_ = r[est], max(r[lo], lo_lim), min(r[hi], hi_lim)
                ax.plot([l_, h_], [yi + off] * 2, color=c, lw=1.1, zorder=2)
                if r[lo] < lo_lim:
                    ax.plot(lo_lim, yi + off, marker="<", ms=3.5, color=c, zorder=3)
                if r[hi] > hi_lim:
                    ax.plot(hi_lim, yi + off, marker=">", ms=3.5, color=c, zorder=3)
                if lo_lim <= e <= hi_lim:
                    ax.plot(e, yi + off, "o", ms=4.4, mfc=c if filled else "white", mec=c, zorder=4)
        if log:
            _log_or_axis(ax, lo_lim, hi_lim, sparse=True)
        else:
            ax.set_xlim(lo_lim, hi_lim)
            if lo_lim < 0:
                ax.axvline(0, color=AXIS, lw=1, zorder=0)
            _vgrid(ax)
        ax.set_title(titles[lev], fontsize=9 * P._SCALE)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(xlabel, fontsize=7.8 * P._SCALE)
    axes[0].set_yticks(y, [LAB[g] for g in groups])
    axes[0].set_ylim(-0.6, len(groups) - 0.4)
    for ax in axes[len(levels):]:
        ax.axis("off")
    hd = [Line2D([], [], marker="o", ls="", color=INK, mfc=INK if f else "white", mec=INK, label=nm)
          for _, nm, f in variants]
    spare = axes[len(levels)] if len(levels) < len(axes) else None
    if spare is not None:
        spare.legend(handles=hd, loc="center left", frameon=False, fontsize=8.5 * P._SCALE,
                     title=ref_note, title_fontsize=8 * P._SCALE, alignment="left")
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    return fig


def main():
    S = SETTINGS
    FIG.mkdir(parents=True, exist_ok=True)
    np.seterr(over="ignore")
    cov, nb = S["covariates"], S["n_boot"]
    df = frame()
    levels = list(df["as_level"].cat.categories)
    ranges = A.bin_ranges(S["bin_edges"])
    titles = {l: f"{l} ({r})" for l, r in zip(levels, ranges)}

    # descriptives (weighted: six groups; unweighted: all eight)
    dw = df[df["rel"].isin(REL)].reset_index(drop=True)
    dw["weight"] = rescale(dw, "rel")
    n = df["rel"].value_counts().to_dict()
    dist, means, items = describe(dw, REL)
    dist_u, means_u, _ = describe(df.assign(weight=1.0), REL + EXTRA, weighted=False)
    P.set_style(1.0)
    fig = fig_distribution(dist, means, REL, n, levels, ranges)
    fig.savefig(FIG / "figR1_distribution.png"); plt.close(fig)
    fig = fig_items(items, REL, n)
    fig.savefig(FIG / "figR2_items.png"); plt.close(fig)
    fig = fig_distribution(dist_u, means_u, REL + EXTRA, n, levels, ranges, weighted=False)
    fig.savefig(FIG / "figRA_distribution_unweighted.png"); plt.close(fig)
    print("descriptives done")

    # one vs rest
    ovr = []
    for g in REL:
        for key, c in (("unadj", []), ("adj", cov)):
            t = one_vs_rest(df, g, c, nb)
            ovr.append(t[t["group"] == g].assign(variant=key))
        print("one vs rest:", g)
    ovr = pd.concat(ovr, ignore_index=True)
    # common reference (Christians), one model with all six groups
    common = pd.concat([risk_table(dw, REL, "Christian", c, nb).assign(variant=k)
                        for k, c in (("unadj", []), ("adj", cov))], ignore_index=True)
    print("common reference done")

    v = (("unadj", "Unadjusted", False), ("adj", "Adjusted for demographics", True))
    fig = fig_levels(ovr, REL, levels, titles, "RR", "RR_lo", "RR_hi", v,
                     "Prevalence ratio vs everyone else (log)", lims=(0.03, 30), ref_note="Each group vs everyone else")
    fig.savefig(FIG / "figR3_pr_one_vs_rest.png"); plt.close(fig)
    lim = np.ceil(max(abs(ovr["RD_lo"].min()), ovr["RD_hi"].max()) / 10) * 10
    fig = fig_levels(ovr, REL, levels, titles, "RD", "RD_lo", "RD_hi", v,
                     "Percentage points vs everyone else", log=False, lims=(-lim, lim),
                     ref_note="Each group vs everyone else")
    fig.savefig(FIG / "figR4_rd_one_vs_rest.png"); plt.close(fig)
    obs = dist.rename(columns={"pct": "est"}).assign(variant="obs")
    adj = common[common["variant"] == "adj"].rename(columns={"pct": "est", "pct_lo": "lo", "pct_hi": "hi"})
    adj = adj.assign(variant="adj", zero=False)
    obs = obs.assign(zero=False)
    top = np.ceil(max(obs["hi"].max(), adj["hi"].max()) / 10) * 10
    fig = fig_levels(pd.concat([obs, adj]), REL, levels, titles, "est", "lo", "hi",
                     (("obs", "Observed", False), ("adj", "Adjusted (standardized)", True)),
                     "% of group (weighted)", log=False, lims=(0, top), ref_note="Percentage at each level")
    fig.savefig(FIG / "figR5_adjusted_distribution.png"); plt.close(fig)
    fig = fig_levels(common, [g for g in REL if g != "Christian"], levels, titles, "RR", "RR_lo", "RR_hi", v,
                     "Prevalence ratio vs Christians (log)", lims=(0.03, 30), ref_note="Each group vs Christians")
    fig.savefig(FIG / "figR6_pr_vs_christians.png"); plt.close(fig)

    TAB.mkdir(exist_ok=True)
    dist.to_csv(TAB / "religions_level_dist_weighted.csv", index=False)
    dist_u.to_csv(TAB / "religions_level_dist_unweighted.csv", index=False)
    means.to_csv(TAB / "religions_mean_count.csv", index=False)
    items.to_csv(TAB / "religions_items.csv")
    ovr.to_csv(TAB / "religions_pr_one_vs_rest.csv", index=False)
    common.to_csv(TAB / "religions_pr_vs_christians.csv", index=False)
    pd.Series(n).to_csv(TAB / "religions_n.csv")
    print("Done")


if __name__ == "__main__":
    main()
