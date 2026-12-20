"""
What goes with endorsing more stereotypes? One-vs-rest analysis of the 0-11 stereotype count, separately for
Muslims, Christians and all others (neither Muslim nor Christian; the 77 Jewish respondents are left out here, as
in the favorability analysis). Same layout as the favorability 'all factors' figure (D5).

    ../.venv/bin/python run_stereo_factors.py
        -> ../outputs/figures/writeup3/stereo_all_factors.png, ../outputs/tables/stereo_factors_*.csv

Estimate: for each level of each factor, the adjusted difference in the mean number of stereotypes endorsed
between respondents at that level and everyone else (all other levels of that factor pooled). Weighted linear
regression of the count on an indicator for the level plus the adjustment set (demographics: age group, sex,
education, race/ethnicity, region; or demographics plus all other factors). In a linear model the standardized
difference equals the coefficient. 95% CIs: design-based (linearized) standard errors, strata = original samples.
Factor importance: drop in weighted R^2 when the factor is removed from the full model (partial R^2).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import adl_core as A
import adl_fav as F
import adl_plots as P
import adl_three as T
from adl_plots import AXIS, INK, _vgrid
from adl_plots3 import C3
from run_all import DATA, OUT, SETTINGS

# Opinion of Jews as a factor (the favorability outcome, here an explanatory variable)
F.FACTORS["Opinion of Jews"] = dict(domain="Views of Jews", col="JEWSPOP", ref="Favorable",
                                    codes={1: "Favorable", 2: "Unfavorable", 3: "No rating", 4: "No rating"},
                                    levels=["Favorable", "Unfavorable", "No rating"])
COMMON = ["Opinion of Jews"] + [f for f in F.COMMON_FACTORS if f != "Stereotype level"]
MUSLIM_ONLY = ["Ethnic origin", "Felt need to hide being Muslim", "Opinion of Trump"]
GROUPS = [("Muslim", "Muslims"), ("Christian", "Christians"), ("Neither", "All others")]
TITLES = {"Opinion of Jews": "Opinion of Jews", "Other religions rated favorably":
          "Christians, Hindus, Buddhists rated favorably", "Opinion of Israel": "Opinion of Israel",
          "Israel shapes view of Jews": "Israel's actions influence view of Jews",
          "Contact with Jews": "Contact with Jewish people", "Holocaust views": "Views on the Holocaust",
          "Religious attendance": "Religious attendance", "Main source on Jews": "Main source of information on Jews",
          "Ethnic origin": "Ethnic origin (Muslims only)",
          "Felt need to hide being Muslim": "Felt need to hide being Muslim (Muslims only)",
          "Opinion of Trump": "Opinion of Trump (Muslims only)", "Age group": "Age group", "Sex": "Sex",
          "Education": "Education (years)", "Race/ethnicity": "Race/ethnicity", "Region": "Region"}


def levels_of(f):
    # the five demographics use adl_core's coding; everything else (incl. religious attendance) adl_fav's
    return list(A.COVARIATES[f][1].values()) if f in SETTINGS["covariates"] else F._reg(f)["levels"]


def wls(X, y, w, strata):
    """Weighted least squares with design-based (linearized) variance, strata = original samples."""
    Xn = X.to_numpy(float)
    bread = np.linalg.pinv(Xn.T @ (w[:, None] * Xn))
    beta = bread @ (Xn.T @ (w * y))
    u = (w * (y - Xn @ beta))[:, None] * Xn
    meat = np.zeros((Xn.shape[1],) * 2)
    for s in np.unique(strata):
        us = u[strata == s]
        nh = len(us)
        if nh > 1:
            dev = us - us.mean(axis=0)
            meat += nh / (nh - 1) * dev.T @ dev
    V = bread @ meat @ bread
    yhat = Xn @ beta
    r2 = 1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2)
    return beta, np.sqrt(np.diag(V)), r2


def ovr_mean(d, factors, adjust):
    w, y, st = d["weight"].to_numpy(float), d["as_index"].to_numpy(float), d["stratum"].to_numpy()
    rows = []
    for fac in factors:
        base = F._X(d, [a for a in adjust if a != fac])
        for lev in d[fac].cat.categories:
            obs = (d[fac] == lev).to_numpy()
            if obs.sum() == 0 or obs.all():
                continue
            X = base.assign(__level=obs.astype(float))
            b, se, _ = wls(X, y, w, st)
            rows.append({"factor": fac, "level": lev, "n": int(obs.sum()), "pct_w": 100 * np.average(obs, weights=w),
                         "mean_level": np.average(y[obs], weights=w[obs]),
                         "mean_rest": np.average(y[~obs], weights=w[~obs]),
                         "diff": b[-1], "lo": b[-1] - 1.96 * se[-1], "hi": b[-1] + 1.96 * se[-1]})
    return pd.DataFrame(rows)


def partial_r2(d, factors, demo):
    w, y, st = d["weight"].to_numpy(float), d["as_index"].to_numpy(float), d["stratum"].to_numpy()
    full = wls(F._X(d, demo + factors), y, w, st)[2]
    out = {"Demographics (all five)": full - wls(F._X(d, factors), y, w, st)[2]}
    for f in demo + factors:
        out[f] = full - wls(F._X(d, [x for x in demo + factors if x != f]), y, w, st)[2]
    return pd.Series(out), full


def fig_panels(panels, factors, lims=(-3, 5), width=7.6, row_h=0.2):
    base = panels[0][0]
    rows = []
    for f in factors:
        rows.append(("head", TITLES.get(f, f), f))
        for lev in dict.fromkeys(levels_of(f)):
            if not base[(base.factor == f) & (base.level == lev)].empty:
                rows.append(("lev", lev, f))
    n = len(rows)
    h = row_h * n + 1.3
    fig, axes = plt.subplots(1, len(panels), figsize=(width, h), sharey=True, gridspec_kw={"wspace": 0.06})
    ys = np.arange(n)[::-1]
    lo_lim, hi_lim = lims
    offs = {"Muslim": 0.24, "Christian": 0.0, "Neither": -0.24}
    for ax, (df, ttl) in zip(axes, panels):
        for y, (kind, lev, f) in zip(ys, rows):
            if kind == "head":
                ax.axhspan(y - 0.5, y + 0.5, color="#f3f3f3", zorder=0, lw=0)
                continue
            for g, _ in GROUPS:
                r = df[(df.group == g) & (df.factor == f) & (df.level == lev)]
                if r.empty:
                    continue
                r = r.iloc[0]
                c, yy = C3[g], y + offs[g]
                ax.plot([max(r["lo"], lo_lim), min(r["hi"], hi_lim)], [yy] * 2, lw=1.0, color=c, zorder=2)
                if r["lo"] < lo_lim:
                    ax.plot(lo_lim, yy, marker="<", ms=3.2, color=c, zorder=3)
                if r["hi"] > hi_lim:
                    ax.plot(hi_lim, yy, marker=">", ms=3.2, color=c, zorder=3)
                if lo_lim <= r["diff"] <= hi_lim:
                    ax.plot(r["diff"], yy, "o", ms=3.3, color=c, zorder=3)
        ax.set_xlim(lo_lim, hi_lim)
        ax.xaxis.set_major_locator(FixedLocator(list(range(int(np.ceil(lo_lim)), int(hi_lim) + 1))))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axvline(0, color=AXIS, lw=1, zorder=1)
        _vgrid(ax)
        ax.tick_params(axis="y", length=0)
        ax.set_title(ttl, fontsize=8.5, loc="center")
        ax.set_xlabel("Difference in mean stereotypes endorsed (0–11)\nlevel vs everyone else in the group",
                      fontsize=7.8)
    axes[0].set_ylim(-0.5, n - 0.5)
    axes[0].set_yticks(ys, [lab if k == "head" else "   " + lab for k, lab, _ in rows])
    for t, (kind, _, _) in zip(axes[0].get_yticklabels(), rows):
        t.set_fontsize(7.2)
        if kind == "head":
            t.set_fontweight("bold")
            t.set_color(INK)
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
    hd = [Line2D([], [], marker="o", ms=4, color=C3[g], label=lab) for g, lab in GROUPS]
    fig.subplots_adjust(top=1 - 0.45 / h, bottom=0.75 / h, left=0.3, right=0.98)
    top = axes[0].get_position().y1
    fig.legend(handles=hd, loc="lower center", ncol=3, bbox_to_anchor=(0.64, top + 0.012), fontsize=7.8,
               frameon=False)
    return fig


def main():
    S = SETTINGS
    np.seterr(over="ignore")
    df = T.build_three(A.load_raw(str(DATA)), S["bin_edges"], S["bin_labels"], S["move_general_muslims"],
                       S["moved_weight"], S["weight_scaling"])
    d = F.add_factors(df)
    d = d[~((d.group3 == "Neither") & (d.RELIGION == 5))].reset_index(drop=True)   # Jewish respondents out
    demo = list(S["covariates"])
    alone, full, imp, r2 = [], [], [], {}
    for g, lab in GROUPS:
        x = d[d.group3 == g].reset_index(drop=True)
        x["weight"] = x["weight"] / x["weight"].mean()
        facs = COMMON + (MUSLIM_ONLY if g == "Muslim" else [])
        alone.append(ovr_mean(x, facs + demo, demo).assign(group=g))
        full.append(ovr_mean(x, facs + demo, demo + facs).assign(group=g))
        pr, r2[g] = partial_r2(x, facs, demo)
        imp.append(pr.rename(lab))
        print(f"{lab}: n = {len(x)}, R2 full = {r2[g]:.2f}")
    alone, full = pd.concat(alone), pd.concat(full)
    imp = pd.concat(imp, axis=1)
    print((100 * imp).round(1).sort_values("Muslims", ascending=False).to_string())
    rank = imp.drop("Demographics (all five)").max(axis=1).sort_values(ascending=False).index
    order = [f for f in rank if f in COMMON] + [f for f in rank if f in demo] + MUSLIM_ONLY
    P.set_style(1.0)
    fig = fig_panels([(alone, "Adjusted for demographics"),
                      (full, "Adjusted for demographics and all other factors")], order)
    out = OUT / "figures" / "writeup3" / "stereo_all_factors.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    # two page-sized parts for the summary doc: (a) attitudes, (b) demographics and Muslim-only items
    split = len([f for f in order if f in COMMON])
    for tag, facs in (("a", order[:split]), ("b", order[split:])):
        fig = fig_panels([(alone, "Adjusted for demographics"),
                          (full, "Adjusted for demographics and all other factors")], facs)
        fig.savefig(OUT / "figures" / "writeup3" / f"stereo_all_factors_{tag}.png", dpi=200)
        plt.close(fig)
    Tb = OUT / "tables"
    alone.to_csv(Tb / "stereo_factors_demographics.csv", index=False)
    full.to_csv(Tb / "stereo_factors_all.csv", index=False)
    imp.assign(**{f"R2 full {k}": v for k, v in r2.items()}).to_csv(Tb / "stereo_factors_partial_r2.csv")
    print("order:", order)
    print("Wrote", out)


if __name__ == "__main__":
    main()
