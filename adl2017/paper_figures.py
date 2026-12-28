"""
Regenerate one paper figure or table at a time.

    python paper_figures.py redraw "Figure 4"       # redraw from the saved estimates (seconds)
    python paper_figures.py recompute "Figure B1"   # recompute from the raw data, then redraw (quick items only)
    python paper_figures.py list

'redraw' works for every item: it reads the saved results (results.pkl, three_results.pkl, writeup3.pkl,
politics_sensitivity.pkl, favadj_ratios.csv) and runs the same plotting calls as run_writeup3.py,
fig3_three_comparisons.py and replot_paper.py. Output: ../outputs/figures/regen/<label>.png.

'recompute' is offered for items without bootstrapping (descriptive tables and figures, odds ratios with linearized
CIs, Pew Figure E1, the Predictors figures). It recomputes those estimates from the raw data with the same functions
as run_all.py, run_three_groups.py and run_writeup3.py, stores them in the saved results (working copy), and redraws.
Bootstrapped prevalence ratios are recomputed by the full pipeline only.
"""
from __future__ import annotations

import pickle
import subprocess
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import adl_core as A
import adl_plots as P
import adl_plots3 as P3
import adl_three as T
from run_all import DATA, OUT, SETTINGS

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
REGEN = OUT / "figures" / "regen"
SIX, LAB6 = "Elevated or higher", "Elevated or very elevated (6+)"
AS_DELIVERED = "21 left in the general sample (as delivered)"
HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ saved results
def load():
    R = pickle.load(open(OUT / "results.pkl", "rb"))
    R3 = pickle.load(open(OUT / "three_results.pkl", "rb"))
    W = pickle.load(open(OUT / "writeup3.pkl", "rb"))
    return R, R3, W


def save_results(R=None, R3=None, W=None):
    for obj, name in ((R, "results.pkl"), (R3, "three_results.pkl"), (W, "writeup3.pkl")):
        if obj is not None:
            pickle.dump(obj, open(OUT / name, "wb"))


vsN = lambda t: t.assign(group="vsN")
vsC = lambda t: t[t["group"] == "Muslim"].assign(group="vsC")


def _ctx(R):
    levels, ranges, titles = R["levels"], R["ranges"], R["lev_titles"]
    return levels, ranges, titles, [titles[l] for l in levels], list(SETTINGS["covariates"])


def _style(dense, reference):
    P.set_style(1.3 if dense else 1.0)
    P3.LAB["Neither"] = "All others"
    P3.use_reference(reference)


# ------------------------------------------------------------------ figure drawing (same calls as the pipeline)
def fig_1(R, R3, W):
    levels, ranges, *_ = _ctx(R)
    _style(False, "Neither")
    return P3.fig_distribution(R3["dist_w"], R3["count_w"], levels, ranges)


def fig_2(R, R3, W):
    _style(False, "Neither")
    return P3.fig_items(R3["items"])


def fig_A2(R, R3, W):
    levels, ranges, *_ = _ctx(R)
    _style(False, "Neither")
    return P3.fig_distribution(R3["dist_u"], R3["count_u"], levels, ranges, weighted=False)


def fig_3(R, R3, W):
    levels, _, titles, labels, _ = _ctx(R)
    mc = R3["mc"]
    muslim = lambda t, g: t[t["group"] == "Muslim"].assign(group=g)
    unadj = pd.concat([R["risk_w"]["unadjusted"].assign(group="vsN"), muslim(mc["risk_unadj"], "vsC"),
                       muslim(R3["risk_w"]["unadj"], "vsO")])
    adj = pd.concat([R["risk_w"]["adjusted"].assign(group="vsN"), muslim(mc["risk_adj"], "vsC"),
                     muslim(R3["risk_w"]["adj"], "vsO")])
    _style(False, "Three")
    return P3.fig_risk(unadj, adj, labels, levels)


def _cov_setup(R, R3):
    levels, _, titles, labels, cov = _ctx(R)
    refs = {c: A.COVARIATES[c][2] for c in cov}
    grows = [("Muslim vs non-Muslim", "Muslim"), ("Muslim vs Christian", "Muslim vs Christian")]
    style = {"Muslim": (P3.C3["Muslim"], True), "Muslim vs Christian": (P3.C3["Christian"], True)}
    return cov, refs, titles, grows, style


def fig_4(R, R3, W):
    mc = R3["mc"]
    _style(True, "Both")
    cov, refs, titles, grows, style = _cov_setup(R, R3)
    covrr = pd.concat([R["cov_rr"][["level", "term", "RR", "RR_lo", "RR_hi"]], mc["cov_rr_row"]])
    return P3.fig_covariates(covrr, cov, refs, titles, group_rows=grows, term_style=style)


def fig_B4(R, R3, W):
    mc = R3["mc"]
    _style(True, "Both")
    cov, refs, titles, grows, style = _cov_setup(R, R3)
    covor = pd.concat([R["cov_or"][["level", "term", "OR", "CI_low", "CI_high"]],
                       mc["cov_or_row"][["level", "term", "OR", "CI_low", "CI_high"]]])
    return P3.fig_covariates(covor, cov, refs, titles, est="OR", group_rows=grows, term_style=style,
                             xlabel="Odds ratio (log scale), adjusted models")


def fig_5(R, R3, W):
    _, _, titles, _, _ = _ctx(R)
    _style(True, "Both")
    conf = pd.concat([vsN(R["conf"]), vsC(R3["mc"]["conf"])])
    return P3.fig_panels(conf, "level", "model", titles, "RR", primary="Fully adjusted", open_rows=("Unadjusted",),
                         xlabel="Prevalence ratio, Muslims vs comparison group (log scale)")


def fig_B3(R, R3, W):
    _, _, titles, _, _ = _ctx(R)
    _style(True, "Both")
    conf_or = pd.concat([vsN(R["conf_or"]), vsC(R3["mc"]["conf_or"])])
    return P3.fig_panels(conf_or, "level", "model", titles, "OR", primary="Fully adjusted",
                         open_rows=("Unadjusted",), xlabel="Odds ratio, Muslims vs comparison group (log scale)")


def fig_A1(R, R3, W):
    levels, _, _, labels, _ = _ctx(R)
    mc = R3["mc"]
    _style(False, "Both")
    adj = pd.concat([vsN(R["risk_w"]["adjusted"]), vsC(mc["risk_adj"])])
    return P3.fig_ratio_each({"unadj": pd.concat([vsN(R["risk_u"]["adjusted"]), vsC(mc["risk_u_adj"])]),
                              "adj": adj}, labels, levels, "RR",
                             (("unadj", "Unweighted", False), ("adj", "Weighted", True)),
                             xlabel="Adjusted prevalence ratio, Muslims vs comparison group (log scale)")


def _ok(R, R3, k):
    return pd.concat([vsN(R["res_w"][k.replace("unadj", "unadjusted").replace("_adj", "_adjusted")]),
                      vsC(R3["mc"]["or"][k])])


def fig_B1(R, R3, W):
    levels, _, _, labels, _ = _ctx(R)
    _style(False, "Both")
    return P3.fig_ratio_each({"unadj": _ok(R, R3, "each_level_unadj"), "adj": _ok(R, R3, "each_level_adj")},
                             labels, levels, "OR", xlabel="Odds ratio, Muslims vs comparison group (log scale)")


def fig_B2(R, R3, W):
    levels = R["levels"]
    _style(False, "Both")
    return P3.fig_or_alt({k: _ok(R, R3, k) for k in R3["mc"]["or"]}, levels[0])


def fig_6(R, R3, W):
    levels, ranges, *_ = _ctx(R)
    tab = pd.read_csv(OUT / "tables" / "favadj_ratios.csv", keep_default_na=False)
    rr, orr = {}, {}
    for k in ("demo", "fav"):
        a = tab[(tab.model == k) & (tab.measure == "PR")].rename(columns={"est": "RR", "lo": "RR_lo", "hi": "RR_hi"})
        b = tab[(tab.model == k) & (tab.measure == "OR")].rename(columns={"est": "OR", "lo": "CI_low", "hi": "CI_high"})
        rr[k] = a[["group", "level", "RR", "RR_lo", "RR_hi"]].reset_index(drop=True)
        orr[k] = b[["group", "level", "OR", "CI_low", "CI_high"]].reset_index(drop=True)
    variants = (("demo", "Adjusted for demographics", False), ("fav", "Also adjusted for opinion of Jews", True))
    labels = [f"{l} ({r})" for l, r in zip(levels, ranges)] + [LAB6]
    lv = list(levels) + [SIX]
    _style(False, "Both")
    P3.CTX["factor_legend"] = True
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    P3._forest(axes[0], labels, P3._series(None, "RR", variants, rr, lv))
    axes[0].set_xlabel("Prevalence ratio (log scale)")
    axes[0].set_title("a  Prevalence ratio, Muslims vs comparison group")
    P3._forest(axes[1], labels, P3._series(None, "OR", variants, orr, lv))
    axes[1].set_xlabel("Odds ratio (log scale)")
    axes[1].set_title("b  Odds ratio, Muslims vs comparison group")
    for ax in axes:
        ax.axhline(0.5, color="#bbbbbb", lw=0.8, ls=(0, (3, 3)), zorder=0)
    fig.tight_layout()
    P3._legend(fig, variants)
    return fig


def fig_C1(R, R3, W):
    levels, _, titles, _, _ = _ctx(R)
    mc = R3["mc"]
    PS = pickle.load(open(OUT / "politics_sensitivity.pkl", "rb"))
    pol = "+ opinions of Trump and Obama"
    keep = lambda t: t[t["level"].isin(list(levels) + [SIX])]
    polN = keep(pd.concat([PS[("pol", "each_level", "vsN")], PS[("pol", "at_or_above", "vsN")]])).assign(spec=pol)
    polC = keep(pd.concat([PS[("pol", "each_level", "vsC")], PS[("pol", "at_or_above", "vsC")]])).assign(spec=pol)
    ren = {"21 left as non-Muslims (as delivered)": AS_DELIVERED, "21 left as delivered (in 'neither')": AS_DELIVERED}
    sens = pd.concat([vsN(pd.concat([R["sens"], polN])), vsC(pd.concat([mc["sens"], polC]))]).replace({"spec": ren})
    _style(True, "Both")
    return P3.fig_panels(sens, "level", "spec", dict(titles, **{SIX: LAB6}), "RR", primary=R["sens_primary"],
                         ncol=3, xlabel="Adjusted prevalence ratio, Muslims vs comparison group (log scale)")


# ------------------------------------------------------------------ recomputing quick items from the raw data
def _frames():
    S = SETTINGS
    raw = A.load_raw(str(DATA))
    args = (S["bin_edges"], S["bin_labels"], S["move_general_muslims"], S["moved_weight"], S["weight_scaling"])
    return raw, A.build_analysis_frame(raw, *args), T.build_three(raw, *args)


def re_three_descriptives():
    """Figures 1, 2, A2: weighted and unweighted level and count distributions, item percentages (run_three_groups)."""
    R, R3, W = load()
    _, _, d3 = _frames()
    R3["dist_w"], R3["dist_u"] = T.level_distribution(d3, True), T.level_distribution(d3, False)
    R3["count_w"], R3["count_u"] = T.count_distribution(d3, True), T.count_distribution(d3, False)
    R3["items"] = T.item_pct(d3)
    save_results(R3=R3)


def re_odds_ratios():
    """Figures B1, B2: Muslim odds ratios, every comparison, vs non-Muslims (run_all) and vs Christians."""
    R, R3, W = load()
    _, d2, d3 = _frames()
    cov = list(SETTINGS["covariates"])
    R["res_w"] = A.run_models(d2, cov, weighted=True)
    R3["mc"]["or"] = {f"{c}_{k}": T.group_or(d3, cv, True, c, ref="Christian")
                      for c in ("each_level", "vs_reference", "at_or_above") for k, cv in (("unadj", []), ("adj", cov))}
    save_results(R=R, R3=R3)


def re_confounding_or():
    """Figure B3: Muslim odds ratio under each adjustment set (run_all, run_three_groups)."""
    R, R3, W = load()
    _, d2, d3 = _frames()
    cov, comp = list(SETTINGS["covariates"]), SETTINGS["comparison"]
    conf_or = A.confounding_table(d2, cov, weighted=True, comparison=comp)
    conf_or.attrs["titles"] = R["lev_titles"]
    R["conf_or"] = conf_or
    R3["mc"]["conf_or"] = T.or_confounding(d3, cov, True, "each_level", ref="Christian")
    save_results(R=R, R3=R3)


def re_covariate_or():
    """Figure B4: every odds ratio in the adjusted models, plus the Muslim vs Christian row."""
    R, R3, W = load()
    _, d2, d3 = _frames()
    cov, comp = list(SETTINGS["covariates"]), SETTINGS["comparison"]
    cov_or = A.covariate_or_table(d2, cov, weighted=True, comparison=comp)
    cov_or.attrs["titles"] = R["lev_titles"]
    R["cov_or"] = cov_or
    or_c = T.all_term_ors(d3, cov, True, "each_level", ref="Christian")
    R3["mc"]["cov_or_row"] = or_c[or_c.term == "Muslim"].assign(term="Muslim vs Christian")
    save_results(R=R, R3=R3)


def re_descriptive_tables():
    """Tables 1, D1-D4 (run_all sections 1-2 and run_writeup3's descriptives)."""
    R, R3, W = load()
    raw, df, d3 = _frames()
    levels, ranges = R["levels"], R["ranges"]
    lab = lambda d: pd.Categorical([f"{l} ({r})" for l, r in zip(d["as_level"], [dict(zip(levels, ranges))[l]
                                                                               for l in d["as_level"]])],
                                   categories=[f"{l} ({r})" for l, r in zip(levels, ranges)])
    # dataset as delivered (Tables D1, D2)
    asis = df.copy()
    asis["weight_asis"] = asis["weight_orig"]
    asis["Index6Plus (as delivered)"] = asis["Index6Plus"]
    for c, name in A.TF_ITEMS.items():
        asis[name] = pd.Categorical(np.where(asis[c] == 1, "Probably true",
                                             np.where(asis[c] == 2, "Probably false", "DK/refused")),
                                    categories=["Probably true", "Probably false", "DK/refused"])
    demo = ["Religion (Q68)"] + list(A.COVARIATES)
    attitude = [v[0] for v in A.EXTRA_ITEMS.values()]
    groups_asis = {"Combined": asis.index == asis.index, "General sample": asis["sample"] == "General",
                   "Muslim oversample": asis["sample"] == "Oversample"}
    R["desc_asis"] = A.describe(asis, None, groups_asis, demo + attitude, weight_col="weight_asis",
                                cont_vars=["Q7_11ptScale", "Index6Plus (as delivered)", "Age"])
    R["items_asis"] = A.describe(asis, None, groups_asis, list(A.TF_ITEMS.values()), weight_col="weight_asis")
    R["n_asis"] = {k: int(v.sum()) for k, v in groups_asis.items()}
    # Muslims vs non-Muslims (Table 1 tests)
    groups_ana = {"Non-Muslim": df["group"] == "Non-Muslim", "Muslim": df["group"] == "Muslim"}
    df["Antisemitism level"] = lab(df)
    R["desc_group"] = A.describe(df, None, groups_ana, ["Antisemitism level"] + list(A.COVARIATES) + attitude,
                                 cont_vars=["as_index", "Elevated+ (6+ stereotypes)", "Age"])
    test_vars = ["Antisemitism level"] + list(A.COVARIATES) + attitude
    R["group_tests"] = A.group_difference_tests(df, test_vars, cont_vars=["as_index", "Age"], weighted=True)
    R["n_group"] = {k: int(v.sum()) for k, v in groups_ana.items()}
    # three groups (Table 1 columns, Tables D3, D4)
    d3["Antisemitism level"] = lab(d3)
    groups3 = {g: d3["group3"] == g for g in T.GROUPS3}
    W["desc3"] = A.describe(d3, None, groups3, ["Antisemitism level"] + A.MAIN_COVARIATES, cont_vars=["as_index"])
    W["n3"] = {g: int(m.sum()) for g, m in groups3.items()}
    mcdf = d3[d3["group3"].isin(["Muslim", "Christian"])].reset_index(drop=True)
    W["tests_mc"] = A.group_difference_tests(mcdf, ["Antisemitism level"] + A.MAIN_COVARIATES, cont_vars=["as_index"])
    W["desc3_full"] = A.describe(d3, None, groups3, demo + attitude,
                                 cont_vars=["as_index", "Elevated+ (6+ stereotypes)", "Age"])
    R3["items"] = T.item_pct(d3)
    save_results(R=R, R3=R3, W=W)


def _run(script, folder=HERE, env=None):
    import os
    p = subprocess.run([sys.executable, script], cwd=folder, capture_output=True, text=True,
                       env={**os.environ, "MPLBACKEND": "Agg", **(env or {})})
    if p.returncode != 0:
        raise RuntimeError((p.stdout + p.stderr)[-2000:])


def tables():
    _run("paper_tables.py")
    return OUT / "paper_tables.pkl"


def pew():
    import os
    _run("fig_pew_attendance.py", HERE.parent / "pew", {"PEW_W143_SAV": os.environ.get("PEW_W143_SAV", "")})
    return HERE.parent / "pew" / "output" / "figures" / "pew_attendance_hamas_oct7_paper.png"


def predictors():
    _run("run_stereo_factors.py")


def favorability():
    _run("build_fav_doc.py")


FD, W3 = OUT / "figures" / "favdoc", OUT / "figures" / "writeup3"
TABLE_LABELS = ["Table 1", "Table 2", "Table 3", "Table A1", "Table D1", "Table D2", "Table D3", "Table D4"]
DESC_TABLES = ["Table 1", "Table D1", "Table D2", "Table D3", "Table D4"]
# label -> (draw function, recompute function or None)
FIGS = {"Figure 1": (fig_1, re_three_descriptives), "Figure 2": (fig_2, re_three_descriptives),
        "Figure 3": (fig_3, None), "Figure 4": (fig_4, None), "Figure 5": (fig_5, None), "Figure 6": (fig_6, None),
        "Figure A1": (fig_A1, None), "Figure A2": (fig_A2, re_three_descriptives),
        "Figure B1": (fig_B1, re_odds_ratios), "Figure B2": (fig_B2, re_odds_ratios),
        "Figure B3": (fig_B3, re_confounding_or), "Figure B4": (fig_B4, re_covariate_or),
        "Figure C1": (fig_C1, None)}
FAV = {"Favorability Figure 1": "D1_religions", "Favorability Figure 2": "D2_other_religions",
       "Favorability Figure 3": "D3_stereotypes", "Favorability Figure 4": "D4_statements",
       "Favorability Figure 5": "D5_all_factors", "Favorability Figure A1": "A2_split",
       "Favorability Figure A2a": "A3a_items", "Favorability Figure A2b": "A3b_items"}
PRED = {"Predictors Figure 1a": "stereo_all_factors_a", "Predictors Figure 1b": "stereo_all_factors_b"}
QUICK = set(k for k, v in FIGS.items() if v[1]) | set(DESC_TABLES) | {"Figure E1"} | set(PRED)


def regenerate(label, mode="redraw"):
    """Returns the path of the new figure (or of paper_tables.pkl for a table)."""
    if mode == "recompute" and label not in QUICK:
        raise ValueError(f"{label} uses bootstrapped estimates: recompute it with the full rerun (RERUN in Step 2).")
    if label in FIGS:
        draw, re = FIGS[label]
        if mode == "recompute":
            re()
        fig = draw(*load())
        REGEN.mkdir(parents=True, exist_ok=True)
        path = REGEN / f"{label.replace(' ', '_')}.png"
        fig.savefig(path)
        plt.close(fig)
        return path
    if label in TABLE_LABELS:
        if mode == "recompute":
            re_descriptive_tables()
        return tables()
    if label == "Figure E1":
        return pew()                   # quick: redraw and recompute are the same script
    if label in PRED:
        predictors()                   # quick: recomputes both Predictors figures
        return W3 / f"{PRED[label]}.png"
    if label in FAV:
        favorability()                 # redraws all Favorability figures from fav_doc_results.pkl
        return FD / f"{FAV[label]}.png"
    raise KeyError(label)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for k in list(FIGS) + TABLE_LABELS + ["Figure E1"] + list(PRED) + list(FAV):
            print(k, "(redraw, recompute)" if k in QUICK else "(redraw)")
    else:
        t0 = time.time()
        out = regenerate(sys.argv[2], sys.argv[1])
        print(f"{out}\n{time.time() - t0:.1f}")
