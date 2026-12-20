"""
Generate the Google Colab notebook from adl_core.py and adl_plots.py, so the notebook
always runs the same code as the pipeline.

    ../.venv/bin/python build_notebook.py   ->  ../outputs/ADL_2017_Muslim_antisemitism_analysis.ipynb
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "ADL_2017_Muslim_antisemitism_analysis.ipynb"


def module_source(name):
    src = (HERE / name).read_text()
    return "\n".join(l for l in src.splitlines() if not l.startswith("from __future__"))


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text, hidden=False):
    c = nbf.v4.new_code_cell(text.strip())
    if hidden:
        c.metadata["cellView"] = "form"
        c.metadata["collapsed"] = True
    return c


cells = []

cells.append(md("""
# Antisemitic stereotypes among US Muslims and non-Muslims (ADL 2017)

This notebook reproduces the analysis in the report and deck and lets you change the main choices.

**How to use it**

1. Put this notebook and `ADL 2017 Combined File selected data PLAY.xlsx` in the same Google Drive folder
   (default: `My Drive/ADL_analysis/`).
2. Change the settings in the **Settings** cell if you want (form fields on the right).
3. Choose **Runtime → Run all**. The first run asks for permission to read your Google Drive.

Each section prints a table and/or a figure. The code that does the work is in the collapsed cell
**Analysis functions**; it is the same code as `code/adl_core.py` and `code/adl_plots.py` in the project folder.

**What the main analysis does**

* Antisemitism = number of 11 stereotypes rated "probably true" (0–11), grouped into levels
  (default: None 0, Some 1–2, Moderate 3–5, Elevated 6–8, Extreme 9–11).
* The 21 general-sample respondents who say they are Muslim (Q68) are analysed as Muslims (weight 1 by default).
* For each level, a weighted logistic regression of *being at that level vs any other level* on a Muslim indicator,
  unadjusted and adjusted for the chosen covariates.
* Results are shown as adjusted percentages, **prevalence ratios** (risk ratios) and percentage-point differences
  (marginal standardization, bootstrap CIs), with **odds ratios** alongside (survey-linearized CIs).
"""))

cells.append(md("## Settings"))
cells.append(code('''
#@title Settings { run: "auto" }
#@markdown **Data file** (path in Google Drive after mounting; the file is read from here)
DATA_PATH = "/content/drive/MyDrive/ADL_analysis/ADL 2017 Combined File selected data PLAY.xlsx"  #@param {type:"string"}

#@markdown **Weights**
USE_WEIGHTS = True  #@param {type:"boolean"}
#@markdown How the two groups' weights relate: `sample` = each group sums to its own n; `population` = Muslims are 1.1% of the weighted total
WEIGHT_SCALING = "sample"  #@param ["sample", "population"]

#@markdown **The 21 general-sample Muslims**
MOVE_GENERAL_MUSLIMS = True  #@param {type:"boolean"}
#@markdown Their weight if moved: `one` = 1.0 (mean oversample weight), `keep` = original general-sample weight, `exclude` = drop them
MOVED_WEIGHT = "one"  #@param ["one", "keep", "exclude"]

#@markdown **Covariates to adjust for**
ADJ_AGE = True  #@param {type:"boolean"}
ADJ_SEX = True  #@param {type:"boolean"}
ADJ_EDUCATION = True  #@param {type:"boolean"}
ADJ_RACE = True  #@param {type:"boolean"}
ADJ_REGION = True  #@param {type:"boolean"}
ADJ_MARITAL = False  #@param {type:"boolean"}
ADJ_ATTENDANCE = False  #@param {type:"boolean"}

#@markdown **Antisemitism levels**: lower edge of each level (first must be 0), and one label per level
BIN_EDGES = "0, 1, 3, 6, 9"  #@param {type:"string"}
BIN_LABELS = "None, Some, Moderate, Elevated, Extreme"  #@param {type:"string"}

#@markdown **Comparison**: `each_level` = at the level vs any other level (main); `at_or_above` = at the level or higher; `vs_reference` = each level vs the lowest (multinomial; odds ratios only)
COMPARISON = "each_level"  #@param ["each_level", "at_or_above", "vs_reference"]

#@markdown **Bootstrap resamples** for prevalence-ratio CIs (0 = point estimates only, faster)
N_BOOT = 300  #@param {type:"slider", min:0, max:1000, step:50}

#@markdown **Run the sensitivity analyses** (slower)
RUN_SENSITIVITY = True  #@param {type:"boolean"}
'''))

cells.append(code("#@title Analysis functions (no need to edit; double-click to show the code)\n"
                  "from __future__ import annotations\n\n"
                  "# ======================= adl_core.py =======================\n"
                  + module_source("adl_core.py") +
                  "\n\n# ======================= adl_plots.py =======================\n"
                  + module_source("adl_plots.py").replace("import matplotlib\nimport matplotlib.pyplot as plt",
                                                          "import matplotlib\nimport matplotlib.pyplot as plt")
                  + "\n\nset_style()\nprint('Analysis functions loaded.')", hidden=True))

cells.append(md("## 1. Load the data"))
cells.append(code('''
import os
import numpy as np
import pandas as pd
from IPython.display import display

pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 200)

path = os.environ.get("ADL_DATA_PATH", DATA_PATH)
if not os.path.exists(path):
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        pass
if not os.path.exists(path):
    # fall back to uploading the file by hand
    from google.colab import files
    print("Data file not found at", path, "- please upload it.")
    up = files.upload()
    path = list(up.keys())[0]

raw = load_raw(path)
print(f"Loaded {len(raw):,} respondents:", raw["sample"].value_counts().to_dict())
'''))

cells.append(md("## 2. Settings check and analysis dataset"))
cells.append(code('''
edges = [int(x) for x in BIN_EDGES.split(",")]
labels = [x.strip() for x in BIN_LABELS.split(",")]
assert edges[0] == 0 and edges == sorted(edges) and edges[-1] <= 11, "Bin edges must start at 0 and increase (max 11)."
assert len(edges) == len(labels), "Give one label per bin edge."

cov_flags = {"Age group": ADJ_AGE, "Sex": ADJ_SEX, "Education": ADJ_EDUCATION, "Race/ethnicity": ADJ_RACE,
             "Region": ADJ_REGION, "Marital status": ADJ_MARITAL, "Religious attendance": ADJ_ATTENDANCE}
COVS = [c for c, on in cov_flags.items() if on]

df = build_analysis_frame(raw, edges, labels, MOVE_GENERAL_MUSLIMS, MOVED_WEIGHT, WEIGHT_SCALING)
levels = list(df["as_level"].cat.categories)
ranges = bin_ranges(edges)
lev_titles = {l: f"{l} ({r})" for l, r in zip(levels, ranges)}
W = USE_WEIGHTS
wlabel = "weighted" if W else "unweighted"
if not W:
    df["weight_used"] = 1.0
print("Levels:", ", ".join(f"{l} = {r}" for l, r in zip(levels, ranges)))
print("Covariates:", ", ".join(COVS) if COVS else "none")
print("Weights:", wlabel, "| general-sample Muslims moved:", MOVE_GENERAL_MUSLIMS, f"(weight: {MOVED_WEIGHT})")
print()
print("Analysis groups:", df["group"].value_counts().to_dict())
print("General-sample respondents who self-identify as Muslim:", int(((raw["sample"] == "General") & (raw["RELIGION"] == 2)).sum()))
print("Check: index equals the file's Q7_11ptScale for all respondents:", bool((df["as_index"] == df["Q7_11ptScale"]).all()))
'''))

cells.append(md("""
## 3. Descriptive statistics: dataset as delivered

Original sample membership and original weights (the 21 general-sample Muslims are still in the general sample here).
`n` = unweighted count, `%` = unweighted column %, `wt %` = weighted column %. The combined weighted column mixes two
samples each weighted to its own population, so it is not a population estimate.
"""))
cells.append(code('''
asis = df.copy()
asis["weight_asis"] = asis["weight_orig"]
for c, lab in TF_ITEMS.items():
    asis[lab] = pd.Categorical(np.where(asis[c] == 1, "Probably true", np.where(asis[c] == 2, "Probably false", "DK/refused")),
                               categories=["Probably true", "Probably false", "DK/refused"])
groups_asis = {"Combined": asis.index == asis.index, "General sample": asis["sample"] == "General",
               "Muslim oversample": asis["sample"] == "Oversample"}
demo = ["Religion (Q68)"] + list(COVARIATES)
attitude = [v[0] for v in EXTRA_ITEMS.values()]
t_asis = describe(asis, None, groups_asis, demo + attitude + list(TF_ITEMS.values()), weight_col="weight_asis",
                  cont_vars=["Q7_11ptScale", "Index6Plus", "Age"])
display(t_asis.round(1))
'''))

cells.append(md("""## 4. Descriptive statistics: Muslims vs non-Muslims (analysis groups)

The second table gives, for each variable, a survey-weighted test of whether its distribution differs between the
groups (`p`) and the standardized mean difference (`SMD`; above 0.1 is usually read as a meaningful imbalance). With
samples this large, small differences reach significance, so the SMD is the better guide to size."""))
cells.append(code('''
df["Antisemitism level"] = pd.Categorical(df["as_level"].map(lev_titles), categories=list(lev_titles.values()))
wcol = "weight" if W else "weight_used"
groups = {"Non-Muslim": df["group"] == "Non-Muslim", "Muslim": df["group"] == "Muslim"}
t_grp = describe(df, None, groups, ["Antisemitism level"] + list(COVARIATES) + attitude, weight_col=wcol,
                 cont_vars=["as_index", "Elevated+ (6+ stereotypes)", "Age"])
display(t_grp.round(1))

# Which differences matter: survey-weighted Wald test (p) and standardized mean difference (SMD > 0.1 = meaningful)
tests = group_difference_tests(df, ["Antisemitism level"] + list(COVARIATES) + attitude,
                               cont_vars=["as_index", "Age"], weighted=W)
tests["p"] = tests["p"].map(fmt_p)
display(tests.round(2).set_index("Variable"))
'''))

cells.append(md("## 5. Raw distributions"))
cells.append(code('''
dist = level_distribution(df, weighted=W)
dfp = df.copy()
if not W:
    dfp["weight"] = 1.0
fig = fig_distribution(dist, dfp, ranges, weighted=W); plt.show()

item_pct = pd.DataFrame({g: [100 * np.average(df.loc[m, c + "_true"], weights=df.loc[m, wcol]) for c in TF_ITEMS]
                         for g, m in groups.items()}, index=list(TF_ITEMS.values()))
fig = fig_items(item_pct); plt.show()
display(dist.pivot(index="level", columns="group", values="pct").loc[levels].round(1))
'''))

cells.append(md("""
## 6. Main result: Muslims vs non-Muslims at each level

* **Prevalence ratio** = (% of Muslims at the level) / (% of non-Muslims at the level). Adjusted values come from the
  logistic models by marginal standardization (everyone predicted as Muslim, then as non-Muslim, averaged over the
  sample). Unadjusted values equal the observed percentages.
* **Odds ratio** from the same models; further from 1 than the prevalence ratio when a level is common.
"""))
cells.append(code('''
rcomp = "at_or_above" if COMPARISON == "at_or_above" else "each_level"
risk_un = risk_table(df, [], W, rcomp, N_BOOT)
risk_adj = risk_table(df, COVS, W, rcomp, N_BOOT)
or_un = muslim_or(df, [], W, COMPARISON)
or_adj = muslim_or(df, COVS, W, COMPARISON)

rlabels = [lev_titles.get(l, l) for l in risk_adj["level"]]
if N_BOOT > 0:
    fig = fig_risk(risk_un, risk_adj, rlabels); plt.show()
fig = fig_or_each(or_un, or_adj, [lev_titles.get(l, l) if COMPARISON != "vs_reference" else f"{l} vs {levels[0]}"
                                  for l in or_adj["level"]]); plt.show()

def fmt(r, est, lo, hi):
    d = 2 if r[est] < 1 else 1
    return f"{r[est]:.{d}f} ({r[lo]:.{d}f}-{r[hi]:.{d}f})" if lo in r and pd.notna(r[lo]) else f"{r[est]:.{d}f}"

summary = pd.DataFrame({
    "Muslim % (adj)": risk_adj["pct_muslim"].round(1).values,
    "Non-Muslim % (adj)": risk_adj["pct_nonmuslim"].round(1).values,
    "PR unadjusted": [fmt(r, "RR", "RR_lo", "RR_hi") for _, r in risk_un.iterrows()],
    "PR adjusted": [fmt(r, "RR", "RR_lo", "RR_hi") for _, r in risk_adj.iterrows()],
    "Difference, pts (adj)": risk_adj["RD"].round(1).values,
}, index=risk_adj["level"])
if COMPARISON != "vs_reference":
    summary["OR unadjusted"] = [fmt(r, "OR", "CI_low", "CI_high") for _, r in or_un.iterrows()]
    summary["OR adjusted"] = [fmt(r, "OR", "CI_low", "CI_high") for _, r in or_adj.iterrows()]
print(f"Muslims vs non-Muslims ({wlabel}); adjusted for: {', '.join(COVS) or 'nothing'}")
display(summary)
if COMPARISON == "vs_reference":
    print("Odds ratios, each level vs", levels[0]); display(or_adj.round(2))
'''))

cells.append(md("""
## 7. Effects of the adjustment variables

**(a)** Adjusted prevalence ratio for every covariate level vs its reference (one panel per level), computed the same
way as the Muslim estimate. **(b)** How the Muslim prevalence ratio changes when each covariate is added alone
(`+ X only`) or removed from the full model (`Full − X`). **(c)** The same covariate effects as odds ratios.
"""))
cells.append(code('''
if COVS:
    refs = {c: COVARIATES[c][2] for c in COVS}
    cov_rr = covariate_rr_table(df, COVS, W, rcomp, n_boot=N_BOOT)
    cov_rr.attrs["titles"] = lev_titles
    if N_BOOT > 0:
        fig = fig_covariates(as_plot_frame(cov_rr, "RR"), COVS, refs,
                             xlabel="Prevalence ratio (log scale), adjusted models"); plt.show()
    cov_or = covariate_or_table(df, COVS, W, COMPARISON)
    cov_or.attrs["titles"] = lev_titles
    conf = risk_confounding_table(df, COVS, W, rcomp, n_boot=min(N_BOOT, 200))
    conf.attrs["titles"] = lev_titles
    if N_BOOT > 0:
        fig = fig_confounding(as_plot_frame(conf, "RR"), xlabel="Prevalence ratio, Muslims vs non-Muslims (log scale)")
        plt.show()
    display(conf.pivot(index="model", columns="level", values="RR")[list(dict.fromkeys(conf["level"]))].round(2))
    fig = fig_covariates(cov_or, COVS, refs); plt.show()
else:
    print("No covariates selected.")
'''))

cells.append(md("## 8. Weighted vs unweighted (always computed, whatever the setting above)"))
cells.append(code('''
rows = []
for wflag, wl in [(False, "unweighted"), (True, "weighted")]:
    for cv, al in [([], "unadjusted"), (COVS, "adjusted")]:
        r = risk_table(df, cv, wflag, rcomp, n_boot=0).set_index("level")["RR"]
        o = muslim_or(df, cv, wflag, COMPARISON).set_index("level")["OR"]
        rows.append(pd.DataFrame({"PR": r, "OR": o}).assign(weights=wl, adjustment=al))
wu = pd.concat(rows).reset_index().pivot_table(index="level", columns=["weights", "adjustment"], values=["PR", "OR"])
display(wu.round(2))
'''))

cells.append(md("""
## 9. Sensitivity analyses

Adjusted prevalence ratios when the weights, the treatment of the 21 general-sample Muslims, or the covariate set change.
"""))
cells.append(code('''
if RUN_SENSITIVITY:
    specs = [
        ("Current settings", dict(), W, COVS),
        ("Unweighted", dict(), False, COVS),
        ("21 moved, keep original weights", dict(moved_weight="keep"), W, COVS),
        ("21 general-sample Muslims excluded", dict(moved_weight="exclude"), W, COVS),
        ("21 left as non-Muslims (as delivered)", dict(move_general_muslims=False), W, COVS),
        ("Muslims weighted to 1.1% of population", dict(weight_scaling="population"), W, COVS),
        ("+ marital status, religious attendance", dict(), W, list(dict.fromkeys(COVS + ["Marital status", "Religious attendance"]))),
    ]
    sens = []
    for name, kw, wflag, cv in specs:
        args = dict(move_general_muslims=MOVE_GENERAL_MUSLIMS, moved_weight=MOVED_WEIGHT, weight_scaling=WEIGHT_SCALING)
        args.update(kw)
        d = build_analysis_frame(raw, edges, labels, **args)
        t = risk_table(d, cv, wflag, rcomp, n_boot=min(N_BOOT, 200))
        t["spec"] = name
        sens.append(t)
    sens = pd.concat(sens, ignore_index=True)
    sens.attrs["titles"] = lev_titles
    if N_BOOT > 0:
        fig = fig_sensitivity(as_plot_frame(sens, "RR"), "Current settings",
                              xlabel="Adjusted prevalence ratio, Muslims vs non-Muslims (log scale)"); plt.show()
    display(sens.pivot(index="spec", columns="level", values="RR")[list(dict.fromkeys(sens["level"]))].round(2))
'''))

cells.append(md("## 10. Save the tables (Excel, next to the data file)"))
cells.append(code('''
out_path = os.path.join(os.path.dirname(path) or ".", "ADL_notebook_results.xlsx")
with pd.ExcelWriter(out_path) as xw:
    def flat(t):
        t = t.copy(); t.columns = [" | ".join(map(str, c)) for c in t.columns]; return t.reset_index()
    flat(t_asis).to_excel(xw, sheet_name="desc_as_delivered", index=False)
    flat(t_grp).to_excel(xw, sheet_name="desc_by_group", index=False)
    tests.to_excel(xw, sheet_name="group_tests", index=False)
    summary.to_excel(xw, sheet_name="main_result")
    risk_adj.to_excel(xw, sheet_name="prevalence_adjusted", index=False)
    or_adj.to_excel(xw, sheet_name="odds_ratios_adjusted", index=False)
    wu.to_excel(xw, sheet_name="weighted_vs_unweighted")
    if COVS:
        cov_rr.to_excel(xw, sheet_name="covariate_PRs", index=False)
        cov_or.to_excel(xw, sheet_name="covariate_ORs", index=False)
        conf.to_excel(xw, sheet_name="adjustment_effects", index=False)
    if RUN_SENSITIVITY:
        sens.to_excel(xw, sheet_name="sensitivity", index=False)
print("Saved", out_path)
'''))

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"colab": {"provenance": [], "toc_visible": True},
               "kernelspec": {"name": "python3", "display_name": "Python 3"},
               "language_info": {"name": "python"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("Wrote", OUT)
