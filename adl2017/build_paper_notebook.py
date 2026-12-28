"""
Build ADL_2017_paper_reproduction.ipynb: a simple Colab notebook that reruns the whole analysis and shows every
figure and table in the revised paper, plus the Predictors and Favorability analyses. All code cells are hidden
(Colab forms); each figure and table has its own heading in the table of contents.

    python build_paper_notebook.py <code_dir> <pew_dir> <captions.json> <out.ipynb>
"""
import json
import sys
from pathlib import Path

import nbformat as nbf

CODE, PEW, CAPS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
caps = json.loads(CAPS.read_text()) if CAPS.exists() else {}   # captions are taken from the manuscript

CODE_FILES = ["adl_core.py", "adl_three.py", "adl_fav.py", "adl_plots.py", "adl_plots3.py", "run_all.py",
              "run_three_groups.py", "run_writeup3.py", "fig3_three_comparisons.py", "run_favadj.py",
              "run_politics_sensitivity.py", "replot_paper.py", "run_sensitivity.py", "sens_text.py",
              "build_report.py", "build_report3.py", "paper_tables.py", "run_fav_doc.py", "build_fav_doc.py",
              "run_stereo_factors.py", "paper_figures.py"]
SAVED, REDRAW, RECOMPUTE = "Show saved", "Redraw from saved estimates", "Recompute from raw data"
PEW_FILES = ["common.py", "fig_pew_attendance.py"]
STEPS = [("code", "run_all.py", "Muslims vs non-Muslims"),
         ("code", "run_three_groups.py", "Muslims vs Christians"),
         ("code", "run_writeup3.py", "Paper figures"),
         ("code", "fig3_three_comparisons.py", "Figure 3"),
         ("code", "run_favadj.py", "Adjustment for opinion of Jews"),
         ("code", "run_politics_sensitivity.py", "Opinions of Trump and Obama"),
         ("code", "replot_paper.py", "Figures 6 and C1"),
         ("code", "run_sensitivity.py", "Further sensitivity analyses"),
         ("code", "paper_tables.py", "Paper tables"),
         ("code", "run_fav_doc.py", "Favorability analysis"),
         ("code", "build_fav_doc.py", "Favorability figures"),
         ("code", "run_stereo_factors.py", "Predictors analysis"),
         ("pew", "fig_pew_attendance.py", "Appendix E (Pew 2024)")]

cells = []


def md(t):
    cells.append(nbf.v4.new_markdown_cell(t.strip()))


def code(title, body):
    c = nbf.v4.new_code_cell(f"#@title {title}\n{body.strip()}")
    c.metadata["cellView"] = "form"          # Colab shows only the title; 'Show code' reveals the code
    cells.append(c)


W3, PAPER, FD = 'FIG / "writeup3"', 'FIG / "paper"', 'FIG / "favdoc"'
PEWFIG = 'WORK / "pew" / "output" / "figures" / "pew_attendance_hamas_oct7_paper.png"'
PAPER_ITEMS = [
    ("Main text", [("Table 1", None), ("Figure 1", f'{W3} / "fig1_distribution.png"'),
                   ("Figure 2", f'{W3} / "fig2_items.png"'), ("Figure 3", f'{W3} / "fig3_three_comparisons.png"'),
                   ("Table 2", None), ("Figure 4", f'{W3} / "fig5_covariates.png"'),
                   ("Figure 5", f'{W3} / "fig6_confounding.png"'), ("Figure 6", f'{PAPER} / "fig6_opinion_of_jews.png"'),
                   ("Table 3", None)]),
    ("Appendix A. Weighted versus unweighted", [("Figure A1", f'{W3} / "figA1_weighted_vs_unweighted.png"'),
                                                 ("Table A1", None),
                                                 ("Figure A2", f'{W3} / "figA2_distribution_unweighted.png"')]),
    ("Appendix B. Odds ratios and alternative comparisons", [
        ("Figure B1", f'{W3} / "figB1_odds_ratios.png"'), ("Figure B2", f'{W3} / "figB2_alternative_comparisons.png"'),
        ("Figure B3", f'{W3} / "figB3_confounding_odds_ratios.png"'),
        ("Figure B4", f'{W3} / "figB4_covariates_odds_ratios.png"')]),
    ("Appendix C. Sensitivity analyses", [("Figure C1", f'{PAPER} / "figC1_sensitivity.png"')]),
    ("Appendix D. Descriptive tables", [("Table D1", None), ("Table D2", None), ("Table D3", None), ("Table D4", None)]),
    ("Appendix E. Pew 2024", [("Figure E1", PEWFIG)]),
]
PRED = [("Figure 1a", f'{W3} / "stereo_all_factors_a.png"', "**Figure 1a.** Views of Jews, Israel and religion."),
        ("Figure 1b", f'{W3} / "stereo_all_factors_b.png"',
         "**Figure 1b.** Demographics and three questions asked of the Muslim oversample only. Adjusted difference in "
         "the mean number of stereotypes endorsed (0–11) between respondents at each answer and everyone else in their "
         "group (one-vs-rest): Muslims blue, Christians green, all others orange. Left: adjusted for age group, sex, "
         "education, race/ethnicity and region. Right: also adjusted for every other factor shown. Weighted linear "
         "regression; lines are 95% CIs; arrows mark intervals that extend past the axis.")]
FAV = [
    ("Figure 1", "D1_religions.png", "**Figure 1.** % with a favorable opinion of each group, with 95% CI."),
    ("Figure 2", "D2_other_religions.png", "**Figure 2.** % favorable toward Jews by how many other religious groups "
     "(Christians, Hindus, Buddhists) are rated favorably. n: Muslims; non-Muslims."),
    ("Figure 3", "D3_stereotypes.png", "**Figure 3.** % favorable toward Jews by number of 11 antisemitic statements "
     "rated 'probably true'. n: Muslims; non-Muslims."),
    ("Figure 4", "D4_statements.png", "**Figure 4.** The 11 antisemitic statements: answers of Muslims (top) and "
     "non-Muslims (bottom); middle: adjusted ratio of % favorable toward Jews, 'probably true' vs any other answer; "
     "right: % favorable among those answering 'probably true' (dashed: all respondents). Lines: 95% CI."),
    ("Figure 5", "D5_all_factors.png", "**Figure 5.** Each category vs all other categories of the same factor. Left: "
     "adjusted for demographics. Right: also adjusted for all other factors. Above 1: more often favorable toward "
     "Jews. Lines: 95% CI; arrows: CI extends past the axis."),
    ("Figure A1", "A2_split.png", "**Figure A1.** Weighted % favorable, giving no rating, or unfavorable toward Jews, "
     "by key factors. Unlabeled segments are under 7%."),
    ("Figure A2a", "A3a_items.png", "**Figure A2a.** Opinion of Jews by answer to each antisemitic statement (most "
     "endorsed by Muslims first)."),
    ("Figure A2b", "A3b_items.png", "**Figure A2b.** As A2a, less endorsed statements."),
]

# ---------------------------------------------------------------- intro
contents = [f"* **{sec}:** " + ", ".join(l for l, _ in its) for sec, its in PAPER_ITEMS]
md(f"""
# ADL 2017: antisemitic stereotypes by religious affiliation
### Reproduces every figure and table in the paper

**To see the results:** choose **Runtime → Run all** and allow access to Google Drive when asked. This loads the
saved results (about a minute).

**To recompute everything from the raw data:** tick **RERUN** in Step 2 first. This takes about an hour on Colab's free
computers (about 6 minutes on a laptop); random seeds are fixed, so the numbers come out the same.

**To find a figure:** open the table of contents (the ☰ icon on the left) and click it. Every figure and table is
already shown below from the last run, so you can also just scroll.

**To regenerate one figure or table:** after Steps 1–3 have run, pick an option in that cell's menu and run the cell
(the ▶ button):
* *Redraw from saved estimates*: redraws it with the plotting code (every item; under a minute).
* *Recompute from raw data*: recomputes its estimates from the survey data, then redraws it. Offered for items without
  bootstrapping: Tables 1 and D1–D4, Figures 1, 2, A2, B1–B4 and E1, and the Predictors figures (up to a couple of
  minutes on Colab). Items with bootstrapped confidence intervals are recomputed by the full rerun.

**Show code** under any figure shows the code that draws it (and recomputes it, where offered); shared helpers are in
the *Figure helpers* cell. Regenerated items stay in this session only; the saved results in Drive are not changed.

The data are in the **ADL_Shared** folder: `ADL 2017 Combined File selected data PLAY.xlsx` and `Pew Israel.sav`
(Pew Research Center, American Trends Panel Wave 143, 2024). If ADL_Shared was shared with you, add it to your Drive
first: in Drive, right-click **ADL_Shared → Organize → Add shortcut → My Drive**.

**Contents**
{chr(10).join(contents)}
* **Related analyses:** Predictors of more stereotypes; Favorability toward Jews among US Muslims
""")

# ---------------------------------------------------------------- setup + run
md("# 1. Run the analysis")
code("Step 1: connect to Google Drive and find the data", '''
import os, shutil, subprocess, sys, time
from pathlib import Path
ADL_FILE, PEW_FILE = "ADL 2017 Combined File selected data PLAY.xlsx", "Pew Israel.sav"

def find_folder():
    root = Path("/content/drive")
    places = [root / "MyDrive/ADL_analysis/ADL_Shared", root / "MyDrive/ADL_Shared"]
    places += sorted(root.glob(".shortcut-targets-by-id/*/ADL_Shared"))
    places += sorted(root.glob(".shortcut-targets-by-id/*/*/ADL_Shared"))
    for p in places:
        if (p / ADL_FILE).exists():
            return p
    for hit in (root / "MyDrive").rglob(ADL_FILE):
        return hit.parent
    raise FileNotFoundError("Can't find the ADL_Shared folder. In Google Drive, right-click ADL_Shared > "
                            "Organize > Add shortcut > My Drive, then run this cell again.")

try:
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_DIR, WORK = find_folder(), Path("/content/adl")
except ImportError:                                   # outside Colab (used to test the notebook)
    DATA_DIR, WORK = Path(os.environ["ADL_DRIVE_DIR"]), Path(os.environ.get("ADL_WORK", "adl_work")).resolve()

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "reportlab", "python-docx", "pyreadstat",
                "statsmodels", "openpyxl", "xlsxwriter"], capture_output=True)
for d in ("code", "pew", "outputs", "logs"):
    (WORK / d).mkdir(parents=True, exist_ok=True)
shutil.copy(DATA_DIR / ADL_FILE, WORK / ADL_FILE)
PEW_PATH = DATA_DIR / PEW_FILE
os.chdir(WORK)
print("✓ Data folder:", DATA_DIR)
print("✓ ADL data found")
print("✓ Pew data found" if PEW_PATH.exists() else "✗ Pew data not found: Appendix E will be skipped")
''')

src = {f"code/{n}": (CODE / n).read_text() for n in CODE_FILES}
src.update({f"pew/{n}": (PEW / n).read_text() for n in PEW_FILES})
code("Step 2: load the saved results, or recompute everything", f'''
# The analysis scripts (identical to the project's code/ folder) are written to the working folder and run in order.
# Each script's full output goes to logs/; the scripts are also saved to reproduction_outputs/code in Drive (Step 3).
RERUN = False  #@param {{type:"boolean"}}
#@markdown Unticked: load the results saved in ADL_Shared/reproduction_outputs (about a minute).
#@markdown Ticked: recompute everything from the raw data (about an hour on Colab) and save the new results there.
SCRIPTS = {json.dumps(src, indent=0)}
for rel, text in SCRIPTS.items():
    (WORK / rel).write_text(text)
SAVED_DIR = DATA_DIR / "reproduction_outputs"
if not RERUN and not (SAVED_DIR / "outputs" / "paper_tables.pkl").exists():
    print("No saved results found, so everything will be recomputed (about an hour).")
    RERUN = True
if not RERUN:
    shutil.copytree(SAVED_DIR / "outputs", WORK / "outputs", dirs_exist_ok=True)
    if (SAVED_DIR / "pew_output").exists():
        shutil.copytree(SAVED_DIR / "pew_output", WORK / "pew" / "output", dirs_exist_ok=True)
    print("✓ Loaded the saved results from", SAVED_DIR)

STEPS = {STEPS!r}
t_all = time.time()
for folder, script, what in (STEPS if RERUN else []):
    if folder == "pew" and not PEW_PATH.exists():
        print(f"– {{what}}: skipped (no Pew data)")
        continue
    t0 = time.time()
    env = {{**os.environ, "MPLBACKEND": "Agg", "PEW_W143_SAV": str(PEW_PATH)}}
    p = subprocess.run([sys.executable, script], cwd=WORK / folder, capture_output=True, text=True, env=env)
    (WORK / "logs" / f"{{script}}.log").write_text(p.stdout + p.stderr)
    if p.returncode != 0:
        print((p.stdout + p.stderr)[-3000:])
        raise RuntimeError(f"{{script}} failed (log above)")
    print(f"✓ {{what}} ({{time.time() - t0:.0f}} s)")
if RERUN:
    print(f"Done in {{(time.time() - t_all) / 60:.1f}} min")
''')
code("Step 3: save new results to Drive (reproduction_outputs folder)", '''
OUT, FIG = WORK / "outputs", WORK / "outputs" / "figures"
if not RERUN:
    print("Nothing to save: the saved results were loaded.")
elif "google.colab" in sys.modules:
    dest = DATA_DIR / "reproduction_outputs"
    shutil.copytree(OUT, dest / "outputs", dirs_exist_ok=True)
    shutil.copytree(WORK / "code", dest / "code", dirs_exist_ok=True)
    if (WORK / "pew" / "output").exists():
        shutil.copytree(WORK / "pew" / "output", dest / "pew_output", dirs_exist_ok=True)
    print("✓ Figures, tables (CSV) and code saved to", dest)
else:
    print("Outputs are in", OUT)
''')

# ---------------------------------------------------------------- per-item code, taken from paper_figures.py
import ast
PF_SRC = (CODE / "paper_figures.py").read_text()
PF_TREE = ast.parse(PF_SRC)
PF_FUNCS = {n.name: ast.get_source_segment(PF_SRC, n) for n in PF_TREE.body if isinstance(n, ast.FunctionDef)}


def fn(name, rename=None):
    src = PF_FUNCS[name]
    return src.replace(f"def {name}(", f"def {rename}(", 1) if rename else src


HELPERS = ["load", "save_results", "_ctx", "_style", "_cov_setup", "_ok", "_frames", "load_fav", "_fav_overall",
           "load_pred"]
helper_code = "\n\n\n".join(fn(h) for h in HELPERS)
code("Figure helpers (shared by the cells below)", f"""
# Shared helpers for the figure and table cells: loading the saved results, plot style, and displaying an item.
import pickle, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Image, Markdown, display
sys.path.insert(0, str(WORK / "code"))
import adl_core as A
import adl_plots as P
import adl_plots3 as P3
import adl_three as T
from run_all import DATA, SETTINGS
warnings.filterwarnings("ignore")
np.seterr(all="ignore")
REGEN = OUT / "figures" / "regen"
SIX, LAB6 = "Elevated or higher", "Elevated or very elevated (6+)"
AS_DELIVERED = "21 left in the general sample (as delivered)"
vsN = lambda t: t.assign(group="vsN")
vsC = lambda t: t[t["group"] == "Muslim"].assign(group="vsC")


{helper_code}


def show_item(label, action, saved, caption, draw=None, recompute=None, loader=load, dpi=None, width=900):
    \"\"\"Show the saved figure, or redraw it (and first recompute its estimates, if asked).\"\"\"
    path = Path(saved)
    if action != "Show saved":
        t0 = time.time()
        if action.startswith("Recompute") and recompute is not None:
            print("Recomputing from the raw data ...")
            recompute()
        if draw is not None:
            print("Drawing ...")
            fig = draw(*loader())
            REGEN.mkdir(parents=True, exist_ok=True)
            path = REGEN / f"{{label.replace(' ', '_')}}.png"
            fig.savefig(path, dpi=dpi)
            plt.close(fig)
        print(f"✓ Done in {{time.time() - t0:.0f}} s")
    display(Image(filename=str(path), width=width))
    display(Markdown(caption))


TABLES = pickle.load(open(OUT / "paper_tables.pkl", "rb"))


def show_table(label, action, caption, recompute=None):
    \"\"\"Show the saved table, or rebuild it (and first recompute its estimates, if asked).\"\"\"
    global TABLES
    if action != "Show saved":
        t0 = time.time()
        if action.startswith("Recompute") and recompute is not None:
            print("Recomputing from the raw data ...")
            recompute()
        print("Building the table (layout from build_report3.py) ...")
        p = subprocess.run([sys.executable, "paper_tables.py"], cwd=WORK / "code", capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError((p.stdout + p.stderr)[-2000:])
        TABLES = pickle.load(open(OUT / "paper_tables.pkl", "rb"))
        print(f"✓ Done in {{time.time() - t0:.0f}} s")
    display(Markdown(caption))
    display(HTML(TABLES[label][1].to_html(index=False)))
print("✓ Ready")
""")


def pew_function():
    """The Pew script as one function (same code; names from common.py imported explicitly)."""
    src = (PEW / "fig_pew_attendance.py").read_text()
    csrc = (PEW / "common.py").read_text()
    exported = set()
    for n in ast.parse(csrc).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            exported.add(n.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                for e in ast.walk(t):
                    if isinstance(e, ast.Name):
                        exported.add(e.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                exported.add((a.asname or a.name).split(".")[0])
    used = {e.id for e in ast.walk(ast.parse(src)) if isinstance(e, ast.Name)}
    names = sorted(x for x in exported & used if not x.startswith("_"))
    src = src.replace("from common import *", "from common import " + ", ".join(names))
    src = src.replace("pathlib.Path(__file__).resolve().parent", "PEW_DIR")
    body = "\n".join(("    " + l) if l.strip() else "" for l in src.splitlines())
    return ("def recompute():\n    import os, sys, pathlib, matplotlib\n    os.environ['PEW_W143_SAV'] = str(PEW_PATH)\n"
            "    PEW_DIR = WORK / 'pew'\n"
            "    matplotlib.rcdefaults()             # start from matplotlib's defaults, as a fresh run of the script does\n"
            "    sys.modules.pop('common', None)     # re-import common.py so its chart style is applied again\n" + body)


def menu(label, opts):
    return f'action = "{SAVED}"  #@param {json.dumps(opts)}'


DRAW = {"Figure 1": ("fig_1", "re_three_descriptives"), "Figure 2": ("fig_2", "re_three_descriptives"),
        "Figure 3": ("fig_3", None), "Figure 4": ("fig_4", None), "Figure 5": ("fig_5", None),
        "Figure 6": ("fig_6", None), "Figure A1": ("fig_A1", None), "Figure A2": ("fig_A2", "re_three_descriptives"),
        "Figure B1": ("fig_B1", "re_odds_ratios"), "Figure B2": ("fig_B2", "re_odds_ratios"),
        "Figure B3": ("fig_B3", "re_confounding_or"), "Figure B4": ("fig_B4", "re_covariate_or"),
        "Figure C1": ("fig_C1", None)}
DESC_TABLES = {"Table 1", "Table D1", "Table D2", "Table D3", "Table D4"}
NOTE_RE = "# Recompute from the raw data (offered because this item has no bootstrapped estimates)\n"
NOTE_DRAW = "# Draw (the same plotting calls as the analysis pipeline)\n"


def figure_cell(label, saved, cap):
    d, r = DRAW[label]
    parts = [menu(label, [SAVED, REDRAW] + ([RECOMPUTE] if r else []))]
    if r:
        parts.append(NOTE_RE + fn(r, "recompute"))
    parts.append(NOTE_DRAW + fn(d, "draw"))
    parts.append(f"show_item({label!r}, action, {saved}, {cap!r}, draw{', recompute' if r else ''})")
    code(label, "\n\n".join(parts))


def table_cell(label, cap):
    quick = label in DESC_TABLES
    parts = [menu(label, [SAVED, "Rebuild from saved estimates"] + ([RECOMPUTE] if quick else []))]
    if quick:
        parts.append(NOTE_RE + fn("re_descriptive_tables", "recompute"))
    parts.append("# The table layout is in build_report3.py; paper_tables.py extracts it (see show_table above)\n"
                 f"show_table({label!r}, action, {cap!r}{', recompute' if quick else ''})")
    code(label, "\n\n".join(parts))


# ---------------------------------------------------------------- paper
md("# 2. Paper figures and tables")
for sec, its in PAPER_ITEMS:
    md(f"## {sec}")
    for label, path in its:
        cap = caps.get(label, f"{label}.").replace(f"{label}.", f"**{label}.**", 1)
        if label.startswith("Table"):
            table_cell(label, cap)
        elif label == "Figure E1":
            code(label, "\n\n".join([menu(label, [SAVED, RECOMPUTE]),
                                     "# Recompute from the raw Pew data and redraw (the whole Appendix E script)\n"
                                     + pew_function(),
                                     f"show_item({label!r}, action, {path}, {cap!r}, recompute=recompute)"]))
        else:
            figure_cell(label, path, cap)

# ---------------------------------------------------------------- related
md("# 3. Related analyses (ADL_Shared)")
md("""
## Predictors: what goes with endorsing more stereotypes?
Muslims (n = 826), Christians (n = 2,552) and all others (n = 950). Same analysis as the *Predictors* doc.
""")
for (label, path, cap), d in zip(PRED, ["pred_a", "pred_b"]):
    code(f"Predictors {label}", "\n\n".join([
        menu(label, [SAVED, REDRAW, RECOMPUTE]),
        "# Recompute from the raw data (one-vs-rest weighted linear regressions; no bootstrapping)\n"
        + fn("re_predictors", "recompute"),
        NOTE_DRAW + fn("_pred") + "\n\n\n" + fn(d, "draw"),
        f"show_item('Predictors {label}', action, {path}, {cap!r}, draw, recompute, loader=load_pred, dpi=200)"]))
md("""
## Favorability toward Jews among US Muslims
Same analysis as the *Favorability_analysis* doc. Confidence intervals are bootstrapped, so these figures are
recomputed by the full rerun (RERUN in Step 2); each can be redrawn here.
""")
FAVFN = ["fav_1", "fav_2", "fav_3", "fav_4", "fav_5", "fav_A1", "fav_A2a", "fav_A2b"]
for (label, f, cap), d in zip(FAV, FAVFN):
    draw = (fn("_fav_items") + "\n\n\n" if d in ("fav_A2a", "fav_A2b") else "") + fn(d, "draw")
    code(f"Favorability {label}", "\n\n".join([
        menu(label, [SAVED, REDRAW]), NOTE_DRAW + draw,
        f"show_item('Favorability {label}', action, {FD} / {f!r}, {cap!r}, draw, loader=load_fav)"]))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, OUT)
print("Wrote", OUT, len(cells), "cells")
