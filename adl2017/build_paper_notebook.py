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
QUICK = {"Figure 1", "Figure 2", "Figure A2", "Figure B1", "Figure B2", "Figure B3", "Figure B4", "Figure E1",
         "Table 1", "Table D1", "Table D2", "Table D3", "Table D4", "Predictors Figure 1a", "Predictors Figure 1b"}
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


def menu(label):
    """A Colab dropdown for one item: show the saved version, redraw it, or (quick items) recompute it."""
    opts = [SAVED, REDRAW] + ([RECOMPUTE] if label in QUICK else [])
    return f'action = "{SAVED}"  #@param {json.dumps(opts)}'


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

Regenerated items stay in this session only; the saved results in Drive are not changed.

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
SAVED = DATA_DIR / "reproduction_outputs"
if not RERUN and not (SAVED / "outputs" / "paper_tables.pkl").exists():
    print("No saved results found, so everything will be recomputed (about an hour).")
    RERUN = True
if not RERUN:
    shutil.copytree(SAVED / "outputs", WORK / "outputs", dirs_exist_ok=True)
    if (SAVED / "pew_output").exists():
        shutil.copytree(SAVED / "pew_output", WORK / "pew" / "output", dirs_exist_ok=True)
    print("✓ Loaded the saved results from", SAVED)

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
code("Display helpers", '''
import pickle, pandas as pd
from IPython.display import HTML, Image, Markdown, display
TABLES = pickle.load(open(OUT / "paper_tables.pkl", "rb"))

def regenerate(label, action):
    """Run paper_figures.py for one item; returns the new file path, or None to keep the saved one."""
    global TABLES
    if action == "Show saved":
        return None
    mode = "recompute" if action.startswith("Recompute") else "redraw"
    print(("Recomputing from the raw data" if mode == "recompute" else "Redrawing from the saved estimates") + " ...")
    t0 = time.time()
    p = subprocess.run([sys.executable, "paper_figures.py", mode, label], cwd=WORK / "code", capture_output=True,
                       text=True, env={**os.environ, "MPLBACKEND": "Agg", "PEW_W143_SAV": str(PEW_PATH)})
    if p.returncode != 0:
        print((p.stdout + p.stderr)[-2000:])
        raise RuntimeError(f"Could not regenerate {label}")
    TABLES = pickle.load(open(OUT / "paper_tables.pkl", "rb"))
    print(f"✓ Done in {time.time() - t0:.0f} s")
    return Path(p.stdout.strip().splitlines()[0])

def show_fig(path, caption, label=None, action="Show saved", width=900):
    path = regenerate(label, action) or path
    if Path(path).exists():
        display(Image(filename=str(path), width=width))
    else:
        print("Not produced:", path)
    display(Markdown(caption))

def show_table(label, caption, action="Show saved"):
    regenerate(label, action)
    display(Markdown(caption))
    if label in TABLES:
        display(HTML(TABLES[label][1].to_html(index=False)))
    else:
        print("Not produced:", label)
print("✓ Ready")
''')

# ---------------------------------------------------------------- paper
md("# 2. Paper figures and tables")
for sec, its in PAPER_ITEMS:
    md(f"## {sec}")
    for label, path in its:
        cap = caps.get(label, f"{label}.").replace(f"{label}.", f"**{label}.**", 1)
        if path is None:
            code(label, f"{menu(label)}\nshow_table({label!r}, {cap!r}, action)")
        else:
            code(label, f"{menu(label)}\nshow_fig({path}, {cap!r}, {label!r}, action)")

# ---------------------------------------------------------------- related
md("# 3. Related analyses (ADL_Shared)")
md("""
## Predictors: what goes with endorsing more stereotypes?
Muslims (n = 826), Christians (n = 2,552) and all others (n = 950). Same analysis as the *Predictors* doc.
""")
for label, path, cap in PRED:
    code(f"Predictors {label}", f"{menu('Predictors ' + label)}\nshow_fig({path}, {cap!r}, 'Predictors {label}', action)")
md("""
## Favorability toward Jews among US Muslims
Same analysis as the *Favorability_analysis* doc.
""")
for label, f, cap in FAV:
    code(f"Favorability {label}",
         f"{menu('Favorability ' + label)}\nshow_fig({FD} / {f!r}, {cap!r}, 'Favorability {label}', action)")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, OUT)
print("Wrote", OUT, len(cells), "cells")
