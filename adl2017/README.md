# ADL 2017 US survey: antisemitic stereotypes among Muslims and non-Muslims

Code to reproduce every table, figure, the PDF report, the Keynote deck and the Colab notebook.

## Quick start

From this folder (`code/`), using the project's virtual environment (`../.venv`, Python 3.12):

```bash
../.venv/bin/python run_all.py          # analysis -> ../outputs/tables, ../outputs/figures, ../outputs/results.pkl (~40 s)
../.venv/bin/python run_fav_doc.py      # favorability write-up analyses (one-vs-rest) -> fav_doc_results.pkl
../.venv/bin/python build_fav_doc.py    # -> ../outputs/ADL_2017_Muslim_favorability_toward_Jews.docx (upload to Drive -> Google Doc)
../.venv/bin/python run_favorability.py # Part 2: favorability toward Jews among Muslims -> fav_* tables, figF1-F3, fav_results.pkl (~1 min)
../.venv/bin/python build_report.py     # -> ../outputs/..._report.pdf and ..._writeup.docx (editable; upload to Drive -> Google Doc)
../.venv/bin/python build_deck.py       # -> ../outputs/ADL_2017_Muslim_antisemitism_deck.key (+ PDF preview); needs Keynote (macOS)
../.venv/bin/python build_notebook.py   # -> ../outputs/ADL_2017_Muslim_antisemitism_analysis.ipynb
../.venv/bin/python check_estimators.py # checks the survey estimators against statsmodels
```

To rebuild the environment elsewhere: `uv venv --python 3.12 && uv pip install -r requirements.txt`
(or `pip install -r requirements.txt`). The data file must sit in the project root:
`ADL 2017 Combined File selected data PLAY.xlsx`.

## Files

| File | What it does |
|---|---|
| `adl_core.py` | Loading, recoding, weights, descriptive tables, survey-weighted logistic and multinomial regression (Taylor-linearized SEs), prevalence ratios by marginal standardization (bootstrap CIs) |
| `adl_plots.py` | All figures (matplotlib) |
| `adl_fav.py` | Part 2: candidate factors for favorability toward Jews among Muslims (codings in `FACTORS`), adjusted prevalence ratios, pseudo-R² by domain |
| `run_fav_doc.py`, `build_fav_doc.py` | Favorability write-up: one-vs-rest comparisons, other religions coded as number rated favorably (0-3); figures in `outputs/figures/favdoc/` |
| `run_favorability.py` | Runs Part 2 (uses `SETTINGS` from `run_all.py`); `build_deck.py` reads its output |
| `run_all.py` | Runs the analysis. **All analysis choices are in `SETTINGS` at the top** |
| `build_report.py` | Write-up as PDF (reportlab) and as editable Word (.docx) from the same content |
| `build_deck.py` | Generates an AppleScript that builds the deck natively in Keynote and runs it; the script is saved as `../outputs/deck_build.applescript` |
| `build_notebook.py` | Builds the Colab notebook; embeds `adl_core.py` and `adl_plots.py` so the notebook runs identical code |
| `check_estimators.py` | Verifies point estimates and SEs against statsmodels |

## Analysis choices (and where to change them)

`SETTINGS` in `run_all.py` (the notebook has the same options as form fields):

* `bin_edges = [0, 1, 3, 6, 9]`, `bin_labels = ["None", "Some", "Moderate", "Elevated", "Extreme"]` – lower edge of each level of the 0–11 stereotype count.
* `covariates` – default age group, sex, education, race/ethnicity, region (`adl_core.MAIN_COVARIATES`). Codings and reference categories are in `adl_core.COVARIATES`.
* `move_general_muslims = True` – the 21 general-sample respondents with Q68 = Muslim are analysed as Muslims.
* `moved_weight = "one"` – their weight (`"one"`, `"keep"` original, or `"exclude"`).
* `weight_scaling = "sample"` – each group's weights sum to its n (`"population"` = Muslims 1.1% of total).
* `comparison = "each_level"` – being at each level vs any other level (main). Also `"at_or_above"`, `"vs_reference"` (multinomial vs the lowest level).
* `n_boot = 300` – bootstrap resamples for prevalence-ratio CIs.

## Data notes

* The Excel file has two sample sheets (`US-Main 2017`, n = 3,600; `US Muslims`, n = 805) plus `Rawdata` (the two stacked) and `ListVariables` (codebook). Footer rows in each sheet are dropped (rows with COUNTRY_2017 not 5/6).
* `ID` is not unique across samples; `uid` = sample letter + ID.
* `InternationalTotalWeight` sums to n within each sample. 30 general-sample Buddhist/Hindu respondents have weight 0.
* Stereotype index = count of Q8A–Q8K coded 1 ("probably true"); code 3 ("don't know") counts as not endorsing. This equals `Q7_11ptScale` in the file.
* `Age` = 2016 means refused (set to missing); the age-group variable `New_Age` has a separate refused category.
* Region comes from `GEORECODE` (general sample) and `GEO_USA` (oversample).
