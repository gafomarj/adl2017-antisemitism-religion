# Endorsement of Antisemitic Stereotypes in the United States by Religious Affiliation — analysis code

Code for the paper's analyses of the ADL 2017 U.S. survey (general-population sample and Muslim oversample) and for Appendix E (Pew Research Center American Trends Panel, Wave 143, February 2024).

**No survey data are included in this repository.**

| Folder | What it reproduces | Data needed |
|---|---|---|
| `adl2017/` | All main-text and Appendix A–D tables and figures: descriptive statistics, weighted logistic models, prevalence ratios by marginal standardization with bootstrap CIs, sensitivity analyses, ancillary analyses | `ADL 2017 Combined File selected data PLAY.xlsx` (ADL survey file; not distributed here), placed in the repository root |
| `pew2024_appendix_e/` | Appendix E and Figure E1: religious attendance vs Hamas favorability and acceptance of the October 7 attack, Muslims vs non-Muslims | Pew ATP Wave 143 SPSS file, free with registration at <https://www.pewresearch.org/dataset/american-trends-panel-wave-143/>; set `PEW_W143_SAV` to its path |

## Running

Python 3.12.

```bash
# ADL 2017 analyses
cd adl2017
pip install -r requirements.txt
python run_all.py            # main analysis -> ../outputs/
python run_sensitivity.py    # sensitivity analyses
# see adl2017/README.md for every script and the analysis settings (SETTINGS in run_all.py)

# Appendix E (Pew 2024)
cd ../pew2024_appendix_e
pip install -r requirements.txt
PEW_W143_SAV="/path/to/ATP W143.sav" python fig_pew_attendance.py   # -> output/figures, output/tables
```

Bootstrap resamples: 300 for the main prevalence-ratio intervals; 200 for the adjustment-set (Figure 5) and alternative-specification (Figure C1) analyses. Seeds are fixed, so a rerun gives the same numbers.

## Reproducing every paper figure and table

Run these in `adl2017/`, in this order (about 6 minutes in all):

```bash
python run_all.py && python run_three_groups.py && python run_writeup3.py && python fig3_three_comparisons.py
python run_favadj.py && python run_politics_sensitivity.py && python replot_paper.py
python run_sensitivity.py && python paper_tables.py
```

| Paper item | Script | Output (in `outputs/`) |
|---|---|---|
| Tables 1, 2, 3, A1, D1–D4 | `paper_tables.py` (layout from `build_report3.py`) | `tables/paper/Table_*.csv` |
| Figure 1 | `run_writeup3.py` | `figures/writeup3/fig1_distribution.png` |
| Figure 2 | `run_writeup3.py` | `figures/writeup3/fig2_items.png` |
| Figure 3 | `fig3_three_comparisons.py` | `figures/writeup3/fig3_three_comparisons.png` |
| Figure 4 | `run_writeup3.py` | `figures/writeup3/fig5_covariates.png` |
| Figure 5 | `run_writeup3.py` | `figures/writeup3/fig6_confounding.png` |
| Figure 6 | `run_favadj.py`, then `replot_paper.py` | `figures/paper/fig6_opinion_of_jews.png` |
| Figures A1, A2, B1–B4 | `run_writeup3.py` | `figures/writeup3/figA1_…`, `figA2_…`, `figB1_…`–`figB4_…` |
| Figure C1 | `run_all.py`, `run_three_groups.py`, `run_politics_sensitivity.py` (opinions of Trump and Obama), then `replot_paper.py` | `figures/paper/figC1_sensitivity.png` |
| Figure E1 | `pew2024_appendix_e/fig_pew_attendance.py` | `output/figures/pew_attendance_hamas_oct7_paper.png` |

The related one-vs-rest analyses are in `run_stereo_factors.py` (what goes with endorsing more stereotypes) and `run_fav_doc.py` + `build_fav_doc.py` (favorability toward Jews among Muslims).

`paper_figures.py` regenerates one item at a time: `python paper_figures.py redraw "Figure 4"` redraws any figure or table from the saved estimates; `python paper_figures.py recompute "Figure B1"` recomputes items without bootstrapping (Tables 1 and D1–D4, Figures 1, 2, A2, B1–B4, E1, Predictors) from the raw data; `python paper_figures.py list` shows which is which.

`build_paper_notebook.py` builds a Google Colab notebook that writes all these scripts, runs them and shows each figure and table; pass it a JSON file of figure captions, or it labels items by number only.
