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

Bootstrap resamples: 300 for the main prevalence-ratio intervals; 200 for the adjustment-set (Figure 6) and alternative-specification (Figure C1) analyses.
