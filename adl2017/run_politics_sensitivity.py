"""
Sensitivity analysis added in revision: the adjusted models with opinions of Donald Trump and Barack Obama (the
survey's only political measures, asked with the same wording in both samples) added to the five demographics.

    python run_politics_sensitivity.py   -> ../outputs/politics_sensitivity.pkl   (~4 min)

Opinion of Trump: reference Very unfavorable. Opinion of Obama: reference Very favorable. DK/refused kept as a level.
Muslims vs non-Muslims and vs Christians; each level vs any other level, and at or above each level (6+ row).
200 bootstrap resamples, as for the other Figure C1 specifications.
"""
from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd

import adl_core as A
import adl_three as T
from run_all import DATA, OUT, SETTINGS

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
NB = 200
LAB = {1: "Very favorable", 2: "Somewhat favorable", 3: "Somewhat unfavorable", 4: "Very unfavorable", 5: "DK/refused"}


def main():
    S = SETTINGS
    cov = list(S["covariates"])
    raw = A.load_raw(str(DATA))
    raw["TRUMPANY"] = raw["US_TRUMPPOP"].fillna(raw["USMUS_TRUMPPOP"])
    raw["OBAMAANY"] = raw["US_OBAMAPOP"].fillna(raw["USMUS_OBAMAPOP"])
    A.COVARIATES["Opinion of Trump"] = ("TRUMPANY", LAB, "Very unfavorable")
    A.COVARIATES["Opinion of Obama"] = ("OBAMAANY", LAB, "Very favorable")
    args = (S["bin_edges"], S["bin_labels"], S["move_general_muslims"], S["moved_weight"], S["weight_scaling"])
    d2 = A.build_analysis_frame(raw, *args)
    d3 = T.build_three(raw, *args)
    covp = cov + ["Opinion of Trump", "Opinion of Obama"]
    out = {}
    for name, cv in [("main", cov), ("pol", covp)]:
        for comp in ["each_level", "at_or_above"]:
            n = A.risk_table(d2, cv, True, comp, NB)
            c = T.risk_table(d3, cv, True, comp, NB, ref="Christian")
            out[(name, comp, "vsN")] = n
            out[(name, comp, "vsC")] = c[c["group"] == "Muslim"]
            print("done:", name, comp, flush=True)
    pickle.dump(out, open(OUT / "politics_sensitivity.pkl", "wb"))
    for comp in ["each_level", "at_or_above"]:
        for g in ["vsN", "vsC"]:
            m = out[("main", comp, g)].set_index("level")
            p = out[("pol", comp, g)].set_index("level")
            df = pd.DataFrame({"main PR": m.RR, "+politics PR": p.RR, "lo": p.RR_lo, "hi": p.RR_hi})
            df["% change"] = 100 * (df["+politics PR"] / df["main PR"] - 1)
            print(f"\n{comp}, Muslims {'vs non-Muslims' if g == 'vsN' else 'vs Christians'}")
            print(df.round(2).to_string())


if __name__ == "__main__":
    main()
