"""
What goes with favorability toward Jews (Q7A) among Muslims.

    cd code
    ../.venv/bin/python run_favorability.py      (~1 min)

Uses the same analysis frame, weights and settings as run_all.py (SETTINGS there).
Writes ../outputs/tables/fav_*.csv, figures figF1-figF3 (report and slide versions)
and ../outputs/fav_results.pkl, which build_deck.py reads for the favorability section.

Outcome: favorable (Q7A = 1) vs anything else (unfavorable, can't rate, don't recognize).
Robustness: favorable vs unfavorable among Muslims who gave a rating.
Factor codings are in adl_fav.FACTORS.
"""
from __future__ import annotations

import pickle
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import adl_core as A
import adl_fav as F
import adl_plots as P
from run_all import DATA, OUT, SETTINGS

warnings.filterwarnings("ignore", category=FutureWarning)
# a few bootstrap resamples separate perfectly on small cells; their predictions saturate harmlessly
np.seterr(over="ignore")
N_BOOT = 200

# factors shown in the forest plot and the outcome-split figure (the others are in the tables)
FOREST = [["Views of other religious groups", "Stereotype level", "Opinion of Israel", "Israel shapes view of Jews"],
          ["Contact with Jews", "Holocaust views", "Felt need to hide being Muslim", "Opinion of Trump"]]
SPLIT = ["Views of other religious groups", "Stereotype level", "Israel shapes view of Jews", "Contact with Jews"]
SPLIT_TITLES = {"Views of other religious groups": "Opinion of Christians, Hindus and Buddhists",
                "Stereotype level": "Stereotype level (number endorsed)",
                "Israel shapes view of Jews": "Do Israel's actions influence your opinion of Jews?",
                "Contact with Jews": "Contact with Jewish people"}


def main():
    t0 = time.time()
    S = SETTINGS
    df = A.build_analysis_frame(A.load_raw(str(DATA)), S["bin_edges"], S["bin_labels"],
                                S["move_general_muslims"], S["moved_weight"], S["weight_scaling"])
    allf = F.add_factors(df)
    m = allf[allf.muslim == 1].reset_index(drop=True)
    raters = m[m.JEWSPOP.isin([1, 2])].reset_index(drop=True)
    demo = list(S["covariates"])

    R = {"n": len(m), "n_raters": len(raters), "settings": S, "demo": demo}
    R["opinion_by_group"] = pd.concat(
        [F.outcome_split(allf[allf.muslim == k]).assign(group=g) for k, g in [(1, "Muslim"), (0, "Non-Muslim")]])
    R["bivariate"] = F.bivariate(m)
    R["bivariate_raters"] = F.bivariate(raters)
    R["split"] = F.outcome_split(m, list(F.FACTORS))
    R["demo_tests"] = pd.DataFrame([dict(zip(["Variable", "chi2", "df", "p"], (c,) + F.wald(F.fit(m, [c]), c)))
                                    for c in demo])
    a1 = F.adjusted_prs(m, demo, n_boot=N_BOOT)
    a2 = F.adjusted_prs(m, demo + list(F.FACTORS), n_boot=N_BOOT)
    R["adj"] = a1.merge(a2, on=["domain", "factor", "level", "ref", "n"], suffixes=("_demo", "_all"))
    # the 11 stereotype statements
    items = list(F.ITEM_FACTORS)
    R["item_endorse"] = {k: 100 * np.average(m[c] == 1, weights=m["weight"]) for c, k in A.TF_ITEMS.items()}
    R["item_order"] = sorted(items, key=R["item_endorse"].get, reverse=True)
    R["item_split"] = F.outcome_split(m, R["item_order"])
    i1 = F.adjusted_prs(m, demo, factors=items, n_boot=N_BOOT)
    i2 = F.adjusted_prs(m, demo + items, factors=items, n_boot=N_BOOT)
    R["item_adj"] = i1.merge(i2, on=["domain", "factor", "level", "ref", "n"], suffixes=("_demo", "_all"))
    R["item_equal"] = F.item_equal_effects(m, demo)
    R["item_r2"] = {"demographics": F.pseudo_r2(m, demo), "11 items": F.pseudo_r2(m, demo + items),
                    "stereotype level": F.pseudo_r2(m, demo + ["Stereotype level"])}

    for key, d in [("r2", m), ("r2_raters", raters)]:
        r = F.domain_r2(d, demo)
        R[key + "_full"] = r.attrs["full"]
        R[key] = r
    print(f"models done ({time.time() - t0:.0f}s)")

    item_titles = {k: f"Jews ... {k[0].lower() + k[1:]}  ({v:.0f}% say probably true)"
                   for k, v in R["item_endorse"].items()}
    item_titles["People hate Jews because of the way Jews behave"] = (
        f"People hate Jews because of the way Jews behave  "
        f"({R['item_endorse']['People hate Jews because of the way Jews behave']:.0f}% say probably true)")

    # figures: report (1.0) and slide (1.3) versions
    for fig_dir, scale in [(OUT / "figures", 1.0), (OUT / "figures" / "slides", 1.3)]:
        P.set_style(scale)
        fig_dir.mkdir(parents=True, exist_ok=True)
        figs = {
            "figF1_fav_domains": P.fig_fav_domains(
                R["r2"], R["r2_raters"],
                (f"Favorable vs not (n = {R['n']}, full model {R['r2_full']:.2f})",
                 f"Favorable vs unfavorable (n = {R['n_raters']}, full model {R['r2_raters_full']:.2f})")),
            "figF2_fav_forest": P.fig_fav_forest(R["adj"], FOREST),
            "figF3_fav_split": P.fig_fav_split(R["split"], SPLIT, SPLIT_TITLES, ncols=2),
            "figF4a_item_split": P.fig_fav_split(R["item_split"], R["item_order"][:6], item_titles, ncols=2),
            "figF4b_item_split": P.fig_fav_split(R["item_split"], R["item_order"][6:], item_titles, ncols=2),
            "figF5_item_forest": P.fig_item_forest(R["item_adj"], R["item_order"], R["item_endorse"]),
        }
        for name, fig in figs.items():
            fig.savefig(fig_dir / f"{name}.png")
            if scale == 1.0:
                fig.savefig(fig_dir / f"{name}.pdf")
            plt.close(fig)

    T = OUT / "tables"
    T.mkdir(parents=True, exist_ok=True)
    for name, t in {"fav_1_opinion_by_group": R["opinion_by_group"], "fav_2_bivariate": R["bivariate"],
                    "fav_2b_bivariate_raters": R["bivariate_raters"], "fav_3_opinion_split": R["split"],
                    "fav_4_adjusted_PR": R["adj"], "fav_5_domain_r2": R["r2"],
                    "fav_5b_domain_r2_raters": R["r2_raters"], "fav_6_demographic_tests": R["demo_tests"]}.items():
        t.to_csv(T / f"{name}.csv", index=False)
    with open(OUT / "fav_results.pkl", "wb") as f:
        pickle.dump(R, f)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
