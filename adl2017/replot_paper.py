"""
Final versions of two figures as they appear in the revised paper (no recomputation; reads saved results):
  Figure 6  (opinion of Jews)    -> ../outputs/figures/paper/fig6_opinion_of_jews.png   (from run_favadj.py's table)
  Figure C1 (sensitivity)        -> ../outputs/figures/paper/figC1_sensitivity.png      (adds the politics row)
Both use the label 'Elevated or very elevated (6+)' for the 6+ comparison.
"""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import adl_plots as P
import adl_plots3 as P3
from run_all import OUT

NEW = OUT / "figures" / "paper"
NEW.mkdir(parents=True, exist_ok=True)
SIX, LAB6, POL = "Elevated or higher", "Elevated or very elevated (6+)", "+ opinions of Trump and Obama"


def main():
    R = pickle.load(open(OUT / "results.pkl", "rb"))
    mc = pickle.load(open(OUT / "three_results.pkl", "rb"))["mc"]
    PS = pickle.load(open(OUT / "politics_sensitivity.pkl", "rb"))
    levels, ranges, titles = R["levels"], R["ranges"], R["lev_titles"]
    vsN = lambda t: t.assign(group="vsN")
    vsC = lambda t: t[t["group"] == "Muslim"].assign(group="vsC")
    P3.LAB["Neither"] = "All others"

    # Figure C1 with the politics row (dense style)
    keep = lambda t: t[t["level"].isin(list(levels) + [SIX])]
    polN = keep(pd.concat([PS[("pol", "each_level", "vsN")], PS[("pol", "at_or_above", "vsN")]])).assign(spec=POL)
    polC = keep(pd.concat([PS[("pol", "each_level", "vsC")], PS[("pol", "at_or_above", "vsC")]])).assign(spec=POL)
    P.set_style(1.3)
    P3.use_reference("Both")
    AS = "21 left in the general sample (as delivered)"
    ren = {"21 left as non-Muslims (as delivered)": AS, "21 left as delivered (in 'neither')": AS}
    sens = pd.concat([vsN(pd.concat([R["sens"], polN])), vsC(pd.concat([mc["sens"], polC]))]).replace({"spec": ren})
    fig = P3.fig_panels(sens, "level", "spec", dict(titles, **{SIX: LAB6}), "RR", primary=R["sens_primary"], ncol=3,
                        xlabel="Adjusted prevalence ratio, Muslims vs comparison group (log scale)")
    fig.savefig(NEW / "figC1_sensitivity.png")
    plt.close(fig)

    # Figure 6 (opinion of Jews) from run_favadj.py's table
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
    P.set_style(1.0)
    P3.use_reference("Both")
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
    fig.savefig(NEW / "fig6_opinion_of_jews.png")
    plt.close(fig)
    P3.CTX["factor_legend"] = False
    print("Wrote", NEW)


if __name__ == "__main__":
    main()
