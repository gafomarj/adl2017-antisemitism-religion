"""
Analyses for the favorability write-up (Google Doc): favorability toward Jews among Muslims.

    cd code
    ../.venv/bin/python run_fav_doc.py       (~6 min; then build_fav_doc.py)

Differences from run_favorability.py (which feeds the deck):
  * views of Christians, Hindus and Buddhists are coded as the number rated favorably (0-3);
  * every category is compared with all other categories of the same factor pooled (one-vs-rest),
    not with a reference category.
Writes ../outputs/fav_doc_results.pkl and ../outputs/tables/favdoc_*.csv.
"""
from __future__ import annotations

import pickle
import time
import warnings

import numpy as np
import pandas as pd

import adl_core as A
import adl_fav as F
from run_all import DATA, OUT, SETTINGS

warnings.filterwarnings("ignore", category=FutureWarning)
np.seterr(over="ignore")  # a few bootstrap resamples separate on small cells
N_BOOT = 200
GROUPS = {"CHRISTIANSPOP": "Christians", "MUSLIMSPOP": "Muslims", "JEWSPOP": "Jews",
          "HINDUSPOP": "Hindus", "BUDDHISTSPOP": "Buddhists"}


def religion_opinions(d):
    """Weighted % favorable / no rating / unfavorable toward each religious group, with a 95% CI for favorable."""
    rows = []
    w = d["weight"].to_numpy(float)
    for col, lab in GROUPS.items():
        o = d[col].map(F.OUTCOME3)
        p, lo, hi = A._wprop_ci((o == "Favorable").to_numpy(float), w)
        rows.append({"group": lab, "Favorable": 100 * p, "lo": 100 * lo, "hi": 100 * hi,
                     "No rating": 100 * np.average(o == "No rating", weights=w),
                     "Unfavorable": 100 * np.average(o == "Unfavorable", weights=w)})
    return pd.DataFrame(rows)


def coding_comparison(m, demo):
    """Pseudo-R2 (with demographics) for alternative codings of views of Christians, Hindus and Buddhists."""
    o = m[F.OTHER_GROUPS]
    n_unf, n_nr, n_fav = (o == 2).sum(axis=1), (o >= 3).sum(axis=1), (o == 1).sum(axis=1)
    cat = lambda s, p: pd.get_dummies(s, prefix=p, drop_first=True, dtype=float)
    X0 = F._X(m, demo)
    w, y = m["weight"].to_numpy(float), m["fav"].to_numpy(float)

    def r2(parts):
        X = pd.concat([X0] + parts, axis=1)
        b = A.fit_logit(X, y, w, m["stratum"], compute_se=False)["params"].to_numpy()
        p = np.clip(1 / (1 + np.exp(-X.to_numpy(float) @ b)), 1e-12, 1 - 1e-12)
        ll = lambda q: np.sum(w * (y * np.log(q) + (1 - y) * np.log(1 - q)))
        return 1 - ll(p) / ll(np.full_like(y, np.average(y, weights=w))), X.shape[1] - X0.shape[1]

    rows = [("Demographics only", *r2([])),
            ("Any unfavorable / any no rating / all favorable (3 groups)", *r2([F.dummies(m, ["Views of other religious groups"])])),
            ("Number rated unfavorably (0, 1, 2, 3)", *r2([cat(n_unf, "u")])),
            ("Number rated unfavorably + number not rated (0-3 each)", *r2([cat(n_unf, "u"), cat(n_nr, "n")])),
            ("Number rated favorably (0, 1, 2, 3)", *r2([cat(n_fav, "f")])),
            ("Every combination of the two counts", *r2([cat(n_unf.astype(str) + "_" + n_nr.astype(str), "x")]))]
    t = pd.DataFrame(rows, columns=["Coding", "pseudo_R2", "parameters"])
    by = []
    for lab, s in [("rated favorably", n_fav), ("rated unfavorably", n_unf), ("not rated", n_nr)]:
        for k in range(4):
            g = s == k
            if g.sum():
                by.append({"count of": lab, "k": k, "n": int(g.sum()),
                           "fav_jews": 100 * np.average(y[g], weights=w[g]),
                           "unfav_jews": 100 * np.average(m.loc[g, "unfav"], weights=w[g])})
    return t, pd.DataFrame(by)


def true_fav(d):
    """Weighted % favorable toward Jews (95% CI) among those who rate each statement 'probably true'."""
    rows = []
    for col, lab in A.TF_ITEMS.items():
        g = (d[col] == 1).to_numpy()
        p, lo, hi = A._wprop_ci(d["fav"].to_numpy(float)[g], d["weight"].to_numpy(float)[g])
        rows.append({"factor": lab, "n": int(g.sum()), "pct": 100 * p, "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(rows)


def item_answers(d):
    """Weighted % probably true / don't know / probably false for each statement."""
    w = d["weight"].to_numpy(float)
    return pd.DataFrame([{"factor": lab, "agree": 100 * np.average(d[col] == 1, weights=w),
                          "dk": 100 * np.average(d[col] == 3, weights=w),
                          "disagree": 100 * np.average(d[col] == 2, weights=w)} for col, lab in A.TF_ITEMS.items()])


def main():
    t0 = time.time()
    S = SETTINGS
    df = A.build_analysis_frame(A.load_raw(str(DATA)), S["bin_edges"], S["bin_labels"],
                                S["move_general_muslims"], S["moved_weight"], S["weight_scaling"])
    allf = F.add_factors(df)
    m = allf[allf.muslim == 1].reset_index(drop=True)
    demo = list(S["covariates"])
    items = list(F.ITEM_FACTORS)
    fac = F.DOC_FACTORS

    R = {"n": len(m), "demo": demo, "factors": fac}
    R["religions_muslim"] = religion_opinions(m)
    R["religions_nonmuslim"] = religion_opinions(allf[allf.muslim == 0])
    R["coding"], R["coding_by_count"] = coding_comparison(m, demo)
    R["split"] = F.outcome_split(m, fac)
    w = m["weight"].to_numpy(float)
    R["by_count"] = pd.DataFrame([{"count": k, "n": int((m.as_index == k).sum()),
                                   "fav": 100 * np.average(m.fav[m.as_index == k], weights=w[m.as_index == k])}
                                  for k in range(12)])
    R["ovr_demo"] = F.ovr_prs(m, fac, demo, n_boot=N_BOOT)
    print(f"  one-vs-rest, demographics ({time.time() - t0:.0f}s)")
    R["ovr_all"] = F.ovr_prs(m, fac, demo + fac, n_boot=N_BOOT)
    print(f"  one-vs-rest, all factors ({time.time() - t0:.0f}s)")
    true_only = {k: ["Probably true"] for k in items}
    R["item_alone"] = F.ovr_prs(m, items, demo, n_boot=N_BOOT, levels=true_only)
    R["item_all"] = F.ovr_prs(m, items, demo + items, n_boot=N_BOOT, levels=true_only)
    R["item_equal"] = F.item_equal_effects(m, demo)
    R["item_split"] = F.outcome_split(m, items)
    R["item_endorse"] = {k: 100 * np.average(m[c] == 1, weights=w) for c, k in A.TF_ITEMS.items()}
    R["r2"] = F.domain_r2(m, demo, factors=fac)
    R["r2_full"] = R["r2"].attrs["full"]
    print(f"  items and pseudo-R2 ({time.time() - t0:.0f}s)")

    # --- comparison with the general population ---------------------------------------------------
    # non-Muslims excluding Jewish respondents (Q68 = Jewish), same factors for both groups
    nj = allf[(allf.muslim == 0) & (allf.RELIGION != 5)].reset_index(drop=True)
    cmp_f = F.COMMON_FACTORS
    C = {"n_nonmuslim": len(nj), "n_jewish_excluded": int(((allf.muslim == 0) & (allf.RELIGION == 5)).sum()),
         "factors": cmp_f}
    C["religions"] = pd.concat([religion_opinions(d).rename(columns={"group": "religion"}).assign(group=g)
                                for d, g in [(m, "Muslim"), (nj, "Non-Muslim")]])
    C["split"] = pd.concat([F.outcome_split(m, cmp_f).assign(group="Muslim"),
                            F.outcome_split(nj, cmp_f).assign(group="Non-Muslim")])
    C["ovr"] = pd.concat([F.ovr_prs(m, cmp_f, demo + cmp_f, n_boot=N_BOOT).assign(group="Muslim"),
                          F.ovr_prs(nj, cmp_f, demo + cmp_f, n_boot=N_BOOT).assign(group="Non-Muslim")])
    print(f"  general-population one-vs-rest ({time.time() - t0:.0f}s)")
    pooled = pd.concat([m, nj], ignore_index=True)
    rows = []
    rm, rn = F.domain_r2(m, demo, factors=cmp_f), F.domain_r2(nj, demo, factors=cmp_f)
    for f_ in cmp_f:
        st, dof, p = F.group_difference(pooled, f_, demo)
        rows.append({"factor": f_, "chi2": st, "df": dof, "p_difference": p,
                     "r2_alone_muslim": F.pseudo_r2(m, [f_]), "r2_alone_nonmuslim": F.pseudo_r2(nj, [f_])})
    C["tests"] = pd.DataFrame(rows)
    C["r2_muslim"], C["r2_nonmuslim"] = rm, rn
    C["r2_full"] = {"Muslim": rm.attrs["full"], "Non-Muslim": rn.attrs["full"]}
    # non-Muslim versions of the remaining analyses
    C["ovr_demo"] = F.ovr_prs(nj, cmp_f, demo, n_boot=N_BOOT)
    C["item_alone"] = F.ovr_prs(nj, items, demo, n_boot=N_BOOT, levels=true_only)
    C["item_all"] = F.ovr_prs(nj, items, demo + items, n_boot=N_BOOT, levels=true_only)
    C["item_equal"] = F.item_equal_effects(nj, demo)
    C["item_split"] = F.outcome_split(nj, items)
    C["item_endorse"] = {k: 100 * np.average(nj[c] == 1, weights=nj["weight"]) for c, k in A.TF_ITEMS.items()}
    C["coding"], C["coding_by_count"] = coding_comparison(nj, demo)
    C["split_all"] = F.outcome_split(nj, cmp_f)
    print(f"  non-Muslim items and codings ({time.time() - t0:.0f}s)")
    R["item_answers"] = pd.concat([item_answers(m).assign(group="Muslim"), item_answers(nj).assign(group="Non-Muslim")])
    R["item_true_fav"] = pd.concat([true_fav(m).assign(group="Muslim"), true_fav(nj).assign(group="Non-Muslim")])
    R["compare"] = C
    for k in ["religions", "split", "ovr", "tests"]:
        C[k].to_csv(OUT / "tables" / f"favdoc_compare_{k}.csv", index=False)
    print(f"  comparison done ({time.time() - t0:.0f}s)")

    T = OUT / "tables"
    for name in ["religions_muslim", "coding", "coding_by_count", "split", "by_count", "ovr_demo", "ovr_all",
                 "item_alone", "item_all", "r2"]:
        R[name].to_csv(T / f"favdoc_{name}.csv", index=False)
    with open(OUT / "fav_doc_results.pkl", "wb") as f:
        pickle.dump(R, f)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
