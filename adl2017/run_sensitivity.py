"""
Appendix E of the three-group write-up: how sensitive the demographic-adjusted prevalence ratios (PRs) are to
the adjustment method, to overlap between the groups, to the ordinal structure of the outcome and to how
'don't know' answers are handled.

    ../.venv/bin/python run_all.py; ../.venv/bin/python run_three_groups.py; ../.venv/bin/python run_writeup3.py
    ../.venv/bin/python run_sensitivity.py   -> ../outputs/sensitivity.pkl, ../outputs/tables/sens_*.csv

Methods (all weighted, five demographics, 300 bootstrap replicates resampled within the two original samples):
  main     logistic model per outcome + marginal standardization over the pooled sample (the write-up's estimate;
           vs non-Muslims it uses the same resamples as the main analysis, so its CIs equal the published ones)
  poisson  'modified Poisson': log-link model of the 0/1 outcome; PR = exp(Muslim coefficient), conditional on
           the covariates
  sep      separate logistic models in each group (every covariate effect may differ between groups),
           standardized to the Muslim demographic profile
  ipw      inverse-probability (odds) weighting of the comparison group to the Muslim profile; no outcome model
  dr       doubly robust (augmented IPW) estimate for the Muslim profile: 'sep' comparison-group model + 'ipw'
           weights
vs Christians, the alternative methods use Muslims and Christians only; 'main' is the three-group model as in
the write-up.
"""
from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import adl_core as A
import adl_three as T
from run_all import DATA, OUT, SETTINGS

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
SIX = "Elevated or higher"
METHODS = ["main", "poisson", "sep", "ipw", "dr"]
SEED = 2017


# ----------------------------------------------------------------------------------------------- model fitting
def _irls(X, y, w, link="logit", ridge=1e-6, max_iter=60):
    """Weighted logistic or Poisson (log-link) regression; a tiny ridge keeps sparse bootstrap fits finite."""
    b = np.zeros(X.shape[1])
    if link == "log":
        b[0] = np.log(max(np.average(y, weights=w), 1e-6))
    P = ridge * np.eye(X.shape[1]); P[0, 0] = 0
    for _ in range(max_iter):
        eta = np.clip(X @ b, -30, 30)
        mu = 1 / (1 + np.exp(-eta)) if link == "logit" else np.exp(eta)
        v = mu * (1 - mu) if link == "logit" else mu
        g = X.T @ (w * (y - mu)) - P @ b
        H = (X * (w * v)[:, None]).T @ X + P
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def _pred(X, b):
    return 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))


def _nonconst(Xg):
    """Columns that vary within a subset (plus the intercept)."""
    keep = (Xg.std(axis=0) > 0)
    keep[0] = True
    return keep


def _targets(code, levels):
    out = [(lev, (code == j).astype(float)) for j, lev in enumerate(levels)]
    out.append((SIX, (code >= levels.index("Elevated")).astype(float)))
    return out


def estimates(Xc, g, code, w, levels):
    """All alternative methods for one data set. Xc: covariate design WITH intercept, no group column;
    g: 1 = Muslim, 0 = comparison group. Returns {method: {level: PR}}."""
    Xg = np.column_stack([Xc[:, :1], g, Xc[:, 1:]])
    m, c = g == 1, g == 0
    # propensity (odds) weights: comparison group reweighted to the Muslim profile
    ps = _pred(Xc, _irls(Xc, g.astype(float), w))
    wo = np.where(c, w * ps / (1 - ps), 0.0)
    km, kc = _nonconst(Xc[m]), _nonconst(Xc[c])
    out = {k: {} for k in METHODS if k != "main"}
    for lev, y in _targets(code, levels):
        r1 = np.average(y[m], weights=w[m])
        out["poisson"][lev] = np.exp(_irls(Xg, y, w, "log")[1])
        b0 = _irls(Xc[c][:, kc], y[c], w[c])
        mu0 = _pred(Xc[:, kc], b0)
        out["sep"][lev] = r1 / np.average(mu0[m], weights=w[m])
        out["ipw"][lev] = r1 / (np.sum(wo * y) / np.sum(wo))
        dr0 = (np.sum(w[m] * mu0[m]) + np.sum(wo[c] * (y[c] - mu0[c]))) / np.sum(w[m])
        out["dr"][lev] = r1 / dr0
    return out


def main_std(X, code, w, levels, gcol):
    """Main method: logistic + standardization over the pooled sample; X includes the group column(s)."""
    out = {}
    X1, X0 = X.copy(), X.copy()
    X1[:, gcol], X0[:, gcol] = 1.0, 0.0
    for lev, y in _targets(code, levels):
        b = _irls(X, y, w)
        out[lev] = np.average(_pred(X1, b), weights=w) / np.average(_pred(X0, b), weights=w)
    return out


def overlap(Xc, g, w):
    m, c = g == 1, g == 0
    ps = _pred(Xc, _irls(Xc, g.astype(float), w))
    wo = w[c] * ps[c] / (1 - ps[c])
    return {"n_muslim": int(m.sum()), "n_comp": int(c.sum()),
            "ess_comp": float(wo.sum() ** 2 / (wo ** 2).sum()),
            "ess_comp_before": float(w[c].sum() ** 2 / (w[c] ** 2).sum()),
            "max_share": float(100 * wo.max() / wo.sum()),
            "top10_share": float(100 * np.sort(wo)[-10:].sum() / wo.sum()),
            "ps_m_p": np.percentile(ps[m], [5, 50, 95]).tolist(),
            "ps_c_p": np.percentile(ps[c], [5, 50, 95]).tolist(),
            "pct_m_above_c99": float(100 * np.average(ps[m] > np.percentile(ps[c], 99), weights=w[m]))}


# ----------------------------------------------------------------------------------------------- ordinal model
def ordinal_logit(X, code, w, K):
    """Weighted proportional-odds model: P(Y >= k) = expit(x'b - a_k), k = 1..K-1. X without intercept."""
    p = X.shape[1]

    def unpack(t):
        a = np.cumsum(np.concatenate([[t[0]], np.exp(t[1:K - 1])]))
        return a, t[K - 1:]

    def nll(t):
        a, b = unpack(t)
        eta = X @ b
        cum = np.column_stack([np.ones(len(eta))] + [1 / (1 + np.exp(-(eta - ak))) for ak in a] + [np.zeros(len(eta))])
        pr = cum[np.arange(len(code)), code] - cum[np.arange(len(code)), code + 1]
        return -np.sum(w * np.log(np.clip(pr, 1e-300, None)))

    t0 = np.concatenate([[0.0], np.zeros(K - 2), np.zeros(p)])
    r = minimize(nll, t0, method="L-BFGS-B", options={"maxiter": 5000})
    return unpack(r.x)[1]


# ----------------------------------------------------------------------------------------------- data sets
def comparison_sets(S):
    raw = A.load_raw(str(DATA))
    cov = list(S["covariates"])
    d2 = A.build_analysis_frame(raw, S["bin_edges"], S["bin_labels"], S["move_general_muslims"],
                                S["moved_weight"], S["weight_scaling"])
    d3 = T.build_three(raw, S["bin_edges"], S["bin_labels"], S["move_general_muslims"], S["moved_weight"],
                       S["weight_scaling"])
    dmc = d3[d3["group3"].isin(["Muslim", "Christian"])].reset_index(drop=True)
    dmc["muslim"] = (dmc["group3"] == "Muslim").astype(int)
    return {"vsN": d2, "vsC": dmc}, d3, cov


def arrays(d, cov):
    Xc = A.design_matrix(d, cov, include_muslim=False).to_numpy(float)
    return Xc, d["muslim"].to_numpy(int), d["as_level_code"].to_numpy(int), d["weight"].to_numpy(float)


def boot_indices(d, n_boot, seed=SEED):
    """Same resampling scheme (and, for the same frame, the same draws) as adl_core.risk_table."""
    rng = np.random.default_rng(seed)
    strata = d["stratum"].to_numpy()
    idx_by = [np.flatnonzero(strata == h) for h in np.unique(strata)]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by])


def summarise(point, boots, levels):
    rows = []
    for meth in point:
        for lev in levels:
            v = np.array([b[meth][lev] for b in boots if meth in b], float)
            v = v[np.isfinite(v)]
            lv = np.log(v)
            se = lv.std(ddof=1)
            rows.append({"method": meth, "level": lev, "est": point[meth][lev],
                         "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5), "se_log": se,
                         "n_boot": len(v)})
    t = pd.DataFrame(rows)
    return t


def add_99(t):
    """Bonferroni-style 99% CI (five levels): log-scale normal interval with the bootstrap SE."""
    t["lo99"] = np.exp(np.log(t["est"]) - 2.576 * t["se_log"])
    t["hi99"] = np.exp(np.log(t["est"]) + 2.576 * t["se_log"])
    return t


def main():
    S = SETTINGS
    nb = S["n_boot"]
    R = pickle.load(open(OUT / "results.pkl", "rb"))
    mc = pickle.load(open(OUT / "three_results.pkl", "rb"))["mc"]
    W = pickle.load(open(OUT / "writeup3.pkl", "rb"))
    sets, d3, cov = comparison_sets(S)
    levels = list(sets["vsN"]["as_level"].cat.categories)
    allv = levels + [SIX]
    res, ovl, ordinal, dk = {}, {}, {}, {}

    # published main estimates (for the table's first column)
    pub = {"vsN": pd.concat([R["risk_w"]["adjusted"], R["risk_cum_w"]["adjusted"]]),
           "vsC": pd.concat([mc["risk_adj"][mc["risk_adj"]["group"] == "Muslim"],
                             W["mc_cum"]["adj"][W["mc_cum"]["adj"]["group"] == "Muslim"]])}

    for key, d in sets.items():
        Xc, g, code, w = arrays(d, cov)
        Xg = np.column_stack([Xc[:, :1], g, Xc[:, 1:]])
        point = estimates(Xc, g, code, w, levels)
        point["main"] = main_std(Xg, code, w, levels, 1)
        boots = []
        for idx in boot_indices(d, nb):
            Xb, gb, cb, wb = Xc[idx], g[idx], code[idx], w[idx]
            try:
                e = estimates(Xb, gb, cb, wb, levels)
                e["main"] = main_std(np.column_stack([Xb[:, :1], gb, Xb[:, 1:]]), cb, wb, levels, 1)
                boots.append(e)
            except np.linalg.LinAlgError:
                continue
        t = summarise(point, boots, allv)
        # main column = the published estimate and CI
        p = pub[key].set_index("level")
        for lev in allv:
            sel = (t.method == "main") & (t.level == lev)
            t.loc[sel, ["est", "lo", "hi"]] = [p.loc[lev, "RR"], p.loc[lev, "RR_lo"], p.loc[lev, "RR_hi"]]
        # vs Christians the published main estimate is from the three-group model; its 99% CI uses the bootstrap
        # SE of the same method fitted to Muslims and Christians only
        res[key] = add_99(t)
        ovl[key] = overlap(Xc, g, w)
        print(key, "done", len(boots), "replicates")

        # ordinal model and proportional-odds check (cumulative log-ORs at the lowest and highest cut)
        Xo = Xg[:, 1:]
        K = len(levels)
        b_or = ordinal_logit(Xo, code, w, K)[0]
        cuts = lambda Xg_, code_, w_: [ _irls(Xg_, (code_ >= k).astype(float), w_)[1] for k in range(1, K)]
        c_pt = cuts(Xg, code, w)
        ob, cb_ = [], []
        for idx in boot_indices(d, nb, seed=SEED + 1):
            Xb = Xg[idx]
            ob.append(ordinal_logit(Xb[:, 1:], code[idx], w[idx], K)[0])
            cb_.append(cuts(Xb, code[idx], w[idx]))
        ob, cb_ = np.array(ob), np.array(cb_)
        ordinal[key] = {"or": np.exp(b_or), "or_ci": np.exp(np.percentile(ob, [2.5, 97.5])).tolist(),
                        "cum_or": np.exp(c_pt).tolist(),
                        "cum_ci": [np.exp(np.percentile(cb_[:, j], [2.5, 97.5])).tolist() for j in range(K - 1)],
                        "ratio_top_bottom": float(np.exp(c_pt[-1] - c_pt[0])),
                        "ratio_ci": np.exp(np.percentile(cb_[:, -1] - cb_[:, 0], [2.5, 97.5])).tolist()}
        print(key, "ordinal done")

        # 'don't know' handling: respondents who answered all 11 items (no DK/refused), main method
        full = (d[list(A.TF_ITEMS)].isin([1, 2])).all(axis=1).to_numpy()
        dd = d[full].reset_index(drop=True)
        Xc2, g2, code2, w2 = arrays(dd, cov)
        Xg2 = np.column_stack([Xc2[:, :1], g2, Xc2[:, 1:]])
        pt = {"main": main_std(Xg2, code2, w2, levels, 1)}
        bt = []
        for idx in boot_indices(dd, nb):
            try:
                bt.append({"main": main_std(np.column_stack([Xc2[idx][:, :1], g2[idx], Xc2[idx][:, 1:]]),
                                            code2[idx], w2[idx], levels, 1)})
            except np.linalg.LinAlgError:
                continue
        dk[key] = {"table": add_99(summarise(pt, bt, allv)),
                   "n_m": int((g2 == 1).sum()), "n_c": int((g2 == 0).sum()),
                   "drop_m": float(100 * (1 - (g2 == 1).sum() / (g == 1).sum())),
                   "drop_c": float(100 * (1 - (g2 == 0).sum() / (g == 0).sum()))}
        print(key, "DK done")

    out = {"res": res, "overlap": ovl, "ordinal": ordinal, "dk": dk, "levels": allv}
    pickle.dump(out, open(OUT / "sensitivity.pkl", "wb"))
    pd.concat([t.assign(comparison=k) for k, t in res.items()]).to_csv(OUT / "tables" / "sens_methods.csv", index=False)
    pd.concat([v["table"].assign(comparison=k) for k, v in dk.items()]).to_csv(OUT / "tables" / "sens_dk.csv", index=False)
    for k in res:
        print(k)
        print(res[k].pivot(index="level", columns="method", values="est").loc[allv, METHODS].round(2))
        print({kk: (np.round(v, 3) if not isinstance(v, list) else np.round(v, 3).tolist()) for kk, v in ovl[k].items()})
        print({kk: v for kk, v in ordinal[k].items()})
        print(dk[k]["table"][["level", "est", "lo", "hi"]].round(2).values.tolist(), dk[k]["drop_m"], dk[k]["drop_c"])


if __name__ == "__main__":
    main()
