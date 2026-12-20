"""
Favorability toward Jews (Q7A) among Muslims: candidate explanatory factors and models.

Outcome: 'fav' = 1 if Q7A = Favorable, 0 otherwise (unfavorable, can't rate, don't recognize).
Robustness outcome: favorable vs unfavorable among those who gave a rating.
All factors are categorical; codings below. Built on adl_core (same weights and variance method).
"""
import numpy as np
import pandas as pd
from scipy import stats

import adl_core as A

# column -> (label, {code: level}, reference level, domain)
# codes not listed map to the last ("DK / not asked") level when one is given via `other`
ORIGIN = {
    "Arab": "Arab", "Lebanese": "Arab", "Syrian": "Arab", "Jordanian": "Arab", "Egyptian": "Arab",
    "Iranian": "Iranian/Afghan", "Persian": "Iranian/Afghan", "Afghan": "Iranian/Afghan",
    "Asian Indian": "South Asian", "Indian": "South Asian", "Bangladeshi": "South Asian",
    "Pakistani": "South Asian", "Somali": "Somali/African", "African": "Somali/African",
    "Uncoded": "Not coded",
}

# Q7C-E: opinion of Christians, Hindus, Buddhists (1 fav, 2 unfav, 3 can't rate, 4 don't recognize)
OTHER_GROUPS = ["CHRISTIANSPOP", "HINDUSPOP", "BUDDHISTSPOP"]

FACTORS = {
    # --- background ---------------------------------------------------------
    "Ethnic origin": dict(domain="Background", col="ETHNICITY_USA_STRING", ref="South Asian",
                          map=lambda s: s.map(ORIGIN).fillna("Other origin"),
                          levels=["Arab", "Iranian/Afghan", "South Asian", "Somali/African", "Other origin", "Not coded"]),
    "Religious attendance": dict(domain="Background", col="RELATTEND", ref="Never",
                                 codes={1: "Weekly or more", 2: "Weekly or more", 3: "Weekly or more",
                                        4: "Monthly or less", 5: "Monthly or less", 6: "Never", 7: "Attend DK"},
                                 levels=["Weekly or more", "Monthly or less", "Never", "Attend DK"]),
    # --- contact and information -------------------------------------------
    "Contact with Jews": dict(domain="Contact & information", col="JEWINTERACT", ref="Often",
                              codes={1: "Often", 2: "Often", 3: "Occasionally", 4: "Occasionally", 5: "Occasionally",
                                     6: "Never met one", 7: "Contact DK"},
                              levels=["Often", "Occasionally", "Never met one", "Contact DK"]),
    "Main source on Jews": dict(domain="Contact & information", col="JEWINFO", ref="Other people",
                                codes={1: "Television", 2: "Radio/newspapers", 3: "Radio/newspapers", 4: "Internet",
                                       5: "Religious leader", 6: "Other people", 7: "Source DK"},
                                levels=["Other people", "Television", "Radio/newspapers", "Internet",
                                        "Religious leader", "Source DK"]),
    # --- general warmth toward other religious groups ------------------------
    "Views of other religious groups": dict(
        domain="Views of other religions", col=None, ref="Favorable to all three",
        map=lambda d: pd.Series(np.select(
            [(d[OTHER_GROUPS] == 2).any(axis=1), (d[OTHER_GROUPS] >= 3).any(axis=1)],
            ["Unfavorable to one or more", "No rating for one or more"], "Favorable to all three"), index=d.index),
        levels=["Favorable to all three", "No rating for one or more", "Unfavorable to one or more"]),
    # --- Israel ------------------------------------------------------------------
    "Opinion of Israel": dict(domain="Israel", col="ISRAELPOP", ref="Favorable",
                              codes={1: "Favorable", 2: "Unfavorable", 3: "No rating", 4: "No rating"},
                              levels=["Favorable", "Unfavorable", "No rating"]),
    "Israel shapes view of Jews": dict(domain="Israel", col="ISRAELINF", ref="No influence",
                                       codes={1: "Major influence", 2: "Minor influence", 3: "No influence", 4: "Influence DK"},
                                       levels=["No influence", "Minor influence", "Major influence", "Influence DK"]),
    # --- stereotypes and the Holocaust ------------------------------------------
    "Stereotype level": dict(domain="Stereotypes & Holocaust", col="as_level", ref="None",
                             map=lambda s: s.astype(str), levels=list(A.DEFAULT_BIN_LABELS)),
    "Holocaust views": dict(domain="Stereotypes & Holocaust", col="HOLOSTATEMENTS", ref="Happened, numbers accurate",
                            codes={1: "Myth or exaggerated", 2: "Myth or exaggerated", 3: "Happened, numbers accurate",
                                   4: "Holocaust DK/not heard"},
                            levels=["Happened, numbers accurate", "Myth or exaggerated", "Holocaust DK/not heard"],
                            fill="Holocaust DK/not heard"),
    # --- experience as a Muslim in the US (oversample questions) -----------------
    "Felt need to hide being Muslim": dict(domain="Experience & politics", col="USMUS_HIDEMUSLIM", ref="No",
                                           codes={1: "Yes", 2: "No", 3: "Hide DK/not asked"},
                                           levels=["No", "Yes", "Hide DK/not asked"], fill="Hide DK/not asked"),
    "Opinion of Trump": dict(domain="Experience & politics", col="USMUS_TRUMPPOP", ref="Unfavorable",
                             codes={1: "Favorable", 2: "Favorable", 3: "Unfavorable", 4: "Unfavorable",
                                    5: "Trump DK/not asked"},
                             levels=["Unfavorable", "Favorable", "Trump DK/not asked"], fill="Trump DK/not asked"),
}
DOMAINS = list(dict.fromkeys(f["domain"] for f in FACTORS.values()))

# The 11 stereotype statements (Q8A-K) as three-level factors: probably true / probably false / don't know
ITEM_FACTORS = {
    lab: dict(domain="Stereotype items", col=col, ref="Probably false",
              codes={1: "Probably true", 2: "Probably false", 3: "Don't know"},
              levels=["Probably false", "Probably true", "Don't know"])
    for col, lab in A.TF_ITEMS.items()
}


# Preferred coding of views of other religions: how many of Christians, Hindus, Buddhists are rated favorably.
# Fits better than the 3-level version above (weighted pseudo-R2 0.42 vs 0.32, with demographics) and shows a
# clean gradient; it folds unfavorable and no-rating answers together.
ALT_FACTORS = {
    "Other religions rated favorably": dict(
        domain="Views of other religions", col=None, ref="All three",
        map=lambda d: (d[OTHER_GROUPS] == 1).sum(axis=1).map({3: "All three", 2: "Two", 1: "One", 0: "None"}),
        levels=["All three", "Two", "One", "None"]),
}
# factor set used in the write-up: the count coding replaces the 3-level one
DOC_FACTORS = ["Other religions rated favorably"] + [f for f in FACTORS if f != "Views of other religious groups"]


def _reg(name):
    for reg in (FACTORS, ITEM_FACTORS, ALT_FACTORS):
        if name in reg:
            return reg[name]
    raise KeyError(name)


def add_factors(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["fav"] = (d["JEWSPOP"] == 1).astype(float)
    d["unfav"] = (d["JEWSPOP"] == 2).astype(float)
    for name, f in {**FACTORS, **ITEM_FACTORS, **ALT_FACTORS}.items():
        if "codes" in f:
            s = d[f["col"]].map(f["codes"])
        elif f["col"] is None:
            s = f["map"](d)
        else:
            s = f["map"](d[f["col"]])
        if "fill" in f:
            s = s.fillna(f["fill"])
        d[name] = pd.Categorical(s, categories=f["levels"])
    return d


def dummies(d: pd.DataFrame, names: list) -> pd.DataFrame:
    """Treatment-coded dummies for FACTORS or adl_core.COVARIATES (their own reference levels).
    Levels with no respondents are dropped."""
    parts = []
    for name in names:
        ref = A.COVARIATES[name][2] if name in A.COVARIATES else _reg(name)["ref"]
        for lev in d[name].cat.categories:
            if lev == ref:
                continue
            x = (d[name] == lev).astype(float)
            if x.sum() > 0:
                parts.append(x.rename(f"{name}: {lev}"))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=d.index)


def _X(d, names):
    return pd.concat([pd.Series(1.0, index=d.index, name="Intercept"), dummies(d, names)], axis=1)


def _ll(y, p, w):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))))


def fit(d, names, outcome="fav", weighted=True, compute_se=True):
    X = _X(d, names)
    w = d["weight"].to_numpy(float) if weighted else np.ones(len(d))
    f = A.fit_logit(X, d[outcome].to_numpy(float), w, d["stratum"].to_numpy(), compute_se=compute_se)
    f["X"], f["w"] = X, w
    f["p_hat"] = 1 / (1 + np.exp(-X.to_numpy(float) @ f["params"].to_numpy()))
    return f


def wald(f, prefix):
    """Joint Wald test of all dummies whose name starts with prefix."""
    cols = [i for i, c in enumerate(f["X"].columns) if c.startswith(prefix + ":")]
    b = f["params"].to_numpy()[cols]
    V = f["cov"][np.ix_(cols, cols)]
    stat = float(b @ np.linalg.solve(V, b))
    return stat, len(cols), float(stats.chi2.sf(stat, len(cols)))


def pseudo_r2(d, names, outcome="fav", weighted=True):
    """Weighted McFadden R2 vs the intercept-only model."""
    f = fit(d, names, outcome, weighted, compute_se=False)
    y = d[outcome].to_numpy(float)
    p0 = np.average(y, weights=f["w"])
    return 1 - _ll(y, f["p_hat"], f["w"]) / _ll(y, np.full_like(y, p0), f["w"])


def bivariate(d, weighted=True, outcome="fav"):
    """Weighted % with the outcome at each level of each factor, n, and the Wald p for the factor."""
    w = d["weight"] if weighted else pd.Series(1.0, index=d.index)
    rows = []
    for name, f in FACTORS.items():
        p = wald(fit(d, [name], outcome, weighted), name)[2]
        for lev in f["levels"]:
            m = d[name] == lev
            if m.sum() == 0:
                continue
            rows.append({"domain": f["domain"], "factor": name, "level": lev, "n": int(m.sum()),
                         "pct": 100 * np.average(d.loc[m, outcome], weights=w[m]), "p_factor": p})
    return pd.DataFrame(rows)


def _std_pr(d, names, factor, params, w):
    """Standardized % for each level of `factor` (everyone set to that level) and PR vs its reference."""
    out = {}
    for lev in d[factor].cat.categories:
        if not (d[factor] == lev).any():
            continue
        dd = d.copy()
        dd[factor] = pd.Categorical([lev] * len(dd), categories=d[factor].cat.categories)
        X = _X(dd, names).reindex(columns=params.index, fill_value=0.0)
        out[lev] = np.average(1 / (1 + np.exp(-X.to_numpy(float) @ params.to_numpy())), weights=w)
    return out


def adjusted_prs(d, adjust, factors=None, outcome="fav", weighted=True, n_boot=200, seed=7):
    """For each factor: model = factor + `adjust` (a list of other factor/covariate names, the factor itself
    removed). Returns the standardized % at each level, PR vs the reference with a percentile bootstrap CI
    (resampling within strata), and the factor's Wald p."""
    factors = factors or list(FACTORS)
    rng = np.random.default_rng(seed)
    strata = d["stratum"].to_numpy()
    idx_by = {s: np.where(strata == s)[0] for s in np.unique(strata)}
    boots = [np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by.values()]) for _ in range(n_boot)]
    rows = []
    for fac in factors:
        names = [fac] + [a for a in adjust if a != fac]
        ref = _reg(fac)["ref"]
        f = fit(d, names, outcome, weighted)
        est = _std_pr(d, names, fac, f["params"], f["w"])
        p = wald(f, fac)[2]
        bs = {lev: [] for lev in est}
        for b in boots:
            db = d.iloc[b].reset_index(drop=True)
            try:
                fb = fit(db, names, outcome, weighted, compute_se=False)
            except Exception:
                continue
            eb = _std_pr(db, names, fac, fb["params"], fb["w"])
            for lev in est:
                if lev in eb and ref in eb:
                    bs[lev].append(eb[lev] / eb[ref])
        for lev, v in est.items():
            ci = np.percentile(bs[lev], [2.5, 97.5]) if lev != ref and bs[lev] else (np.nan, np.nan)
            rows.append({"domain": _reg(fac)["domain"], "factor": fac, "level": lev, "ref": lev == ref,
                         "n": int((d[fac] == lev).sum()), "pct_std": 100 * v, "PR": v / est[ref],
                         "lo": ci[0], "hi": ci[1], "p_factor": p})
    return pd.DataFrame(rows)


def domain_r2(d, base, outcome="fav", weighted=True, factors=None):
    """Pseudo-R2 of: base (demographics) alone; base + each domain; full; and the drop in R2 when each
    domain is removed from the full model (its unique contribution)."""
    factors = factors or list(FACTORS)
    doms = {dom: [n for n in factors if _reg(n)["domain"] == dom] for dom in DOMAINS}
    allf = [n for v in doms.values() for n in v]
    r_base = pseudo_r2(d, base, outcome, weighted)
    r_full = pseudo_r2(d, base + allf, outcome, weighted)
    rows = [{"domain": "Demographics", "alone": r_base, "unique": r_full - pseudo_r2(d, allf, outcome, weighted)}]
    for dom, names in doms.items():
        rows.append({"domain": dom, "alone": pseudo_r2(d, names, outcome, weighted),
                     "added_to_demog": pseudo_r2(d, base + names, outcome, weighted) - r_base,
                     "unique": r_full - pseudo_r2(d, base + [n for n in allf if n not in names], outcome, weighted)})
    out = pd.DataFrame(rows)
    out.attrs["full"] = r_full
    return out


OUTCOME3 = {1: "Favorable", 2: "Unfavorable", 3: "No rating", 4: "No rating"}


def outcome_split(d, by=None, weighted=True):
    """Weighted % favorable / no rating / unfavorable toward Jews, overall (by=None) or for each level of each
    factor in `by`."""
    w = d["weight"] if weighted else pd.Series(1.0, index=d.index)
    o = d["JEWSPOP"].map(OUTCOME3)
    rows = []
    groups = [("All", "All", pd.Series(True, index=d.index))] if by is None else \
        [(f, lev, d[f] == lev) for f in by for lev in d[f].cat.categories]
    for fac, lev, m in groups:
        if m.sum() == 0:
            continue
        r = {"factor": fac, "level": lev, "n": int(m.sum())}
        for k in ["Favorable", "No rating", "Unfavorable"]:
            r[k] = 100 * np.average(o[m] == k, weights=w[m])
        rows.append(r)
    return pd.DataFrame(rows)


def item_equal_effects(d, adjust, outcome="fav", weighted=True):
    """Do the 11 'probably true' answers have equal effects? Model: adjust + number endorsed + 10 item
    indicators (one dropped); design-based Wald test that the 10 deviations are all 0."""
    X = pd.concat([_X(d, adjust), (d[list(A.TF_ITEMS)] == 1).sum(axis=1).astype(float).rename("n_true"),
                   (d[list(A.TF_ITEMS)[1:]] == 1).astype(float)], axis=1)
    w = d["weight"].to_numpy(float) if weighted else np.ones(len(d))
    f = A.fit_logit(X, d[outcome].to_numpy(float), w, d["stratum"].to_numpy())
    idx = [X.columns.get_loc(c) for c in list(A.TF_ITEMS)[1:]]
    b = f["params"].to_numpy()[idx]
    stat = float(b @ np.linalg.solve(f["cov"][np.ix_(idx, idx)], b))
    return stat, len(idx), float(stats.chi2.sf(stat, len(idx)))


def _std_ovr(d, X, params, col, w):
    p = {}
    for v in (1.0, 0.0):
        Xa = X.copy()
        Xa[col] = v
        p[v] = np.average(1 / (1 + np.exp(-Xa.to_numpy(float) @ params.to_numpy())), weights=w)
    return p[1.0], p[0.0]


def ovr_prs(d, factors, adjust, outcome="fav", weighted=True, n_boot=200, seed=11, levels=None):
    """One-vs-rest: for each level of each factor, the standardized % with the outcome if everyone were in that
    level vs if no one were (all other levels of that factor pooled), and their ratio (PR) and difference.
    Model: indicator for the level + `adjust` (factor/covariate names; the factor itself is removed).
    `levels` optionally restricts which levels are estimated ({factor: [levels]}).
    95% CIs: percentile bootstrap within strata."""
    rng = np.random.default_rng(seed)
    strata = d["stratum"].to_numpy()
    idx_by = {s: np.where(strata == s)[0] for s in np.unique(strata)}
    boots = [np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by.values()]) for _ in range(n_boot)]
    w_all = d["weight"].to_numpy(float) if weighted else np.ones(len(d))
    rows = []
    for fac in factors:
        others = [a for a in adjust if a != fac]
        base = _X(d, others)
        for lev in (levels or {}).get(fac, list(d[fac].cat.categories)):
            if not (d[fac] == lev).any():
                continue
            col = "__level"
            X = base.assign(**{col: (d[fac] == lev).astype(float)})
            y = d[outcome].to_numpy(float)
            f = A.fit_logit(X, y, w_all, strata)
            p1, p0 = _std_ovr(d, X, f["params"], col, w_all)
            k = list(X.columns).index(col)
            z = f["params"].iloc[k] / f["se"].iloc[k]
            bs = []
            for b in boots:
                Xb = X.iloc[b].reset_index(drop=True)
                keep = Xb.columns[(Xb != 0).any(axis=0) | (Xb.columns == "Intercept")]
                Xb = Xb[keep]
                if col not in Xb or Xb[col].nunique() < 2:
                    continue
                try:
                    fb = A.fit_logit(Xb, y[b], w_all[b], strata[b], compute_se=False)
                except Exception:
                    continue
                q1, q0 = _std_ovr(None, Xb, fb["params"], col, w_all[b])
                bs.append(q1 / q0)
            lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
            obs = d[fac] == lev
            rows.append({"domain": _reg(fac)["domain"], "factor": fac, "level": lev, "n": int(obs.sum()),
                         "pct_obs": 100 * np.average(d.loc[obs, outcome], weights=w_all[obs.to_numpy()]),
                         "pct_rest_obs": 100 * np.average(d.loc[~obs, outcome], weights=w_all[~obs.to_numpy()]),
                         "pct_level": 100 * p1, "pct_rest": 100 * p0, "PR": p1 / p0, "lo": lo, "hi": hi,
                         "RD": 100 * (p1 - p0), "p": float(2 * stats.norm.sf(abs(z)))})
    return pd.DataFrame(rows)


# factors asked of both the general-population sample and the Muslim oversample
COMMON_FACTORS = ["Other religions rated favorably", "Stereotype level", "Opinion of Israel",
                  "Israel shapes view of Jews", "Contact with Jews", "Holocaust views", "Religious attendance",
                  "Main source on Jews"]


def group_difference(d, factor, adjust, outcome="fav", weighted=True):
    """Does the association of `factor` with the outcome differ between Muslims and non-Muslims?
    Pooled weighted logistic model: Muslim + adjust + Muslim x adjust + factor + Muslim x factor. Design-based
    Wald test of the Muslim x factor terms (odds-ratio scale), strata = original samples."""
    mus = d["muslim"].astype(float).to_numpy()
    base = _X(d, adjust)
    fac = dummies(d, [factor])
    fac = fac.loc[:, fac.sum() > 0]
    inter_a = base.drop(columns="Intercept").mul(mus, axis=0).add_prefix("M x ")
    inter_f = fac.mul(mus, axis=0).add_prefix("M x ")
    X = pd.concat([base, pd.Series(mus, index=d.index, name="Muslim"), inter_a, fac, inter_f], axis=1)
    X = X.loc[:, (X != 0).any(axis=0)]
    w = d["weight"].to_numpy(float) if weighted else np.ones(len(d))
    f = A.fit_logit(X, d[outcome].to_numpy(float), w, d["stratum"].to_numpy())
    idx = [X.columns.get_loc(c) for c in inter_f.columns if c in X.columns]
    b = f["params"].to_numpy()[idx]
    stat = float(b @ np.linalg.solve(f["cov"][np.ix_(idx, idx)], b))
    return stat, len(idx), float(stats.chi2.sf(stat, len(idx)))


# full wording of Q8A-K (codebook), keyed by the short labels in adl_core.TF_ITEMS
ITEM_WORDING = {
    "More loyal to Israel than to this country": "Jews are more loyal to Israel than to this country",
    "Too much power in the business world": "Jews have too much power in the business world",
    "Too much power in international financial markets": "Jews have too much power in international financial markets",
    "Still talk too much about the Holocaust": "Jews still talk too much about what happened to them in the Holocaust",
    "Don't care about anyone but their own kind": "Jews don't care what happens to anyone but their own kind",
    "Too much control over global affairs": "Jews have too much control over global affairs",
    "Too much control over the US government": "Jews have too much control over the United States government",
    "Think they are better than other people": "Jews think they are better than other people",
    "Too much control over the global media": "Jews have too much control over the global media",
    "Responsible for most of the world's wars": "Jews are responsible for most of the world's wars",
    "People hate Jews because of the way Jews behave": "People hate Jews because of the way Jews behave",
}
