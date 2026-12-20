"""
Three-group version of the antisemitism-level analysis: Muslims, Christians, and respondents who are neither
(the rest of the general-population sample). Muslims and Christians are each compared with 'Neither'.

Group definition (after the 21 general-sample Muslims are moved, as in the main analysis):
    Muslim     : adl_core 'muslim' == 1
    Christian  : not Muslim and Q68 RELIGION == 1 (Christian)
    Neither    : everyone else (no religion, other, Jewish, Buddhist, Hindu, don't know/refused)
Weights are scaled within each of the three groups to sum to the group's n (the main analysis does the same
for its two groups). Models use one design for all three groups: indicators for Muslim and Christian
(reference: Neither) plus the covariates. Adjusted percentages are standardized to the whole weighted sample,
so all three groups share one reference population. Reuses the estimators in adl_core.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import adl_core as A

GROUPS3 = ["Muslim", "Christian", "Neither"]
TERMS = ["Muslim", "Christian"]          # model terms with the default reference group (Neither)
IND = {"Muslim": "muslim", "Christian": "christian"}


def terms(ref="Neither"):
    """Group indicators in the model for a given reference group."""
    return [g for g in GROUPS3 if g != ref]
LABEL = {"Muslim": "Muslims", "Christian": "Christians", "Neither": "Neither Muslim nor Christian"}


def build_three(raw, edges=A.DEFAULT_BIN_EDGES, labels=A.DEFAULT_BIN_LABELS, move_general_muslims=True,
                moved_weight="one", weight_scaling="sample"):
    """adl_core analysis frame with a three-level group and weights rescaled within the three groups."""
    df = A.build_analysis_frame(raw, edges, labels, move_general_muslims, moved_weight, "sample")
    chris = (df["muslim"] == 0) & (df["RELIGION"] == 1)
    df["group3"] = np.where(df["muslim"] == 1, "Muslim", np.where(chris, "Christian", "Neither"))
    df["christian"] = chris.astype(int)
    w = df["weight_orig"].astype(float).copy()
    if move_general_muslims and moved_weight == "one":
        w[df["moved"]] = 1.0
    for g, idx in df.groupby("group3").groups.items():
        w.loc[idx] = w.loc[idx] * len(idx) / w.loc[idx].sum()
    if weight_scaling == "population":
        # Muslims 1.1% of the total; Christians and Neither split the rest by their weighted shares in the
        # general sample (original weights)
        n = len(df)
        gen = df["muslim"] == 0
        share = df[gen].groupby("group3")["weight_orig"].sum() / df.loc[gen, "weight_orig"].sum()
        for g in GROUPS3:
            m = df["group3"] == g
            target = A.US_MUSLIM_SHARE if g == "Muslim" else (1 - A.US_MUSLIM_SHARE) * share[g]
            w[m] = w[m] / w[m].sum() * target * n
    df["weight"] = w
    return df


def design(df, covariates, ref="Neither"):
    """Intercept, indicators for the two non-reference groups, covariate dummies. The same model whatever the
    reference: only the group parameterization changes."""
    X = A.design_matrix(df, covariates, include_muslim=False)
    for i, g in enumerate(terms(ref)):
        X.insert(1 + i, g, (df["group3"] == g).astype(float))
    return X


def _w(df, weighted):
    return df["weight"].to_numpy(float) if weighted else np.ones(len(df))


# --- descriptives -------------------------------------------------------------------------------
def level_distribution(df, weighted=True):
    w = _w(df, weighted)
    rows = []
    for g in GROUPS3:
        m = (df["group3"] == g).to_numpy()
        for lev in df["as_level"].cat.categories:
            p, lo, hi = A._wprop_ci((df["as_level"] == lev).to_numpy(float)[m], w[m])
            rows.append({"group": g, "level": lev, "pct": 100 * p, "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(rows)


def count_distribution(df, weighted=True):
    w = _w(df, weighted)
    return pd.DataFrame({g: [100 * w[(df["group3"] == g) & (df["as_index"] == k)].sum() / w[df["group3"] == g].sum()
                             for k in range(12)] for g in GROUPS3})


def item_pct(df, weighted=True):
    w = _w(df, weighted)
    return pd.DataFrame({g: [100 * np.average(df.loc[df.group3 == g, c + "_true"], weights=w[df.group3 == g])
                             for c in A.TF_ITEMS] for g in GROUPS3}, index=list(A.TF_ITEMS.values()))


# --- odds ratios ----------------------------------------------------------------------------------
def all_term_ors(df, covariates, weighted=True, comparison="each_level", ref="Neither"):
    X = design(df, covariates, ref)
    w = _w(df, weighted)
    rows = []
    if comparison == "vs_reference":
        fit = A.fit_mlogit(X, df["as_level_code"], w, df["stratum"], len(df["as_level"].cat.categories))
        for j, lev in enumerate(list(df["as_level"].cat.categories)[1:]):
            t = A.or_table(fit["params"][j], fit["se"][j])
            rows.append(t.assign(level=lev, term=t.index).reset_index(drop=True))
    else:
        for lev, y in A._binary_targets(df, comparison):
            fit = A.fit_logit(X, y, w, df["stratum"])
            t = A.or_table(fit["params"], fit["se"])
            rows.append(t.assign(level=lev, term=t.index).reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def group_or(df, covariates, weighted=True, comparison="each_level", ref="Neither"):
    """OR for each non-reference group vs `ref`, each outcome. Long: group, level, OR, CI_low, CI_high, p."""
    t = all_term_ors(df, covariates, weighted, comparison, ref)
    t = t[t["term"].isin(terms(ref))].rename(columns={"term": "group"})
    return t[["group", "level", "OR", "CI_low", "CI_high", "p"]].reset_index(drop=True)


# --- risk scale -----------------------------------------------------------------------------------
def _settings(X, ref="Neither"):
    """Design matrices with everyone set to each group."""
    Xa = X.to_numpy(float)
    idx = {g: X.columns.get_loc(g) for g in terms(ref)}
    out = {}
    for g in GROUPS3:
        Z = Xa.copy()
        for h, k in idx.items():
            Z[:, k] = 1.0 if h == g else 0.0
        out[g] = Z
    return out


def _std_risks(df, covariates, weighted, comparison):
    X = design(df, covariates)
    Z = _settings(X)  # standardized risks do not depend on the parameterization
    w = _w(df, weighted)
    out = []
    for lev, y in A._binary_targets(df, comparison):
        b = A.fit_logit(X, y, w, df["stratum"], compute_se=False)["params"].to_numpy()
        out.append((lev, {g: float(np.sum(w / (1 + np.exp(-(Z[g] @ b)))) / w.sum()) for g in GROUPS3}))
    return out


def risk_table(df, covariates, weighted=True, comparison="each_level", n_boot=300, seed=2017, ref="Neither"):
    """Long table: level, group (Muslim/Christian vs Neither), pct (adjusted % for the group), pct_ref
    (Neither), RR, RD, with percentile bootstrap CIs (resampling within the original samples). Also returns
    the Neither rows (group 'Neither', RR = 1) so adjusted distributions can be drawn for all three groups."""
    if comparison == "vs_reference":
        comparison = "each_level"
    est = _std_risks(df, covariates, weighted, comparison)
    rows = []
    for lev, r in est:
        for g in GROUPS3:
            rows.append({"level": lev, "group": g, "pct": 100 * r[g], "pct_ref": 100 * r[ref],
                         "RR": r[g] / r[ref], "RD": 100 * (r[g] - r[ref])})
    out = pd.DataFrame(rows)
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        strata = df["stratum"].to_numpy()
        idx_by = [np.flatnonzero(strata == h) for h in np.unique(strata)]
        B = []
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by])
            try:
                r = _std_risks(df.iloc[idx].reset_index(drop=True), covariates, weighted, comparison)
            except np.linalg.LinAlgError:
                continue
            B.append([[x[1][g] for g in GROUPS3] for x in r])
        B = np.array(B)  # boot x level x group
        refB = B[:, :, GROUPS3.index(ref)]
        q = lambda a: (np.percentile(a, 2.5, axis=0), np.percentile(a, 97.5, axis=0))
        cols = {k: [] for k in ["pct_lo", "pct_hi", "RR_lo", "RR_hi", "RD_lo", "RD_hi"]}
        for i in range(B.shape[1]):
            for j in range(3):
                p = q(B[:, i, j])
                rr = q(B[:, i, j] / refB[:, i])
                rd = q(B[:, i, j] - refB[:, i])
                cols["pct_lo"].append(100 * p[0]); cols["pct_hi"].append(100 * p[1])
                cols["RR_lo"].append(rr[0]); cols["RR_hi"].append(rr[1])
                cols["RD_lo"].append(100 * rd[0]); cols["RD_hi"].append(100 * rd[1])
        for k, v in cols.items():
            out[k] = v
    return out


def _covariate_risks(df, covariates, weighted, comparison, ref="Neither"):
    """Standardized risk for every term (group terms and covariate levels) set to that level vs its reference."""
    X = design(df, covariates, ref)
    Xa = X.to_numpy(float)
    cols = list(X.columns)
    sets = {"Group": terms(ref)}
    for c in covariates:
        sets[c] = [k for k in cols if k.startswith(c + ": ")]
    w = _w(df, weighted)
    out = {}
    for lev, y in A._binary_targets(df, comparison):
        b = A.fit_logit(X, y, w, df["stratum"], compute_se=False)["params"].to_numpy()
        for s, tset in sets.items():
            idx = [cols.index(k) for k in tset]
            X0 = Xa.copy()
            X0[:, idx] = 0.0
            r0 = np.sum(w / (1 + np.exp(-(X0 @ b)))) / w.sum()
            for k, term in zip(idx, tset):
                X1 = X0.copy()
                X1[:, k] = 1.0
                out[(lev, term)] = (np.sum(w / (1 + np.exp(-(X1 @ b)))) / w.sum(), r0)
    return out


def covariate_rr_table(df, covariates, weighted=True, comparison="each_level", n_boot=300, seed=2017,
                       ref="Neither"):
    est = _covariate_risks(df, covariates, weighted, comparison, ref)
    keys = list(est)
    out = pd.DataFrame({"level": [k[0] for k in keys], "term": [k[1] for k in keys],
                        "RR": [est[k][0] / est[k][1] for k in keys]})
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        strata = df["stratum"].to_numpy()
        idx_by = [np.flatnonzero(strata == h) for h in np.unique(strata)]
        B = np.full((n_boot, len(keys)), np.nan)
        for i in range(n_boot):
            idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by])
            try:
                r = _covariate_risks(df.iloc[idx].reset_index(drop=True), covariates, weighted, comparison, ref)
            except np.linalg.LinAlgError:
                continue
            B[i] = [r[k][0] / r[k][1] if k in r else np.nan for k in keys]
        out["RR_lo"] = np.nanpercentile(B, 2.5, axis=0)
        out["RR_hi"] = np.nanpercentile(B, 97.5, axis=0)
    return out


def _specs(covariates):
    s = [("Unadjusted", [])] + [(f"+ {c} only", [c]) for c in covariates] + [("Fully adjusted", covariates)]
    return s + [(f"Full − {c}", [x for x in covariates if x != c]) for c in covariates]


def risk_confounding(df, covariates, weighted=True, comparison="each_level", n_boot=200, ref="Neither"):
    rows = []
    for name, cov in _specs(covariates):
        t = risk_table(df, cov, weighted, comparison, n_boot=n_boot, ref=ref)
        rows.append(t[t.group != ref].assign(model=name))
    return pd.concat(rows, ignore_index=True)


def or_confounding(df, covariates, weighted=True, comparison="each_level", ref="Neither"):
    return pd.concat([group_or(df, cov, weighted, comparison, ref).assign(model=name)
                      for name, cov in _specs(covariates)], ignore_index=True)
