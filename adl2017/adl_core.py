"""
Core functions for the ADL 2017 US survey analysis:
antisemitic stereotype endorsement among US Muslims vs non-Muslims.

Everything the pipeline (run_all.py) and the Colab notebook need lives here:
  - load_raw()            read the two sample sheets from the Excel file
  - build_analysis_frame  recode variables, build antisemitism levels, set weights
  - describe()            weighted / unweighted descriptive tables
  - fit_logit / fit_mlogit  survey-weighted (binary / multinomial) logistic regression
                          with Taylor-linearized (sandwich) standard errors
  - run_models()          all regression results used in the report

Only numpy, pandas and scipy are required.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Survey items and codings
# ---------------------------------------------------------------------------

# The 11 ADL Global 100 stereotype items (Q8A-Q8K). 1 = "Probably true".
TF_ITEMS = {
    "TFISRAELLOYAL":   "More loyal to Israel than to this country",
    "TFPOWERBUS":      "Too much power in the business world",
    "TFPOWERINT":      "Too much power in international financial markets",
    "TFHOLOCAUST":     "Still talk too much about the Holocaust",
    "TFDONTCARE":      "Don't care about anyone but their own kind",
    "TFCONTROLGLOBAL": "Too much control over global affairs",
    "TFCONTROLUSA":    "Too much control over the US government",
    "TFJBETTER":       "Think they are better than other people",
    "TFCONTROLMEDIA":  "Too much control over the global media",
    "TFWARRESP":       "Responsible for most of the world's wars",
    "TFBEHAVE":        "People hate Jews because of the way Jews behave",
}

# Default antisemitism levels (number of stereotypes rated "probably true").
# Each bin is defined by its lower edge; the last bin runs to 11.
DEFAULT_BIN_EDGES = [0, 1, 3, 6, 9]
DEFAULT_BIN_LABELS = ["None", "Some", "Moderate", "Elevated", "Very elevated"]

# Covariates: name -> (source column(s), {code: label}, reference label)
COVARIATES = {
    "Age group": ("New_Age",
            {1: "18-24", 2: "25-34", 3: "35-49", 4: "50-64", 5: "65+", 6: "Age refused"},
            "35-49"),
    "Sex": ("GENDER", {1: "Male", 2: "Female"}, "Male"),
    "Education": ("ED_Age2",
                  {1: "0-12 yrs", 2: "13-15 yrs", 3: "16-17 yrs", 4: "18+ yrs", 5: "Educ. refused"},
                  "0-12 yrs"),
    "Race/ethnicity": ("CombRace_USAONLY",
                       {1: "White", 2: "Black", 3: "Hispanic", 4: "Asian", 5: "Other race",
                        6: "Race DK/refused"},
                       "White"),
    "Region": ("REGION",  # built from GEORECODE (general) / GEO_USA (oversample)
               {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"},
               "South"),
    "Marital status": ("MARITAL",
                       {1: "Married", 2: "Single", 3: "Divorced", 4: "Separated", 5: "Widowed",
                        6: "Marital DK/refused"},
                       "Married"),
    "Religious attendance": ("RELATTEND",
                             {1: "Daily", 2: "Several times/week", 3: "Weekly",
                              4: "1-2 times/month", 5: "< monthly", 6: "Never",
                              7: "Attend DK/refused"},
                             "Never"),
}
MAIN_COVARIATES = ["Age group", "Sex", "Education", "Race/ethnicity", "Region"]
EXTENDED_COVARIATES = MAIN_COVARIATES + ["Marital status", "Religious attendance"]

RELIGION_LABELS = {1: "Christian", 2: "Muslim", 3: "Hindu", 4: "Buddhist", 5: "Jewish",
                   6: "Other", 7: "None/atheist/agnostic", 8: "DK/refused"}

# Extra attitude items shown in the descriptive tables: column -> (label, {code: label})
EXTRA_ITEMS = {
    "JEWSPOP": ("Opinion of Jews", {1: "Favorable", 2: "Unfavorable", 3: "Can't rate", 4: "Don't recognize"}),
    "ISRAELPOP": ("Opinion of Israel", {1: "Favorable", 2: "Unfavorable", 3: "Can't rate", 4: "Don't recognize"}),
    "HOLOSTATEMENTS": ("Views on the Holocaust",
                       {1: "Myth / did not happen", 2: "Happened, numbers exaggerated",
                        3: "Happened, numbers accurate", 4: "DK/refused"}),
    "JEWINTERACT": ("Interaction with Jewish people",
                    {1: "Very often", 2: "Somewhat often", 3: "Not very often", 4: "A few times",
                     5: "Once", 6: "Never met a Jewish person", 7: "DK/refused"}),
}

SAMPLE_SHEETS = {"General": "US-Main 2017", "Oversample": "US Muslims"}

# Muslim share of US adults (Pew Research Center 2017: ~1.1% of the population)
# Used only in the optional "population" weight-scaling sensitivity check.
US_MUSLIM_SHARE = 0.011


# ---------------------------------------------------------------------------
# Loading and recoding
# ---------------------------------------------------------------------------

def load_raw(path: str) -> pd.DataFrame:
    """Read the general-population and Muslim-oversample sheets and stack them.

    The sheets contain a few footer rows (counts and a 'Label' row); only rows
    with COUNTRY_2017 equal to 5 (USA - Main) or 6 (USA - Muslim) are kept.
    """
    frames = []
    for sample, sheet in SAMPLE_SHEETS.items():
        d = pd.read_excel(path, sheet_name=sheet)
        d = d[pd.to_numeric(d["COUNTRY_2017"], errors="coerce").isin([5, 6])].copy()
        d.insert(0, "sample", sample)
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    for c in raw.columns:
        if c not in ("sample", "Variable", "RELIGION_STRINGOTHER", "ETHNICITY_USA_STRING",
                     "LANG_USA_STRING"):
            raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.copy()
    raw["uid"] = raw["sample"].str[0] + raw["ID"].astype(int).astype(str)
    return raw


def make_levels(index: pd.Series, edges=DEFAULT_BIN_EDGES, labels=DEFAULT_BIN_LABELS) -> pd.Categorical:
    """Bin the 0-11 stereotype count. edges are lower bounds, e.g. [0,1,3,6,9]."""
    if len(edges) != len(labels):
        raise ValueError("Need one label per bin edge.")
    bounds = list(edges) + [12]
    return pd.cut(index, bins=bounds, right=False, labels=labels)


def bin_ranges(edges=DEFAULT_BIN_EDGES):
    """Text ranges for each bin, e.g. ['0', '1-2', '3-5', '6-8', '9-11']."""
    out = []
    for lo, hi in zip(edges, list(edges[1:]) + [12]):
        out.append(str(lo) if hi - 1 == lo else f"{lo}-{hi - 1}")
    return out


def build_analysis_frame(raw: pd.DataFrame,
                         edges=DEFAULT_BIN_EDGES,
                         labels=DEFAULT_BIN_LABELS,
                         move_general_muslims: bool = True,
                         moved_weight: str = "one",
                         weight_scaling: str = "sample") -> pd.DataFrame:
    """Recode the stacked raw data into the analysis frame.

    move_general_muslims : if True, the respondents in the general sample who
        self-identify as Muslim (Q68 RELIGION == 2) are analysed as Muslims.
        If False, 'Muslim' means 'in the oversample' and the general-sample
        Muslims stay in the non-Muslim group (the dataset as delivered).
    moved_weight : weight for the moved respondents.
        'one'     -> 1.0 (the mean oversample weight)              [default]
        'keep'    -> their original general-sample weight
        'exclude' -> drop them from the analysis entirely
    weight_scaling : how the two groups' weights relate to each other.
        'sample'     -> each group's weights sum to its own n      [default]
        'population' -> Muslims' weights sum to US_MUSLIM_SHARE of the total
    """
    df = raw.copy()

    # --- antisemitism index and levels ------------------------------------
    df["as_index"] = (df[list(TF_ITEMS)] == 1).sum(axis=1).astype(int)
    for c in TF_ITEMS:
        df[c + "_true"] = (df[c] == 1).astype(int)
    df["as_level"] = make_levels(df["as_index"], edges, labels)
    df["as_level_code"] = df["as_level"].cat.codes.astype(int)

    # --- group membership ---------------------------------------------------
    self_muslim = df["RELIGION"] == 2
    df["moved"] = (df["sample"] == "General") & self_muslim
    if move_general_muslims:
        df["muslim"] = self_muslim.astype(int)
    else:
        df["muslim"] = (df["sample"] == "Oversample").astype(int)
        df["moved"] = False
    df["group"] = np.where(df["muslim"] == 1, "Muslim", "Non-Muslim")

    # --- weights --------------------------------------------------------------
    df["weight_orig"] = df["InternationalTotalWeight"].astype(float)
    w = df["weight_orig"].copy()
    if move_general_muslims:
        if moved_weight == "one":
            w[df["moved"]] = 1.0
        elif moved_weight == "exclude":
            df = df[~df["moved"]].copy()
            w = w[df.index]
        elif moved_weight != "keep":
            raise ValueError("moved_weight must be 'one', 'keep' or 'exclude'")
    # normalise within group: weights sum to group n (mean 1)
    for gname, idx in df.groupby("group").groups.items():
        w.loc[idx] = w.loc[idx] * len(idx) / w.loc[idx].sum()
    if weight_scaling == "population":
        n = len(df)
        is_m = df["muslim"] == 1
        w[is_m] = w[is_m] / w[is_m].sum() * US_MUSLIM_SHARE * n
        w[~is_m] = w[~is_m] / w[~is_m].sum() * (1 - US_MUSLIM_SHARE) * n
    elif weight_scaling != "sample":
        raise ValueError("weight_scaling must be 'sample' or 'population'")
    df["weight"] = w

    # --- covariates -----------------------------------------------------------
    df["REGION"] = df["GEORECODE"].fillna(df["GEO_USA"])
    df.loc[df["Age"] > 110, "Age"] = np.nan  # refused age is stored as 2016
    for name, (col, codes, _ref) in COVARIATES.items():
        df[name] = pd.Categorical(df[col].map(codes), categories=list(codes.values()))
    df["Religion (Q68)"] = pd.Categorical(df["RELIGION"].map(RELIGION_LABELS),
                                          categories=list(RELIGION_LABELS.values()))
    for col, (lab, codes) in EXTRA_ITEMS.items():
        df[lab] = pd.Categorical(df[col].map(codes), categories=list(codes.values()))
    df["Elevated+ (6+ stereotypes)"] = (df["as_index"] >= 6).astype(int)
    df["stratum"] = df["sample"]  # original sampling stratum, used for variance estimation
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def _wprop_ci(x: np.ndarray, w: np.ndarray, z=1.96):
    """Weighted proportion with a linearization CI (each respondent its own PSU)."""
    p = np.sum(w * x) / np.sum(w)
    n = len(x)
    if n < 2:
        return p, np.nan, np.nan
    u = w * (x - p) / np.sum(w)
    se = np.sqrt(n / (n - 1) * np.sum((u - u.mean()) ** 2))
    return p, max(0, p - z * se), min(1, p + z * se)


def describe(df: pd.DataFrame, group_col: str, groups: dict, cat_vars: list,
             weight_col: str = "weight", cont_vars: list | None = None) -> pd.DataFrame:
    """Long-format descriptive table.

    groups : {column header: boolean mask}  (e.g. {'Combined': all, 'General': ...})
    Returns one row per variable level with n, unweighted % and weighted % per group.
    """
    rows = []
    for var in cat_vars:
        cats = df[var].cat.categories if hasattr(df[var], "cat") else sorted(df[var].dropna().unique())
        for lev in cats:
            row = {"Variable": var, "Level": str(lev)}
            for gname, mask in groups.items():
                d = df[mask]
                x = (d[var] == lev).to_numpy()
                w = d[weight_col].to_numpy()
                row[(gname, "n")] = int(x.sum())
                row[(gname, "%")] = 100 * x.mean()
                row[(gname, "wt %")] = 100 * np.sum(w * x) / np.sum(w)
            rows.append(row)
    for var in cont_vars or []:
        row = {"Variable": var, "Level": "mean (SD)"}
        for gname, mask in groups.items():
            d = df[mask]
            ok = d[var].notna().to_numpy()
            x = d[var].to_numpy(float)[ok]
            w = d[weight_col].to_numpy()[ok]
            wm = np.sum(w * x) / np.sum(w)
            wsd = np.sqrt(np.sum(w * (x - wm) ** 2) / np.sum(w))
            row[(gname, "n")] = len(x)
            row[(gname, "%")] = f"{x.mean():.2f} ({x.std():.2f})"
            row[(gname, "wt %")] = f"{wm:.2f} ({wsd:.2f})"
        rows.append(row)
    out = pd.DataFrame(rows).set_index(["Variable", "Level"])
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out


def group_difference_tests(df: pd.DataFrame, cat_vars: list, cont_vars: list = (), weighted: bool = True,
                           group_col: str = "muslim") -> pd.DataFrame:
    """Per-variable test of Muslim vs non-Muslim differences, for Table 1.

    p     : design-based Wald test of association. For a categorical variable, a weighted logistic
            regression of group on the variable's dummies, testing all dummy coefficients = 0 with the
            Taylor-linearized covariance (strata = original samples). For a continuous variable, the
            same with the variable as a single predictor. Analogous to a Rao-Scott chi-square test.
    SMD   : standardized mean difference. Categorical variables use the multi-category version
            (Yang & Dalton 2012): sqrt((pT - pC)' S^-1 (pT - pC)), S = average of the two groups'
            multinomial covariance matrices. Values above 0.1 are usually read as a meaningful imbalance.
    """
    y = df[group_col].to_numpy(float)
    w = _weights(df, weighted)
    strata = df["stratum"].to_numpy()
    g1, g0 = y == 1, y == 0
    rows = []
    for var in cat_vars:
        cats = [c for c in df[var].cat.categories if (df[var] == c).any()]
        D = pd.DataFrame({c: (df[var] == c).astype(float) for c in cats})
        X = pd.concat([pd.Series(1.0, index=df.index, name="Intercept"), D.iloc[:, 1:]], axis=1)
        fit = fit_logit(X, y, w, strata)
        b = fit["params"].to_numpy()[1:]
        V = fit["cov"][1:, 1:]
        stat = float(b @ np.linalg.solve(V, b))
        dof = len(b)
        pT = np.average(D.to_numpy()[g1], axis=0, weights=w[g1])[1:]
        pC = np.average(D.to_numpy()[g0], axis=0, weights=w[g0])[1:]
        cov = lambda p: np.diag(p) - np.outer(p, p)
        S = (cov(pT) + cov(pC)) / 2
        smd = float(np.sqrt((pT - pC) @ np.linalg.pinv(S) @ (pT - pC)))
        rows.append({"Variable": var, "chi2": stat, "df": dof, "p": stats.chi2.sf(stat, dof), "SMD": smd})
    for var in cont_vars:
        ok = df[var].notna().to_numpy()
        d = df[ok]
        x = d[var].astype(float)
        X = pd.DataFrame({"Intercept": 1.0, var: x})
        fit = fit_logit(X, y[ok], w[ok], strata[ok])
        z = fit["params"].iloc[1] / fit["se"].iloc[1]
        m1, m0 = (np.average(x[y[ok] == k], weights=w[ok][y[ok] == k]) for k in (1, 0))
        v1, v0 = (np.average((x[y[ok] == k] - m) ** 2, weights=w[ok][y[ok] == k]) for k, m in ((1, m1), (0, m0)))
        rows.append({"Variable": var, "chi2": float(z ** 2), "df": 1, "p": float(stats.chi2.sf(z ** 2, 1)),
                     "SMD": float(abs(m1 - m0) / np.sqrt((v1 + v0) / 2))})
    return pd.DataFrame(rows)


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def level_distribution(df: pd.DataFrame, weighted: bool = True) -> pd.DataFrame:
    """% of each group in each antisemitism level, with 95% CIs."""
    rows = []
    w_all = df["weight"] if weighted else pd.Series(1.0, index=df.index)
    for g in ["Non-Muslim", "Muslim"]:
        d = df[df["group"] == g]
        w = w_all[d.index].to_numpy()
        for lev in df["as_level"].cat.categories:
            p, lo, hi = _wprop_ci((d["as_level"] == lev).to_numpy(float), w)
            rows.append({"group": g, "level": lev, "pct": 100 * p, "lo": 100 * lo, "hi": 100 * hi,
                         "n": int((d["as_level"] == lev).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Survey-weighted regression
# ---------------------------------------------------------------------------

def design_matrix(df: pd.DataFrame, covariates: list, include_muslim: bool = True) -> pd.DataFrame:
    """Intercept + Muslim indicator + treatment-coded dummies for each covariate."""
    parts = [pd.Series(1.0, index=df.index, name="Intercept")]
    if include_muslim:
        parts.append(df["muslim"].astype(float).rename("Muslim"))
    for name in covariates:
        _col, codes, ref = COVARIATES[name]
        cat = df[name]
        for lev in codes.values():
            if lev == ref:
                continue
            x = (cat == lev).astype(float)
            if x.sum() == 0:   # level not present in this subset
                continue
            parts.append(x.rename(f"{name}: {lev}"))
    return pd.concat(parts, axis=1)


def _stratified_meat(U: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Sum over strata of n_h/(n_h-1) * centred score cross-products.

    This is the Taylor-linearization variance used by e.g. R's survey::svyglm
    for a stratified design with one respondent per PSU.
    """
    k = U.shape[1]
    meat = np.zeros((k, k))
    for h in np.unique(strata):
        Uh = U[strata == h]
        nh = Uh.shape[0]
        if nh < 2:
            continue
        d = Uh - Uh.mean(axis=0)
        meat += nh / (nh - 1) * d.T @ d
    return meat


def fit_logit(X: pd.DataFrame, y, w, strata, max_iter: int = 100, tol: float = 1e-10,
              compute_se: bool = True) -> dict:
    """Weighted binary logistic regression (pseudo-ML) with linearized SEs."""
    Xa = X.to_numpy(float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    beta = np.zeros(Xa.shape[1])
    for it in range(max_iter):
        p = 1 / (1 + np.exp(-(Xa @ beta)))
        grad = Xa.T @ (w * (y - p))
        H = (Xa * (w * p * (1 - p))[:, None]).T @ Xa
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    if not compute_se:
        return {"params": pd.Series(beta, index=X.columns)}
    p = 1 / (1 + np.exp(-(Xa @ beta)))
    H = (Xa * (w * p * (1 - p))[:, None]).T @ Xa
    bread = np.linalg.inv(H)
    U = Xa * (w * (y - p))[:, None]
    V = bread @ _stratified_meat(U, np.asarray(strata)) @ bread
    se = np.sqrt(np.diag(V))
    return {"params": pd.Series(beta, index=X.columns), "se": pd.Series(se, index=X.columns),
            "cov": V, "converged": it < max_iter - 1, "n": len(y)}


def fit_mlogit(X: pd.DataFrame, ycode, w, strata, n_cat: int,
               max_iter: int = 200, tol: float = 1e-10) -> dict:
    """Weighted multinomial logistic regression, category 0 = reference.

    Returns params / se as DataFrames (rows = terms, columns = categories 1..K-1)
    with Taylor-linearized (sandwich) standard errors.
    """
    Xa = X.to_numpy(float)
    n, k = Xa.shape
    J = n_cat - 1
    ycode = np.asarray(ycode, int)
    Y = np.zeros((n, n_cat))
    Y[np.arange(n), ycode] = 1
    Y = Y[:, 1:]
    w = np.asarray(w, float)
    B = np.zeros((k, J))

    def probs(B):
        eta = np.column_stack([np.zeros(n), Xa @ B])
        eta -= eta.max(axis=1, keepdims=True)
        e = np.exp(eta)
        return (e / e.sum(axis=1, keepdims=True))[:, 1:]

    def hessian(P):
        H = np.zeros((k * J, k * J))
        for a in range(J):
            for b in range(J):
                c = P[:, a] * ((a == b) - P[:, b]) * w
                H[a * k:(a + 1) * k, b * k:(b + 1) * k] = (Xa * c[:, None]).T @ Xa
        return H

    for it in range(max_iter):
        P = probs(B)
        grad = (Xa.T @ ((Y - P) * w[:, None])).T.reshape(-1)   # stacked by category
        H = hessian(P)
        step = np.linalg.solve(H, grad)
        B = B + step.reshape(J, k).T
        if np.max(np.abs(step)) < tol:
            break
    P = probs(B)
    bread = np.linalg.inv(hessian(P))
    R = (Y - P) * w[:, None]                                    # n x J
    U = np.concatenate([Xa * R[:, [j]] for j in range(J)], axis=1)
    V = bread @ _stratified_meat(U, np.asarray(strata)) @ bread
    se = np.sqrt(np.diag(V)).reshape(J, k).T
    return {"params": pd.DataFrame(B, index=X.columns), "se": pd.DataFrame(se, index=X.columns),
            "cov": V, "converged": it < max_iter - 1, "n": n, "X": X, "P": P}


def or_table(params: pd.Series, se: pd.Series, z: float = 1.96) -> pd.DataFrame:
    """Odds ratios with 95% CIs and two-sided Wald p-values."""
    return pd.DataFrame({
        "OR": np.exp(params),
        "CI_low": np.exp(params - z * se),
        "CI_high": np.exp(params + z * se),
        "p": 2 * stats.norm.sf(np.abs(params / se)),
    })


# ---------------------------------------------------------------------------
# Model battery used in the report
# ---------------------------------------------------------------------------

# Three ways to compare Muslims with non-Muslims across levels:
#   "each_level"   : odds of being AT level k vs at any other level (one binary model per level,
#                    including the lowest level). This answers "what are the odds of being at
#                    level k for Muslims vs non-Muslims?"                       [main analysis]
#   "vs_reference" : odds of being at level k rather than at the lowest level (one multinomial model)
#   "at_or_above"  : odds of being at level k or higher (one binary model per threshold)
COMPARISONS = {
    "each_level": "At each level vs any other level",
    "vs_reference": "Each level vs the lowest level (multinomial)",
    "at_or_above": "At or above each level",
}


def _weights(df, weighted):
    return df["weight"].to_numpy() if weighted else np.ones(len(df))


def _binary_targets(df, comparison):
    """(label, 0/1 outcome) pairs for the binary-model comparisons."""
    levels = list(df["as_level"].cat.categories)
    code = df["as_level_code"]
    if comparison == "each_level":
        return [(lev, (code == j).astype(float)) for j, lev in enumerate(levels)]
    if comparison == "at_or_above":
        return [(f"{levels[j]} or higher", (code >= j).astype(float)) for j in range(1, len(levels))]
    raise ValueError(comparison)


def _all_term_ors(df, covariates, weighted, comparison) -> pd.DataFrame:
    """Every coefficient (as OR) for each outcome of the chosen comparison, long format."""
    X = design_matrix(df, covariates)
    w = _weights(df, weighted)
    rows = []
    if comparison == "vs_reference":
        fit = fit_mlogit(X, df["as_level_code"], w, df["stratum"], len(df["as_level"].cat.categories))
        for j, lev in enumerate(list(df["as_level"].cat.categories)[1:]):
            t = or_table(fit["params"][j], fit["se"][j])
            rows.append(t.assign(level=lev, term=t.index).reset_index(drop=True))
    else:
        for lev, y in _binary_targets(df, comparison):
            fit = fit_logit(X, y, w, df["stratum"])
            t = or_table(fit["params"], fit["se"])
            rows.append(t.assign(level=lev, term=t.index).reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def muslim_or(df, covariates, weighted=True, comparison="each_level") -> pd.DataFrame:
    """OR (Muslim vs non-Muslim) for each outcome of the chosen comparison."""
    t = _all_term_ors(df, covariates, weighted, comparison)
    return t[t["term"] == "Muslim"].drop(columns="term").reset_index(drop=True)[
        ["level", "OR", "CI_low", "CI_high", "p"]]


def covariate_or_table(df, covariates, weighted=True, comparison="each_level") -> pd.DataFrame:
    """All coefficients of the adjusted models, as ORs (long format)."""
    t = _all_term_ors(df, covariates, weighted, comparison)
    return t[t["term"] != "Intercept"].reset_index(drop=True)


def confounding_table(df, covariates, weighted=True, comparison="each_level") -> pd.DataFrame:
    """Muslim OR at each level when adjusting for nothing, each covariate alone,
    all covariates, and all covariates minus one."""
    specs = [("Unadjusted", [])]
    specs += [(f"+ {c} only", [c]) for c in covariates]
    specs += [("Fully adjusted", covariates)]
    specs += [(f"Full − {c}", [x for x in covariates if x != c]) for c in covariates]
    rows = []
    for name, cov in specs:
        t = muslim_or(df, cov, weighted, comparison)
        t["model"] = name
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def _fit_multinomial(df, covariates, weighted):
    X = design_matrix(df, covariates)
    K = len(df["as_level"].cat.categories)
    return fit_mlogit(X, df["as_level_code"], _weights(df, weighted), df["stratum"], K)


def standardized_distribution(df, covariates, weighted=True) -> pd.DataFrame:
    """Model-adjusted % in each level for Muslims and non-Muslims, standardized to
    the covariate distribution of the whole (weighted) analysis sample."""
    fit = _fit_multinomial(df, covariates, weighted)
    X = fit["X"].copy()
    B = fit["params"].to_numpy()
    w = df["weight"].to_numpy() if weighted else np.ones(len(df))
    levels = list(df["as_level"].cat.categories)
    out = {}
    for g, val in [("Non-Muslim", 0.0), ("Muslim", 1.0)]:
        Xg = X.copy()
        Xg["Muslim"] = val
        eta = np.column_stack([np.zeros(len(Xg)), Xg.to_numpy() @ B])
        e = np.exp(eta - eta.max(axis=1, keepdims=True))
        P = e / e.sum(axis=1, keepdims=True)
        out[g] = 100 * (P * w[:, None]).sum(axis=0) / w.sum()
    return pd.DataFrame(out, index=levels)


def bootstrap_standardized(df, covariates, weighted=True, n_boot=200, seed=2017) -> pd.DataFrame:
    """Standardized distribution with percentile bootstrap 95% CIs
    (respondents resampled with replacement within original sample strata)."""
    est = standardized_distribution(df, covariates, weighted)
    if n_boot <= 0:
        return est.stack().rename("pct").reset_index().rename(
            columns={"level_0": "level", "level_1": "group"}).assign(lo=np.nan, hi=np.nan)
    rng = np.random.default_rng(seed)
    idx_by_stratum = [np.flatnonzero(df["stratum"].to_numpy() == h) for h in df["stratum"].unique()]
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_stratum])
        d = df.iloc[idx].reset_index(drop=True)
        try:
            draws.append(standardized_distribution(d, covariates, weighted).to_numpy())
        except np.linalg.LinAlgError:
            continue
    draws = np.array(draws)
    lo = np.percentile(draws, 2.5, axis=0)
    hi = np.percentile(draws, 97.5, axis=0)
    rows = []
    for i, lev in enumerate(est.index):
        for j, g in enumerate(est.columns):
            rows.append({"level": lev, "group": g, "pct": est.iloc[i, j], "lo": lo[i, j], "hi": hi[i, j]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Risk (prevalence) scale: adjusted percentages, prevalence ratios, differences
# ---------------------------------------------------------------------------

def _standardized_risks(df, covariates, weighted, comparison):
    """For each level: weighted mean predicted probability with everyone set to Muslim (r1)
    and to non-Muslim (r0), from the per-level logistic models (marginal standardization).
    With no covariates this equals the observed weighted proportions."""
    X = design_matrix(df, covariates)
    Xa = X.to_numpy(float)
    m = X.columns.get_loc("Muslim")
    X1, X0 = Xa.copy(), Xa.copy()
    X1[:, m], X0[:, m] = 1.0, 0.0
    w = _weights(df, weighted)
    out = []
    for lev, y in _binary_targets(df, comparison):
        b = fit_logit(X, y, w, df["stratum"], compute_se=False)["params"].to_numpy()
        r1 = np.sum(w / (1 + np.exp(-(X1 @ b)))) / w.sum()
        r0 = np.sum(w / (1 + np.exp(-(X0 @ b)))) / w.sum()
        out.append((lev, r1, r0))
    return out


def risk_table(df, covariates, weighted=True, comparison="each_level", n_boot=300, seed=2017) -> pd.DataFrame:
    """Adjusted % at each level for Muslims and non-Muslims, prevalence ratio (RR) and
    difference in percentage points (RD), with percentile bootstrap 95% CIs
    (respondents resampled with replacement within the two original samples).
    comparison: 'each_level' (at level k) or 'at_or_above' (at level k or higher)."""
    if comparison == "vs_reference":
        comparison = "each_level"
    est = _standardized_risks(df, covariates, weighted, comparison)
    levs = [e[0] for e in est]
    E = np.array([[e[1], e[2]] for e in est])
    rows = {"level": levs, "pct_muslim": 100 * E[:, 0], "pct_nonmuslim": 100 * E[:, 1],
            "RR": E[:, 0] / E[:, 1], "RD": 100 * (E[:, 0] - E[:, 1])}
    out = pd.DataFrame(rows)
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        strata = df["stratum"].to_numpy()
        idx_by = [np.flatnonzero(strata == h) for h in np.unique(strata)]
        B = []
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by])
            try:
                r = _standardized_risks(df.iloc[idx].reset_index(drop=True), covariates, weighted, comparison)
            except np.linalg.LinAlgError:
                continue
            B.append([[x[1], x[2]] for x in r])
        B = np.array(B)  # boot x level x 2
        q = lambda a: (np.percentile(a, 2.5, axis=0), np.percentile(a, 97.5, axis=0))
        out["pct_muslim_lo"], out["pct_muslim_hi"] = [100 * v for v in q(B[:, :, 0])]
        out["pct_nonmuslim_lo"], out["pct_nonmuslim_hi"] = [100 * v for v in q(B[:, :, 1])]
        out["RR_lo"], out["RR_hi"] = q(B[:, :, 0] / B[:, :, 1])
        out["RD_lo"], out["RD_hi"] = [100 * v for v in q(B[:, :, 0] - B[:, :, 1])]
    return out


def _covariate_risks(df, covariates, weighted, comparison):
    """For each outcome and each term: standardized risk with the term's covariate set to that
    level (r1) and to its reference level (r0), all else as observed. Returns {(level, term): (r1, r0)}."""
    X = design_matrix(df, covariates)
    Xa = X.to_numpy(float)
    cols = list(X.columns)
    groups = {"Muslim": ["Muslim"]}
    for c in covariates:
        groups[c] = [k for k in cols if k.startswith(c + ": ")]
    w = _weights(df, weighted)
    out = {}
    for lev, y in _binary_targets(df, comparison):
        b = fit_logit(X, y, w, df["stratum"], compute_se=False)["params"].to_numpy()
        for g, gcols in groups.items():
            idx = [cols.index(k) for k in gcols]
            X0 = Xa.copy()
            X0[:, idx] = 0.0
            r0 = np.sum(w / (1 + np.exp(-(X0 @ b)))) / w.sum()
            for k, term in zip(idx, gcols):
                X1 = X0.copy()
                X1[:, k] = 1.0
                r1 = np.sum(w / (1 + np.exp(-(X1 @ b)))) / w.sum()
                out[(lev, term)] = (r1, r0)
    return out


def covariate_rr_table(df, covariates, weighted=True, comparison="each_level", n_boot=300, seed=2017) -> pd.DataFrame:
    """Adjusted prevalence ratio for every term (Muslim and each covariate level vs its reference),
    for each level, by marginal standardization from the per-level logistic models.
    95% CIs: percentile bootstrap within the two original samples."""
    if comparison == "vs_reference":
        comparison = "each_level"
    est = _covariate_risks(df, covariates, weighted, comparison)
    keys = list(est)
    out = pd.DataFrame({"level": [k[0] for k in keys], "term": [k[1] for k in keys],
                        "RR": [est[k][0] / est[k][1] for k in keys],
                        "pct_level": [100 * est[k][0] for k in keys],
                        "pct_reference": [100 * est[k][1] for k in keys]})
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        strata = df["stratum"].to_numpy()
        idx_by = [np.flatnonzero(strata == h) for h in np.unique(strata)]
        B = np.full((n_boot, len(keys)), np.nan)
        for i in range(n_boot):
            idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by])
            try:
                r = _covariate_risks(df.iloc[idx].reset_index(drop=True), covariates, weighted, comparison)
            except np.linalg.LinAlgError:
                continue
            B[i] = [r[k][0] / r[k][1] if k in r else np.nan for k in keys]
        out["RR_lo"] = np.nanpercentile(B, 2.5, axis=0)
        out["RR_hi"] = np.nanpercentile(B, 97.5, axis=0)
    return out


def risk_confounding_table(df, covariates, weighted=True, comparison="each_level", n_boot=200) -> pd.DataFrame:
    """Prevalence ratios under each adjustment set (none, each covariate alone, all, all minus one)."""
    specs = [("Unadjusted", [])]
    specs += [(f"+ {c} only", [c]) for c in covariates]
    specs += [("Fully adjusted", covariates)]
    specs += [(f"Full − {c}", [x for x in covariates if x != c]) for c in covariates]
    rows = []
    for name, cov in specs:
        t = risk_table(df, cov, weighted, comparison, n_boot=n_boot)
        t["model"] = name
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def as_plot_frame(t: pd.DataFrame, measure: str = "RR") -> pd.DataFrame:
    """Rename RR/RD columns to the generic OR/CI_low/CI_high names the plotting code uses."""
    return t.rename(columns={measure: "OR", f"{measure}_lo": "CI_low", f"{measure}_hi": "CI_high"})


def run_models(df, covariates=MAIN_COVARIATES, weighted=True) -> dict:
    """Muslim ORs for every comparison, unadjusted and adjusted.
    Keys: '<comparison>_<unadjusted|adjusted>'."""
    res = {}
    for comp in COMPARISONS:
        for label, cov in [("unadjusted", []), ("adjusted", covariates)]:
            res[f"{comp}_{label}"] = muslim_or(df, cov, weighted, comp)
    return res
