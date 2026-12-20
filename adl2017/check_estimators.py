"""
Check the hand-written survey estimators in adl_core.py against statsmodels.

    ../.venv/bin/python check_estimators.py

1. Binary logistic point estimates (weighted) == statsmodels GLM with freq_weights.
2. Multinomial point estimates (unweighted) == statsmodels MNLogit.
3. Sandwich SEs with one stratum == statsmodels HC0 * sqrt(n / (n - 1)).
4. Unadjusted standardized percentages == observed weighted percentages.
"""
import warnings
from pathlib import Path

import numpy as np
import statsmodels.api as sm

import adl_core as A

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
df = A.build_analysis_frame(A.load_raw(str(ROOT / "ADL 2017 Combined File selected data PLAY.xlsx")))
X = A.design_matrix(df, A.MAIN_COVARIATES)
y = (df["as_level_code"] == 3).astype(float)

f = A.fit_logit(X, y, df["weight"], df["stratum"])
g = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=df["weight"]).fit()
d1 = np.abs(f["params"] - g.params).max()

m = A.fit_mlogit(X, df["as_level_code"], np.ones(len(df)), df["stratum"], 5)
s = sm.MNLogit(df["as_level_code"], X).fit(disp=0, method="newton", maxiter=200)
d2 = np.abs(m["params"].values - s.params.values).max()

n = len(df)
f1 = A.fit_logit(X, y, np.ones(n), np.zeros(n))
h = sm.Logit(y, X).fit(disp=0, cov_type="HC0")
d3 = np.abs(f1["se"].values / (np.asarray(h.bse) * np.sqrt(n / (n - 1))) - 1).max()

r = A.risk_table(df, [], True, "each_level", n_boot=0).set_index("level")
obs = A.level_distribution(df, True).set_index(["group", "level"])
d4 = max(abs(r.loc[l, "pct_muslim"] - obs.loc[("Muslim", l), "pct"]) for l in r.index)

for name, d, tol in [("logit vs GLM (weighted)", d1, 1e-8), ("multinomial vs MNLogit", d2, 1e-8),
                     ("sandwich SE vs HC0", d3, 1e-6), ("unadjusted % vs observed %", d4, 1e-6)]:
    print(f"{'PASS' if d < tol else 'FAIL'}  {name}: max difference {d:.2e}")
