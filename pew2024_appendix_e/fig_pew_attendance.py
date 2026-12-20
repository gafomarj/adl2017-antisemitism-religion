"""Does attending religious services go with support for Hamas / the Oct. 7 attack among US Muslims? (Pew 2024)

Data: Pew ATP Wave 143 (Feb 2024), PEW_FILE below; Muslims (F_RELIG), n = 413 who answered
attendance (F_ATTENDPER, 1 = more than weekly ... 6 = never).
Outcomes, as on the Pew subgroup slides (not sure / refused stay in the base):
  favorable to Hamas        ME_SPPRT_c very / somewhat favorable
  Oct. 7 attack acceptable  HMSACC completely / somewhat acceptable
Figure: weighted % at each of the 6 attendance levels (95% CI from Kish effective n) with the fitted weighted trend curve; non-Muslims in gray.
Tests: weighted logistic regression (WEIGHT_W143 scaled to mean 1, HC1 SEs) of each outcome on attendance as a
6-step trend (more often = higher). Adjusted model adds age, gender, education, race, nativity, income, party and
how closely the respondent follows war news (listwise, n = 393). Pew's weights are very uneven among Muslims (Kish
effective n = 136 of 413), so the unweighted trend is shown too. Sensitivity runs (dropping not sure / refused,
unweighted ordinal logits on the 4-point items) are printed and saved in the table.
"""
import os, sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
import pyreadstat, statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel

# Pew ATP Wave 143 SPSS file (free download with registration: https://www.pewresearch.org/dataset/american-trends-panel-wave-143/)
PEW_FILE = pathlib.Path(os.environ.get("PEW_W143_SAV", pathlib.Path(__file__).resolve().parent / "ATP W143.sav"))
x, meta = pyreadstat.read_sav(str(PEW_FILE))
x = x[x.WEIGHT_W143 > 0]
m = x[(x.F_RELIG.map(meta.variable_value_labels["F_RELIG"]) == "Muslim") & (x.F_ATTENDPER < 99)].copy()
m["w"] = m.WEIGHT_W143 / m.WEIGHT_W143.mean()
m["att"] = pd.cut(m.F_ATTENDPER, [0, 2, 4, 6], labels=["wkly", "moyr", "rare"]).astype(str)
m["attlin"] = 7 - m.F_ATTENDPER
m["hamas"] = m.ME_SPPRT_c_W143.isin([1, 2]).astype(int)
m["oct7"] = m.HMSACC_W143.isin([1, 2]).astype(int)
m["age"] = m.F_AGECAT.map({1: "18-29", 2: "30-49", 3: "50-64", 4: "65+"})
m["male"] = m.F_GENDER.map({1: 1, 2: 0})
m["ed"] = m.F_EDUCCAT.map({1: "coll", 2: "some", 3: "hs"})
m["race"] = m.F_RACETHNMOD.map({1: "white", 2: "black", 3: "other", 4: "other", 5: "asian"})
m["nat"] = m.F_YEARSINUS_RECODE.map({1: "usborn", 2: "imm20", 3: "imm20", 4: "imm21"})
m["inc"] = m.F_INC_TIER2.map({1: "low", 2: "mid", 3: "high"}).fillna("ref")
m["party"] = m.F_PARTYSUM_FINAL.map({1: "rep", 2: "dem", 9: "none"})
m["news"] = m.FOL_TOPICS_b_W143.map({1: "very", 2: "very", 3: "some", 4: "not", 5: "not"})
CTRL = ["age", "male", "ed", "race", "nat", "inc", "party", "news"]
ADJ = ("+C(age)+male+C(ed, Treatment('coll'))+C(race, Treatment('white'))+C(nat, Treatment('usborn'))"
       "+C(inc, Treatment('mid'))+C(party, Treatment('dem'))+C(news, Treatment('some'))")
mc = m.dropna(subset=CTRL)

OUTCOMES = [("hamas", "ME_SPPRT_c_W143", [99], "Favorable to Hamas"),
            ("oct7", "HMSACC_W143", [98, 99], "Hamas' Oct. 7 attack was acceptable")]
GROUPS = [("wkly", "Weekly\nor more"), ("moyr", "Monthly /\nyearly"), ("rare", "Seldom /\nnever")]


def trend(o, d, extra="", weighted=True):
    f = f"{o} ~ attlin{extra}"
    r = (smf.glm(f, d, family=sm.families.Binomial(), var_weights=d.w).fit(cov_type="HC1") if weighted
         else smf.logit(f, d).fit(disp=0))
    lo, hi = np.exp(r.conf_int().loc["attlin"])
    return dict(OR=np.exp(r.params.attlin), lo=lo, hi=hi, p=r.pvalues.attlin, n=int(r.nobs))


def fmt_p(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".")


rows, tests = [], []
for o, item, dk, label in OUTCOMES:
    for g, glab in GROUPS:
        d = m[m.att == g]
        p = np.average(d[o], weights=d.w); neff = d.w.sum() ** 2 / (d.w ** 2).sum()
        se = np.sqrt(p * (1 - p) / neff)
        rows.append(dict(outcome=o, group=g, n=len(d), pct=100 * p, lo=100 * max(p - 1.96 * se, 0), hi=100 * (p + 1.96 * se)))
    sub = m[~m[item].isin(dk)]; subc = mc[~mc[item].isin(dk)]
    for model, r in [("weighted, unadjusted", trend(o, m)), ("weighted, adjusted", trend(o, mc, ADJ)),
                     ("unweighted, unadjusted", trend(o, m, weighted=False)),
                     ("weighted, unadjusted, excl. not sure/refused", trend(o, sub)),
                     ("weighted, adjusted, excl. not sure/refused", trend(o, subc, ADJ))]:
        tests.append(dict(outcome=o, model=model, **r))
    # unweighted ordinal logit on the 4-point item (OrderedModel takes no weights)
    dd = mc[mc[item].isin([1, 2, 3, 4])].copy()
    X = pd.get_dummies(dd[["attlin"] + CTRL], drop_first=True).astype(float)
    r = OrderedModel(5 - dd[item], X, distr="logit").fit(method="bfgs", disp=0, maxiter=4000)
    tests.append(dict(outcome=o, model="unweighted ordinal (4-pt), adjusted", OR=np.exp(r.params.attlin),
                      lo=np.exp(r.conf_int().loc["attlin", 0]), hi=np.exp(r.conf_int().loc["attlin", 1]),
                      p=r.pvalues.attlin, n=len(dd)))
R, T = pd.DataFrame(rows), pd.DataFrame(tests)
save_table(R, "pew_attendance_pct"); save_table(T, "pew_attendance_tests")
print(R.round(1).to_string(index=False)); print(T.round(3).to_string(index=False))
print("Kish effective n, all Muslims:", round(m.w.sum() ** 2 / (m.w ** 2).sum()))

# ---- Figure: 6-level trend, Muslims (points + fitted logistic curve) with non-Muslims in gray ----
LEVELS = [(6, "Never"), (5, "Seldom"), (4, "Few times\na year"), (3, "1–2 times\na month"), (2, "Once a\nweek"),
          (1, "More than\nweekly")]
nm = x[(x.F_RELIG.map(meta.variable_value_labels["F_RELIG"]) != "Muslim") & (x.F_ATTENDPER < 99)].copy()
nm["w"] = nm.WEIGHT_W143 / nm.WEIGHT_W143.mean(); nm["attlin"] = 7 - nm.F_ATTENDPER
nm["hamas"] = nm.ME_SPPRT_c_W143.isin([1, 2]).astype(int); nm["oct7"] = nm.HMSACC_W143.isin([1, 2]).astype(int)


def wpct(d, o):
    p = np.average(d[o], weights=d.w); neff = d.w.sum() ** 2 / (d.w ** 2).sum()
    se = np.sqrt(p * (1 - p) / neff)
    return 100 * p, 100 * max(p - 1.96 * se, 0), 100 * min(p + 1.96 * se, 1)


lv = []
for o, *_ in OUTCOMES:
    for code, lab in LEVELS:
        for samp, d in [("Muslims", m), ("Non-Muslims", nm)]:
            dd = d[d.F_ATTENDPER == code]; pc, lo, hi = wpct(dd, o)
            lv.append(dict(outcome=o, sample=samp, level=7 - code, label=lab.replace("\n", " "), n=len(dd), pct=pc, lo=lo, hi=hi))
LV = pd.DataFrame(lv); save_table(LV, "pew_attendance_levels")

# does the attendance trend differ between Muslims and non-Muslims? (weighted, crude)
both = pd.concat([m.assign(mus=1), nm.assign(mus=0)])
INTER = {}
for o, *_ in OUTCOMES:
    r = smf.glm(f"{o} ~ attlin * mus", both, family=sm.families.Binomial(), var_weights=both.w).fit(cov_type="HC1")
    INTER[o] = r.pvalues["attlin:mus"]
    rn = smf.glm(f"{o} ~ attlin", nm, family=sm.families.Binomial(), var_weights=nm.w).fit(cov_type="HC1")
    tests.append(dict(outcome=o, model="non-Muslims, weighted, unadjusted", OR=np.exp(rn.params.attlin),
                      lo=np.exp(rn.conf_int().loc["attlin", 0]), hi=np.exp(rn.conf_int().loc["attlin", 1]),
                      p=rn.pvalues.attlin, n=int(rn.nobs)))
    tests.append(dict(outcome=o, model="Muslim x attendance trend interaction, weighted", OR=np.exp(r.params["attlin:mus"]),
                      lo=np.exp(r.conf_int().loc["attlin:mus", 0]), hi=np.exp(r.conf_int().loc["attlin:mus", 1]),
                      p=r.pvalues["attlin:mus"], n=int(r.nobs)))
T = pd.DataFrame(tests); save_table(T, "pew_attendance_tests")
print(LV.round(1).to_string(index=False)); print({k: round(v, 4) for k, v in INTER.items()})

fig, axs = plt.subplots(1, 2, figsize=(18, 8.2), gridspec_kw={"wspace": 0.12}, sharey=True)
xs = np.arange(1, 7); grid_x = np.linspace(1, 6, 100)
nmax = LV[LV["sample"] == "Muslims"].n.max()
for ax, (o, item, dk, label) in zip(axs, OUTCOMES):
    # fitted curve + 95% band (weighted, unadjusted trend model, robust SEs)
    r = smf.glm(f"{o} ~ attlin", m, family=sm.families.Binomial(), var_weights=m.w).fit(cov_type="HC1")
    X = np.column_stack([np.ones_like(grid_x), grid_x]); eta = X @ r.params.values
    se = np.sqrt(np.einsum("ij,jk,ik->i", X, r.cov_params().values, X))
    inv = lambda z: 100 / (1 + np.exp(-z))
    ax.fill_between(grid_x, inv(eta - 1.96 * se), inv(eta + 1.96 * se), color=ORANGE, alpha=0.13, lw=0, zorder=1)
    ax.plot(grid_x, inv(eta), color=ORANGE, lw=2.2, zorder=2)
    mu = LV[(LV.outcome == o) & (LV["sample"] == "Muslims")].sort_values("level")
    nn = LV[(LV.outcome == o) & (LV["sample"] == "Non-Muslims")].sort_values("level")
    rn = smf.glm(f"{o} ~ attlin", nm, family=sm.families.Binomial(), var_weights=nm.w).fit(cov_type="HC1")
    etn = X @ rn.params.values; sen = np.sqrt(np.einsum("ij,jk,ik->i", X, rn.cov_params().values, X))
    ax.fill_between(grid_x, inv(etn - 1.96 * sen), inv(etn + 1.96 * sen), color=GRAY, alpha=0.22, lw=0, zorder=1)
    ax.plot(grid_x, inv(etn), color="#8f8e88", lw=1.6, ls=(0, (4, 3)), zorder=2)
    ax.errorbar(nn.level, nn.pct, yerr=[nn.pct - nn.lo, nn.hi - nn.pct], fmt="none", ecolor=GRAY, elinewidth=1,
                capsize=0, zorder=2)
    ax.scatter(nn.level, nn.pct, s=30, color=GRAY, edgecolor="white", linewidth=1, zorder=3)
    ax.errorbar(mu.level, mu.pct, yerr=[mu.pct - mu.lo, mu.hi - mu.pct], fmt="none", ecolor=ORANGE, alpha=0.45,
                elinewidth=1.4, capsize=0, zorder=3)
    ax.scatter(mu.level, mu.pct, s=60 + 260 * mu.n / nmax, color=ORANGE, edgecolor="white", linewidth=2, zorder=4)
    for _, row in mu.iterrows():
        ax.text(row.level + 0.13, row.pct, f"{row.pct:.0f}%", ha="left", va="center", fontsize=13, color=INK, zorder=5)
    ax.text(6.25, inv(etn[-1]), "Non-\nMuslims", ha="left", va="center", fontsize=12, color=INK2)
    ax.text(6.25, inv(eta[-1]) + (9 if mu.pct.iloc[-1] < inv(eta[-1]) else -9), "Muslims\n(fitted)", ha="left", va="center", fontsize=12, color=INK2)
    ax.set_xticks(xs); ax.set_xticklabels([f"{l}\nn = {k}" for (_, l), k in zip(LEVELS, mu.n)], fontsize=12)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_xlim(0.6, 6.95); ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 71, 10)); ax.set_yticklabels([f"{v}%" for v in range(0, 71, 10)])
    grid(ax, "y"); ax.set_title(label, fontsize=18, fontweight="bold", loc="left", pad=14)
    t = T[T.outcome == o].set_index("model")
    lines = [("Muslims, odds per step up in attendance:", None)]
    for key, lab in [("weighted, unadjusted", "Weighted"), ("weighted, adjusted", "With controls"),
                     ("unweighted, unadjusted", "Unweighted")]:
        q = t.loc[key]; lines.append((f"{lab}: × {q.OR:.2f}, {fmt_p(q.p)}", q.p < .05))
    q = t.loc["non-Muslims, weighted, unadjusted"]
    lines.append((f"Non-Muslims: × {q.OR:.2f}, {fmt_p(q.p)}", q.p < .05))
    lines.append((f"Trend differs from non-Muslims: {fmt_p(INTER[o])}", INTER[o] < .05))
    y = 99
    for txt, sig in lines:
        ax.text(0.75, y, txt + (" ●" if sig else " ○" if sig is not None else ""), ha="left", va="top", fontsize=13,
                color=INK if sig else (INK2 if sig is None else "#9a9993"))
        y -= 5.2
axs[0].set_xlabel(""); fig.text(0.5, -0.01, "Attends religious services  →  more often", ha="center", fontsize=13, color=INK2)
note = fig.text(0.125, -0.06,
         "Pew ATP Wave 143 (Feb 2024). US Muslims n = 413 (orange; dot size = n, lines = 95% CI from Kish effective n); non-Muslims n = 12,223 (gray, dashed trend). "
         "Weighted %; not sure / refused counted as no.\nCurve = weighted logistic regression of the outcome on the 6-point "
         "attendance scale, robust SEs, shaded 95% band. ● = p < .05, ○ = not significant. Controls: age, gender, education, race, nativity, income, party,\n"
         "following war news (n = 393). Pew's weights are very uneven among Muslims (effective n ≈ 136), which widens weighted intervals.",
         fontsize=11, color=INK2, va="top")
fig.savefig(FIG_DIR / "pew_attendance_hamas_oct7.png", bbox_inches="tight")
# paper version: no slide footnote (the caption carries it)
note.remove()
fig.savefig(FIG_DIR / "pew_attendance_hamas_oct7_paper.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print("wrote both attendance figures")
