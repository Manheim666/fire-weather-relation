"""Descriptive split of the single test run (run only AFTER the test run, reads its saved predictions).

Needs wildfire_updated/results/test_preds.parquet (saved by section 16 of the notebook). Nothing is fitted or
changed. Same 7-day all-city blocks, 2,000 draws, seed 42 as the pre-set rule. Exploratory: the decision rule
uses only results/test_c_vs_d.csv. Run: uv run --with pandas --with pyarrow --with scikit-learn --with matplotlib python extra/test_extra.py
"""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.spines.top": False, "axes.spines.right": False})  # same look as report_figures.py
from sklearn.metrics import average_precision_score as AP

PIPE = pathlib.Path(__file__).resolve().parent.parent   # repository root
OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
SEED, N_BOOT, BLOCK_DAYS, DELTA = 42, 2000, 7, 0.02

t = pd.read_parquet(PIPE / "results/test_preds.parquet").sort_values(["City", "date"]).reset_index(drop=True)
assert t.date.min() >= pd.Timestamp("2023-01-01")
y, pc, pd_ = t.y.values, t.cat_C.values, t.cat_D.values
blocks = ((t.date - pd.Timestamp("2023-01-01")).dt.days // BLOCK_DAYS).values

def boot(m):
    r = np.random.default_rng(SEED)
    sub = np.where(m)[0]; b = blocks[sub]; ub = np.unique(b); ix = {k: sub[b == k] for k in ub}
    d = np.array([AP(y[s], pc[s]) - AP(y[s], pd_[s]) for s in
                  (np.concatenate([ix[k] for k in r.choice(ub, len(ub))]) for _ in range(N_BOOT))])
    return d

res = {}
allm = np.ones(len(t), bool)
d_all = boot(allm)
res["all"] = dict(D=AP(y, pd_), C=AP(y, pc), ci=np.percentile(d_all, [2.5, 97.5]).tolist(),
                  share_above_delta=float((d_all > DELTA).mean()), fire_days=int(y.sum()))
season = t.date.dt.month.isin([6, 7, 8, 9]).values
for name, m in (("jun_sep", season), ("oct_may", ~season)):
    d = boot(m)
    res[name] = dict(fire_days=int(y[m].sum()), D=AP(y[m], pd_[m]), C=AP(y[m], pc[m]),
                     ci=np.percentile(d, [2.5, 97.5]).tolist(), share_above_delta=float((d > DELTA).mean()))
for yr in sorted(t.date.dt.year.unique()):
    m = (t.date.dt.year == yr).values
    res[str(yr)] = dict(fire_days=int(y[m].sum()), D=AP(y[m], pd_[m]), C=AP(y[m], pc[m]))

fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.hist(d_all, bins=50, color="#4c72b0", alpha=0.85)
for q in res["all"]["ci"]:
    ax.axvline(q, ls="--", color="k", lw=1)
ax.axvline(DELTA, color="#c44e52", lw=2, label="δ = 0.02")
ax.axvline(0, color="grey", lw=1)
ax.set_xlabel("Δ = PR-AUC(C) − PR-AUC(D), test 2023 to July 2026")
ax.set_ylabel("bootstrap draws"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "test_delta_bootstrap.png", dpi=200); plt.close(fig)

json.dump(res, open(OUT / "test_extra.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
