"""Extra validation numbers and figures for the report, from the saved pipeline outputs.

Reads validation predictions (results/val_preds.parquet, 2021-2022) and labels. From the test years it only counts fire days (labels), and scores no model on them.
Run: uv run --with pandas --with pyarrow --with scikit-learn --with matplotlib python extra/val_extra.py
"""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as AP

PIPE = pathlib.Path(__file__).resolve().parent.parent   # repository root
OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
SEED, N_BOOT, BLOCK_DAYS, DELTA = 42, 2000, 7, 0.02   # same as the notebook

v = pd.read_parquet(PIPE / "results/val_preds.parquet")
assert v.date.min() >= pd.Timestamp("2021-01-01") and v.date.max() <= pd.Timestamp("2022-12-31")   # validation only
f = pd.read_parquet(PIPE / "data/processed/features.parquet", columns=["City", "date", "y"])
res = {}

# 1. reproduce the main interval: 7-day blocks, all cities of a day together, seed 42 (block order as in the notebook)
v = v.sort_values(["City", "date"]).reset_index(drop=True)
blocks = ((v.date - pd.Timestamp("2021-01-01")).dt.days // BLOCK_DAYS).values
rng = np.random.default_rng(SEED)
ub = np.unique(blocks)
idx = {b: np.where(blocks == b)[0] for b in ub}
y, pc, pd_ = v.y.values, v.cat_C.values, v.cat_D.values
deltas = []
for _ in range(N_BOOT):
    s = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
    deltas.append(AP(y[s], pc[s]) - AP(y[s], pd_[s]))
deltas = np.array(deltas)
res["delta_point"] = AP(y, pc) - AP(y, pd_)
res["delta_ci"] = np.percentile(deltas, [2.5, 97.5]).tolist()
res["share_above_0"] = float((deltas > 0).mean())
res["share_above_delta"] = float((deltas > DELTA).mean())

fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.hist(deltas, bins=50, color="#4c72b0", alpha=0.85)
for q in res["delta_ci"]:
    ax.axvline(q, ls="--", color="k", lw=1)
ax.axvline(DELTA, color="#c44e52", lw=2, label="δ = 0.02")
ax.axvline(0, color="grey", lw=1)
ax.set_xlabel("Δ = PR-AUC(C) − PR-AUC(D), validation 2021 to 2022")
ax.set_ylabel("bootstrap draws")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "val_delta_bootstrap.png", dpi=200); plt.close(fig)

# 2. counts
tr = f[(f.date >= "2013-01-01") & (f.date <= "2019-12-31")]
res["fire_days_train"] = int(tr.y.sum()); res["rows_train"] = len(tr)
res["fire_days_val"] = int(v.y.sum()); res["rows_val"] = len(v)
mon = tr[tr.y == 1].date.dt.month
res["train_share_jul_aug"] = float(mon.isin([7, 8]).mean())
res["train_share_jun_sep"] = float(mon.isin([6, 7, 8, 9]).mean())

# 3. autocorrelation of the daily label, train years, mean over cities (as the notebook's figure)
ac = {k: float(tr.sort_values("date").groupby("City").y.apply(lambda s: s.autocorr(k)).mean()) for k in (1, 7, 30)}
res["autocorr"] = ac

# 4. fire season (June to September) against the rest of the year
season = v.date.dt.month.isin([6, 7, 8, 9])
res["season"] = {}
for name, m in (("jun_sep", season), ("oct_may", ~season)):
    res["season"][name] = dict(fire_days=int(v.y[m].sum()), share=float(v.y[m].mean()),
                               D=AP(v.y[m], v.cat_D[m]), C=AP(v.y[m], v.cat_C[m]),
                               pers=AP(v.y[m], v.persistence[m]))

# 5. per city
rows = []
for c, g in v.groupby("City"):
    rows.append(dict(City=c, fire_days=int(g.y.sum()), share=g.y.mean(), pers=AP(g.y, g.persistence),
                     D=AP(g.y, g.cat_D), C=AP(g.y, g.cat_C)))
pc_ = pd.DataFrame(rows)
pc_["gain"] = pc_.C - pc_.D
pc_ = pc_.sort_values("gain", ascending=False)
pc_.to_csv(OUT / "val_per_city.csv", index=False)
res["cities_gain_pos"] = int((pc_.gain > 0).sum())
res["gain_median"] = float(pc_.gain.median())
res["corr_gain_share"] = float(np.corrcoef(pc_.gain, pc_.share)[0, 1])

fig, ax = plt.subplots(figsize=(6.5, 3.6))
o = pc_.sort_values("gain")
ax.barh(o.City, o.gain, color=np.where(o.gain > 0, "#c44e52", "#8c8c8c"))
for i, (g, n) in enumerate(zip(o.gain, o.fire_days)):
    ax.text(g + (0.004 if g >= 0 else -0.004), i, f"{n}", va="center", ha="left" if g >= 0 else "right", fontsize=7)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("PR-AUC gain C − D per city, validation (number = fire days)")
ax.tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(OUT / "val_gain_per_city.png", dpi=200); plt.close(fig)

# 6. timeline of the split
fig, ax = plt.subplots(figsize=(6.5, 1.5))
spans = [("2012\nwarm-up", "2012-01-20", "2012-12-31", "#cccccc"), ("train", "2013-01-01", "2019-12-31", "#4c72b0"),
         ("2020\nout", "2020-01-01", "2020-12-31", "#eeeeee"), ("validation", "2021-01-01", "2022-12-31", "#dd8452"),
         ("test (locked)", "2023-01-01", "2026-07-31", "#55a868")]
for name, a, b, col in spans:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    ax.barh(0, (b - a).days, left=a, color=col, edgecolor="k", lw=0.5)
    ax.text(a + (b - a) / 2, 0, name, ha="center", va="center", fontsize=8 if (b - a).days > 700 else 6.5)
ax.axvspan(pd.Timestamp("2018-01-01"), pd.Timestamp("2019-12-31"), ymin=0.82, ymax=1, color="k", alpha=0.35)
ax.text(pd.Timestamp("2019-01-01"), 0.47, "tuning: judged on 2018-2019", ha="center", fontsize=7)
ax.set_yticks([]); ax.set_ylim(-0.5, 0.6)
for s in ("left", "right", "top"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "split_timeline.png", dpi=200); plt.close(fig)

# 7. 95 % ranges of C - D within parts of the validation years (same 7-day blocks, blocks drawn inside the part)
def sub_ci(m):
    r = np.random.default_rng(SEED)
    sub = np.where(m)[0]
    b = blocks[sub]
    ubs = np.unique(b)
    ix = {k: sub[b == k] for k in ubs}
    d = [AP(y[s], pc[s]) - AP(y[s], pd_[s]) for s in (np.concatenate([ix[k] for k in r.choice(ubs, len(ubs))]) for _ in range(N_BOOT))]
    return [float(x) for x in np.percentile(d, [2.5, 97.5])] + [float(np.mean(np.array(d) > DELTA))]
res["ci_parts"] = {"jun_sep": sub_ci(season.values), "oct_may": sub_ci(~season.values),
                   "2021": sub_ci((v.date.dt.year == 2021).values), "2022": sub_ci((v.date.dt.year == 2022).values)}

# 8. number of fire days in the test period: label count only, no model is scored (the share 0.0444 is already printed by the notebook)
te = f[(f.date >= "2023-01-01") & (f.date <= "2026-07-31")]
res["fire_days_test"] = int(te.y.sum()); res["rows_test"] = len(te)

json.dump(res, open(OUT / "val_extra.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
print(pc_.round(3).to_string(index=False))
