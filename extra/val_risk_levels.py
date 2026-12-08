"""Risk levels for case C on the validation years, built exactly like the notebook's case D levels (section 12).

Platt scaling on the logit of the score, scaler for 2022 fitted on 2021 and the other way round. Levels are
multiples of the training-years fire-day rate: Low below 1x, Moderate 1-2x, High 2-4x, Extreme 4x and more.
Self-check: the case D table must equal the notebook output (8804/225, 1891/176, 839/164, 146/54).
Validation predictions only, no test data.
Run: uv run --with pandas --with pyarrow --with scikit-learn python extra/val_risk_levels.py
"""
import json, pathlib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

PIPE = pathlib.Path(__file__).resolve().parent.parent   # repository root
OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

v = pd.read_parquet(PIPE / "results/val_preds.parquet")
assert v.date.min() >= pd.Timestamp("2021-01-01") and v.date.max() <= pd.Timestamp("2022-12-31")
f = pd.read_parquet(PIPE / "data/processed/features.parquet", columns=["date", "y"])
RATE = float(f.y[(f.date >= "2013-01-01") & (f.date <= "2019-12-31")].mean())
CUTS, LEVELS = [0, RATE, 2 * RATE, 4 * RATE, 1.01], ["Low", "Moderate", "High", "Extreme"]

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
platt = lambda p, y: LogisticRegression(C=1e6, max_iter=1000).fit(lg(p), y)
yv, yr = v.y.values, v.date.dt.year.values

res = {"rate": RATE}
for case in ("D", "C"):
    p, q = v[f"cat_{case}"].values, np.zeros(len(v))
    for yy in (2021, 2022):
        q[yr == yy] = platt(p[yr != yy], yv[yr != yy]).predict_proba(lg(p[yr == yy]))[:, 1]
    lv = pd.cut(q, CUTS, labels=LEVELS, right=False)
    tab = pd.DataFrame({"days": pd.Series(lv).value_counts(), "fire_days": pd.Series(yv).groupby(lv.astype(str)).sum()}).reindex(LEVELS)
    tab["observed_fire_pct"] = (100 * tab.fire_days / tab.days).round(1)
    print(f"case {case}\n{tab}\n")
    res[case] = {k: {"days": int(r.days), "fire_days": int(r.fire_days), "pct": float(r.observed_fire_pct)} for k, r in tab.iterrows()}

# self-check against the notebook's printed case D table
assert [(res["D"][k]["days"], res["D"][k]["fire_days"]) for k in LEVELS] == [(8804, 225), (1891, 176), (839, 164), (146, 54)]
json.dump(res, open(OUT / "val_risk_levels.json", "w"), indent=1)
print("ok")
