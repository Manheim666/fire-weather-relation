# Next-day wildfire risk for 16 cities in Azerbaijan

**Question:** does weather help predict tomorrow's fire near a city, or is recent fire history enough?
Second question: how good is the Fire Weather Index (FWI) here, and can a local version or an FWI-based ML model do better?

All code is in one notebook: [`wildfire_risk.ipynb`](wildfire_risk.ipynb). It goes from the raw files in
`data/raw/` to the final tables and plots, with plain-words notes between the steps.

## Folders

```
wildfire_updated/
├── wildfire_risk.ipynb   all code, run top to bottom
├── README.md
├── config/               cities.json (16 centres), city_centres.json (made in section 2), best_params.json (tuned settings)
├── data/raw/             downloads, never edited (FIRMS, ERA5, GEFS, CEMS, DEM, WorldCover, GHSL, OSM, NDVI)
├── data/processed/       features.parquet (written by the notebook)
├── models/               CatBoost 3 seeds per case, logistic regression, FWI local + hybrid, risk calibrators
├── extra/                short scripts that read the saved predictions (season, year and city splits, risk levels, Open-Meteo check)
└── results/              every CSV and PNG the notebook makes, plus the GEFS audit text
```

`data/raw/osm/` (348 MB) and `data/raw/ndvi/` (237 MB) are not used by the notebook. They were for the dropped grid version.

## How to run

```bash
pip install catboost==1.2.10 xgboost lightgbm optuna==5.0.0 scikit-learn==1.9.1 shap==0.51.0 \
  pandas==3.0.6 numpy==2.4.6 pyarrow xarray xclim==1.0.0 cfgrib eccodes rasterio scipy matplotlib requests
# from the project folder:
jupyter nbconvert --to notebook --execute --inplace wildfire_risk.ipynb \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=py311
```

Or open it with the `py311` kernel and press Run All. CPU only, about 3 GB RAM.

Switches in the first code cell:
- `DOWNLOAD = False`: set True to fetch the raw data again (hours; FIRMS, CEMS and NDVI need free accounts).
- `RETUNE = True`: tunes every case again. False reuses `config/best_params.json` and is faster.
- `RUN_TEST = False`: opens the 2023-2026 test period. Do this once, at the very end.

## Notebook sections

0 settings · 1 download (off) · 2 city areas and extra label centres (Baku gets 4) · 3 GEFS vs ERA5 audit ·
4 labels and inputs · 5 first look at the data · 6 features · 7 baselines · 8 do the feature groups earn
their place (train-year folds) · 9 CatBoost and logistic regression for D/W/C/B · 10 validation results and
bootstrap · 11 SHAP · 12 risk index in % · 13 other models (RF, ExtraTrees, XGBoost, LightGBM) · 14 FWI:
check against CEMS, local FWI, FWI hybrid · 15 all models side by side · 16 test (run once, 2 Dec 2026) · 17 summary.

## Setup in short

- One row = one city on one day T. Label = 1 if VIIRS S-NPP saw a vegetation fire (type 0, confidence nominal
  or high) within 20 km of any of the city's centres on day T. Gas flares and other industrial heat
  sources are removed first (9 grid cells, 1,151 detections, 1.7 %). Features use data up to the end of day T-1,
  plus the GEFS weather forecast for day T issued before T.
- Cases: **D** fire history · W weather only · **C** history + weather (ERA5, FWI codes, GEFS forecast for T) · B C + place and season.
- Years: 2012 warm-up, train 2013-2019, 2020 left out (no GEFS archive for Jan-Sep 2020), validation 2021-2022,
  test 2023-01-01 to 2026-07-31 locked (FIRMS data end on 31 Jul 2026).
- Everything that uses labels (the day-of-year fire normal `clim_doy`, tuning, cut-offs) is fitted on train
  years only. `clim_doy` for a train row is built leave-one-year-out, so a year never helps make its own normal.
- Tuning: Optuna, 60 tries, fit 2013-2017, judged on 2018-2019. Final fit 2013-2019, 3 seeds averaged.
- Score: PR-AUC. Cut-off: the one with the best F2 on validation (recall counts twice as much as
  precision, since a missed fire costs more than a false alarm). Uncertainty: paired block bootstrap, 2000 draws,
  7-day blocks with all 16 cities of a day kept together (city-month blocks as a check).

## Results on validation 2021-2022

Fire days are 5.3 % of city-days, so a coin toss scores 0.053.

PR-AUC:

| model | D (history) | C (+ weather) | C − D, 95 % range |
|---|---|---|---|
| CatBoost | 0.221 | **0.263** | +0.042 [+0.016, +0.070] |
| ExtraTrees | 0.224 | 0.260 | +0.037 [+0.017, +0.057] |
| random forest | 0.212 | 0.262 | +0.050 [+0.027, +0.072] |
| LightGBM | 0.216 | 0.247 | +0.031 [+0.011, +0.050] |
| XGBoost | 0.215 | 0.257 | +0.042 [+0.016, +0.066] |
| logistic regression | 0.204 | 0.242 | +0.038 [+0.019, +0.058] |
| FWI hybrid | 0.181 | 0.250 | +0.069 [+0.033, +0.103] |

At the best-F2 cut-off:

| | recall | precision | F1 | F2 |
|---|---|---|---|---|
| persistence | 0.55 | 0.12 | 0.20 | 0.32 |
| CatBoost D | 0.60 | 0.14 | 0.23 | 0.37 |
| CatBoost C | 0.71 | 0.15 | 0.25 | 0.41 |

Baselines (PR-AUC): persistence 0.152, climatology 0.131, raw FWI 0.103, CEMS FWI 0.090, local FWI 0.104.
Weather only (CatBoost W) 0.154. Case B 0.261 (B − C −0.002 [−0.012, +0.007], no gain).

Weather ceiling (section 10b, upper bound only): adding the observed ERA5 weather of day T itself gives
C_T 0.279. So the forecast model C gets 72 % [46, 91] of the most weather could add (C − D +0.042 of C_T − D +0.058).

What this says:
- **Weather adds a clear gain for every model family.** The C − D range is above 0 for all of them.
- **Model choice matters little.** On C, random forest, ExtraTrees and XGBoost are within 0.006 of CatBoost (LightGBM −0.016).
- **FWI:** our FWI matches the official CEMS FWI (median correlation 0.92 per city), and both are weak here
  (below the seasonal average). A local FWI (refit on Azerbaijan) is no better (0.104 vs 0.103) and below persistence.
  FWI as the base of an ML model (hybrid) is below plain CatBoost (D 0.181 vs 0.221, C 0.250 vs 0.263).
- SHAP for CatBoost C: history 32 %, forecast 35 %, observed weather 33 %.
- Feature groups on train-year folds (section 8): ring +0.003, night +0.005, weather +0.034 over the previous step.

Tables: `results/all_models_val.csv`, `results/weather_gain_per_model.csv`, `results/all_models_vs_catboost.csv`,
`results/val_metrics.csv`, `results/compare.csv`, `results/weather_ceiling.csv`. Plots: `results/all_models.png`, `results/pr_curves_years_fwi.png`.

## Result on the test period 2023-01-01 to 2026-07-31

The rule was fixed before the test (27 Nov 2026): weather adds real skill only if the whole 95 % range of
C − D lies above 0.02. The test period was opened once, on 2 Dec 2026, with commit 866fe1c.

| | D (history) | C (+ weather) | C − D, 95 % range |
|---|---|---|---|
| CatBoost, 7-day blocks (main) | 0.207 | **0.259** | +0.052 [+0.028, +0.078] |
| city-month blocks (check) | | | [+0.036, +0.070] |

The whole range lies above 0.02, so the rule is met. Fire days are 4.4 % of test city-days.
Persistence 0.139, climatology 0.122, weather only (W) 0.166, case B 0.262.
At the validation cut-offs, C finds 69 % of the 929 test fire days at 15 % precision (D 57 %, persistence 53 %).

After the test, `extra/test_extra.py` split the saved test predictions (description only, no new test):
June to September +0.009 [−0.006, +0.024], October to May +0.084 [+0.047, +0.118].
Per year: 2023 +0.065, 2024 +0.050, 2025 +0.060, 2026 (January to July) +0.036.

Tables: `results/test_c_vs_d.csv`, `results/test_metrics.csv`.

## Limits

- The model depends on a weather forecast. It is built for next day (T+1). GEFS goes further, but forecast
  skill falls fast with lead time, so longer horizons are not claimed here.
- Two validation years, 16 cities, and many models compared on them, so the winner's margin is a bit
  optimistic. The test period, opened once with the rule fixed before, checks this.
- XGBoost and LightGBM scores move a little between runs (multi-threaded training). CatBoost and the forests repeat.
- Labels come from one satellite. Small, short or cloud-covered fires are missed.
- Papers named in the notebook must be read before they are cited.

## What was dropped

- A 1 km grid version (appendix A): PR-AUC about 0.08 (CatBoost history 0.082, history + weather 0.081),
  weather did not help there, so it is left out.
- Earlier side tests that did not beat CatBoost: LSTM, ConvLSTM on maps, blends, SMOTE and class weights,
  and extra feature groups (decay, intensity, last year, spells, neighbours, MODIS, far rings, Hawkes-style, weather extras).
