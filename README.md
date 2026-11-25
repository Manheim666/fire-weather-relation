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
check against CEMS, local FWI, FWI hybrid · 15 all models side by side · 16 test (locked) · 17 summary.

## Setup in short

- One row = one city on one day T. Label = 1 if VIIRS S-NPP saw a vegetation fire (type 0, confidence nominal
  or high) within 20 km of any of the city's centres on day T. Features use data up to the end of day T-1,
  plus the GEFS weather forecast for day T issued before T.
- Cases: **D** fire history · W weather only · **C** history + weather (ERA5, FWI codes, GEFS forecast for T) · B C + place and season.
- Years: 2012 warm-up, train 2013-2019, 2020 left out (no GEFS archive for Jan-Sep 2020), validation 2021-2022,
  test 2023-01-01 to 2026-10-31 locked.
- Everything that uses labels (the day-of-year fire normal `clim_doy`, tuning, cut-offs) is fitted on train
  years only. `clim_doy` for a train row is built leave-one-year-out, so a year never helps make its own normal.
- Tuning: Optuna, 60 tries, fit 2013-2017, judged on 2018-2019. Final fit 2013-2019, 3 seeds averaged.
- Score: PR-AUC. Cut-off: the one with the best F2 on validation (recall counts four times as much as
  precision, since a missed fire costs more than a false alarm). Uncertainty: paired block bootstrap over
  city-months, 2000 draws.

## Results on validation 2021-2022

Fire days are 5.6 % of city-days, so a coin toss scores 0.056.

PR-AUC:

| model | D (history) | C (+ weather) | C − D, 95 % range |
|---|---|---|---|
| CatBoost | 0.223 | **0.269** | +0.047 [+0.027, +0.065] |
| ExtraTrees | 0.223 | 0.270 | +0.047 [+0.031, +0.060] |
| random forest | 0.218 | 0.271 | +0.052 [+0.034, +0.068] |
| LightGBM | 0.223 | 0.267 | +0.044 [+0.026, +0.063] |
| XGBoost | 0.228 | 0.271 | +0.043 [+0.021, +0.061] |
| logistic regression | 0.217 | 0.251 | +0.033 [+0.018, +0.047] |
| FWI hybrid | 0.194 | 0.263 | +0.069 [+0.041, +0.093] |

At the best-F2 cut-off:

| | recall | precision | F1 | F2 |
|---|---|---|---|---|
| persistence | 0.58 | 0.13 | 0.21 | 0.34 |
| CatBoost D | 0.63 | 0.16 | 0.25 | 0.39 |
| CatBoost C | 0.61 | 0.20 | 0.30 | 0.43 |

Baselines (PR-AUC): persistence 0.159, climatology 0.141, raw FWI 0.107, CEMS FWI 0.092, local FWI 0.121.
Weather only (CatBoost W) 0.171. Case B 0.277.

What this says:
- **Weather adds a clear gain for every model family.** The C − D range is above 0 for all of them.
- **Model choice matters little.** On C the tree models are within 0.002 of CatBoost.
- **FWI:** our FWI matches the official CEMS FWI (median correlation 0.92 per city), and both are weak here
  (below the seasonal average). A local FWI (refit on Azerbaijan) is better but still below persistence.
  FWI as the base of an ML model (hybrid) is below plain CatBoost (D 0.194 vs 0.223, C 0.263 vs 0.269).
- SHAP for CatBoost C: history 32 %, forecast 36 %, observed weather 32 %.
- Feature groups on train-year folds (section 8): ring +0.005, night +0.001, weather +0.039 over the previous step.

Tables: `results/all_models_val.csv`, `results/weather_gain_per_model.csv`, `results/all_models_vs_catboost.csv`,
`results/val_metrics.csv`, `results/compare.csv`. Plots: `results/all_models.png`, `results/pr_curves_years_fwi.png`.

## Limits

- The model depends on a weather forecast. It is built for next day (T+1). GEFS goes further, but forecast
  skill falls fast with lead time, so longer horizons are not claimed here.
- Two validation years, 16 cities, and many models compared on them, so the winner's margin is a bit
  optimistic. The test period settles it.
- XGBoost and LightGBM scores move a little between runs (multi-threaded training). CatBoost and the forests repeat.
- Labels come from one satellite. Small, short or cloud-covered fires are missed.
- Papers named in the notebook must be read before they are cited.

## What was dropped

- A 1 km grid version (appendix A): PR-AUC about 0.08 (CatBoost history 0.082, history + weather 0.081),
  weather did not help there, so it is left out.
- Earlier side tests that did not beat CatBoost: LSTM, ConvLSTM on maps, blends, SMOTE and class weights,
  and extra feature groups (decay, intensity, last year, spells, neighbours, MODIS, far rings, Hawkes-style, weather extras).
