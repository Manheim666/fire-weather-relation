"""Which weather product did the pipeline's Open-Meteo download return? (2 Dec 2026)

The notebook calls the archive API without a `models` parameter. This compares the stored hourly
temperature for Baku (data/raw/era5/Baku_2012_2026.parquet) with the API for named products, 1-3 July
of several years. A max difference of 0.0 means the stored series is that product.
Run: uv run --with pandas --with pyarrow python extra/openmeteo_check.py
"""
import json, pathlib, urllib.request
import pandas as pd

PIPE = pathlib.Path(__file__).resolve().parent.parent   # repository root
la, lo = json.load(open(PIPE / "config/cities.json"))["Baku"][:2]
h = pd.read_parquet(PIPE / "data/raw/era5/Baku_2012_2026.parquet")
h["Timestamp"] = pd.to_datetime(h.Timestamp)

def api(s, e, model, tries=4):
    for k in range(tries):   # the API times out now and then
        try:
            return _api(s, e, model)
        except OSError:
            if k == tries - 1:
                raise

def _api(s, e, model):
    u = (f"https://archive-api.open-meteo.com/v1/archive?latitude={la}&longitude={lo}&start_date={s}&end_date={e}"
         f"&hourly=temperature_2m&models={model}")
    j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-client"}), timeout=60))
    return [v for k, v in j["hourly"].items() if k.startswith("temperature")][0]

for year in (2013, 2015, 2016, 2017, 2018, 2019, 2021, 2023):
    s, e = f"{year}-07-01", f"{year}-07-03"
    stored = h[(h.Timestamp >= s) & (h.Timestamp < pd.Timestamp(e) + pd.Timedelta(days=1))].Temperature_C.values[:72]
    out = {}
    for m in ("era5", "era5_land", "ecmwf_ifs"):
        d = [abs(a - b) for a, b in zip(stored, api(s, e, m)) if b is not None]
        out[m] = round(max(d), 2) if d else None
    print(year, {k: float(v) if v is not None else None for k, v in out.items()}, "->", [m for m, v in out.items() if v == 0.0])
