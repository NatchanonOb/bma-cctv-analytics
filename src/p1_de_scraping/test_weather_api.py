"""
Smoke test for fetch_weather_api.py (hits the REAL Open-Meteo APIs).

Needs: pip install pandas pyarrow requests
Run:   python src/p1_de_scraping/test_weather_api.py
No images or dim_cameras.parquet required: it builds 3 fake cameras itself.
"""

import tempfile
import time
from pathlib import Path

import pandas as pd
import requests

import fetch_weather_api as f

DAY = "2026-08-25"
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# --- 1. Raw endpoint checks ---------------------------------------------------
for label, url, var in [
    ("archive weather", f.WEATHER_URL, "precipitation,temperature_2m"),
    ("air quality", f.AIR_URL, "pm2_5"),
]:
    try:
        r = requests.get(
            url,
            params={"latitude": 13.7563, "longitude": 100.5018, "start_date": DAY,
                    "end_date": DAY, "hourly": var, "timezone": f.TIMEZONE},
            timeout=60,
        )
        r.raise_for_status()
        h = r.json()["hourly"]
        check(f"{label}: HTTP 200 + 24 hourly rows", len(h["time"]) == 24, f"(got {len(h['time'])})")
        check(f"{label}: times are local (start 00:00, no offset)", h["time"][0] == f"{DAY}T00:00", h["time"][0])
        for v in var.split(","):
            n_null = sum(x is None for x in h[v])
            check(f"{label}: {v} non-null", n_null == 0, f"(nulls={n_null}, sample={h[v][:3]})")
    except Exception as e:
        check(f"{label}: request", False, repr(e))

# --- 2. Multi-location request returns a list in request order ----------------
try:
    r = requests.get(
        f.WEATHER_URL,
        params={"latitude": "13.75,13.90", "longitude": "100.50,100.60", "start_date": DAY,
                "end_date": DAY, "hourly": "precipitation", "timezone": f.TIMEZONE},
        timeout=60,
    )
    r.raise_for_status()
    body = r.json()
    check("multi-location returns list of 2", isinstance(body, list) and len(body) == 2)
except Exception as e:
    check("multi-location request", False, repr(e))

# --- 3. Full pipeline function with 3 fake cameras ----------------------------
tmp = Path(tempfile.mkdtemp())
(tmp / "staging").mkdir()
pd.DataFrame(
    {"camera_id": [11, 18, 99],
     "lat": [13.7563, 13.7571, 13.9000],
     "lon": [100.5018, 100.5020, 100.6000]}
).to_parquet(tmp / "staging" / "dim_cameras.parquet")
out_path = tmp / "staging" / "weather_events.parquet"

t0 = time.time()
df = f.fetch_hourly_weather_for_cameras(tmp / "staging" / "dim_cameras.parquet", out_path, DAY, DAY)
t1 = time.time() - t0

expected_cols = [
    "camera_id", "hour_bucket", "rain_mm", "rain_mm_hour", "rain_3h",
    "is_raining", "rain_level", "heavy_rain_flag", "flood_risk_flag",
    "temperature", "pm25_level",
]
check("rows = 3 cameras x 24 h", len(df) == 72, f"(got {len(df)})")
check("columns match contract", list(df.columns) == expected_cols, f"(got {list(df.columns)})")
a0 = df[df.camera_id == "11"].reset_index(drop=True)
check("rain_mm_hour is the next hour's API value", a0["rain_mm_hour"].iloc[:-1].tolist() == a0["rain_mm"].iloc[1:].tolist())
check("camera_id is str", df["camera_id"].map(type).eq(str).all())
check("no missing rain/temperature", df[["rain_mm", "temperature"]].notna().all().all())
check("temperature plausible for Bangkok (20-40 C)", df["temperature"].between(20, 40).all(),
      f"(min={df['temperature'].min()}, max={df['temperature'].max()})")
check("rain_mm >= 0", (df["rain_mm"] >= 0).all(), f"(daily max={df['rain_mm'].max()} mm/h)")
check("pm25 present", df["pm25_level"].notna().all(),
      f"(nulls={df['pm25_level'].isna().sum()}, mean={df['pm25_level'].mean():.1f})")

a = df[df.camera_id == "11"].reset_index(drop=True)
b = df[df.camera_id == "18"].reset_index(drop=True)
check("cameras sharing a grid point get identical weather",
      a[["rain_mm", "temperature"]].equals(b[["rain_mm", "temperature"]]))

t0 = time.time()
f.fetch_hourly_weather_for_cameras(tmp / "staging" / "dim_cameras.parquet", out_path, DAY, DAY)
t2 = time.time() - t0
check("cache: 2nd run is faster", t2 < t1, f"(1st={t1:.1f}s, 2nd={t2:.1f}s)")

print("\nSample output:")
print(df.head(6).to_string(index=False))
print(f"\n{sum(results)}/{len(results)} checks passed")
raise SystemExit(0 if all(results) else 1)