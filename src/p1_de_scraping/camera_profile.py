"""
Per-camera daytime traffic profile + relationship with location features.
Run from the repo root (venv active):  python src/p1_de_scraping/camera_profile.py
Writes data/mart/camera_profile.parquet (one row per camera, map-ready).

Uses only light_condition == "day" (8-17h) and hours with >= 3 images, because night/dawn counts are
detector-limited. Spearman correlations (rank-based) because the features are skewed.
"""

from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 38)

m = pd.read_parquet("data/mart/traffic_analytics.parquet")
mask = pd.Series(True, index=m.index)
if "light_condition" in m.columns:
    mask &= m["light_condition"] == "day"
else:
    mask &= m["hour_of_day"].between(8, 17)
if "low_coverage" in m.columns:
    mask &= ~m["low_coverage"]
d = m[mask]

static = [
    "lat", "lon", "district", "location_th", "poi_count_300m", "transit_dist_m",
    "flood_sensor_dist_m", "flood_sensors_500m", "flood_sensors_1000m",
    "cluster_group", "rain_impact_pct",
]
static = [c for c in static if c in m.columns]

prof = (
    d.groupby("camera_id")
    .agg(
        day_hours=("hour_bucket", "size"),
        pcu_density=("avg_pcu", "mean"),
        car_count=("avg_car", "mean"),
        motorcycle_count=("avg_moto", "mean"),
        brightness=("avg_brightness", "mean"),
    )
    .join(m.groupby("camera_id")[static].first())
    .reset_index()
)
prof["pcu_rank"] = prof["pcu_density"].rank(ascending=False, method="min").astype(int)

out = Path("data/mart/camera_profile.parquet")
out.parent.mkdir(parents=True, exist_ok=True)
prof.to_parquet(out, index=False)
print(f"Saved {out}  ({len(prof)} cameras, median {int(prof['day_hours'].median())} daytime hours each)")

print("\n=== 1. Daytime PCU density across cameras ===")
print(prof["pcu_density"].describe().round(2).to_string())

print("\n=== 2. Spearman correlation of camera PCU density with location features ===")
feats = [
    c for c in ("poi_count_300m", "transit_dist_m", "flood_sensor_dist_m", "flood_sensors_500m", "flood_sensors_1000m")
    if c in prof.columns
]
if feats:
    print(prof[["pcu_density"] + feats].corr(method="spearman").loc[["pcu_density"], feats].round(2).to_string())

print("\n=== 3. Mean daytime PCU density by tercile of each feature (low / mid / high) ===")
for f in ("transit_dist_m", "poi_count_300m", "flood_sensor_dist_m"):
    if f in prof.columns:
        t = pd.qcut(prof[f], 3, labels=["low", "mid", "high"], duplicates="drop")
        print(f"\n{f}:")
        print(prof.groupby(t, observed=True)["pcu_density"].agg(["mean", "median", "count"]).round(2).to_string())

cols = [c for c in ("camera_id", "pcu_density", "district", "location_th") if c in prof.columns]
print("\n=== 4. Busiest 5 cameras ===")
print(prof.nsmallest(5, "pcu_rank")[cols].round(2).to_string(index=False))
print("\n=== 5. Quietest 5 cameras ===")
print(prof.nlargest(5, "pcu_rank")[cols].round(2).to_string(index=False))