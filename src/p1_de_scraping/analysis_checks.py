"""
Diagnostics for the CV features and the rain/traffic relationships.
Run from the repo root (venv active):  python src/p1_de_scraping/analysis_checks.py
"""

import pandas as pd

pd.set_option("display.width", 220, "display.max_columns", 30)

m = pd.read_parquet("data/mart/traffic_analytics.parquet")
man = pd.read_parquet("data/staging/image_manifest.parquet")
feat = pd.read_parquet("data/staging/image_features.parquet")

COUNTS = ["car_count", "motorcycle_count", "bus_count", "truck_count"]

# ---------------------------------------------------------------- A. detections by hour (per IMAGE)
img = man.merge(feat[["image_name"] + COUNTS + ["brightness"]], on="image_name", how="inner")
img["vehicles"] = img[COUNTS].sum(axis=1)
img["hour"] = pd.to_datetime(img["captured_at"]).dt.hour
print("=== A. Per-image detections by hour (zero_share = images where NOTHING was detected) ===")
print(
    img.groupby("hour")
    .agg(
        images=("vehicles", "size"),
        mean_vehicles=("vehicles", "mean"),
        zero_share=("vehicles", lambda s: (s == 0).mean()),
        brightness=("brightness", "mean"),
    )
    .round(2)
    .to_string()
)

# ---------------------------------------------------------------- B. night images with zero detections
night0 = img[img["hour"].between(19, 21) & (img["vehicles"] == 0)]
n_night = int(img["hour"].between(19, 21).sum())
print(f"\n=== B. Night (19-21h) images with ZERO detections: {len(night0)} of {n_night} ===")
print("Open these 10 and check: is traffic visible but not detected?")
for p in night0.sample(min(10, len(night0)), random_state=1)["file_path"]:
    print("  ", p)

# ---------------------------------------------------------------- C. rain effects, controlling for camera + hour
d = m[m["hour_of_day"].between(8, 17)].copy()  # daytime only, where detection is trustworthy
cols = [c for c in ["avg_pcu", "avg_car", "avg_moto", "avg_glare", "avg_brightness"] if c in d.columns]
for c in cols:
    d[c + "_dev"] = d[c] - d.groupby(["camera_id", "hour_of_day"])[c].transform("mean")
dev = [c + "_dev" for c in cols]

rain_cols = [c for c in ["rain_mm", "rain_3h"] if c in d.columns]
if rain_cols:
    print("\n=== C1. Correlation of deviations with rain (daytime 8-17h, camera+hour effects removed) ===")
    print(d[dev + rain_cols].corr().loc[dev, rain_cols].round(3).to_string())

if "rain_level" in d.columns:
    print("\n=== C2. Mean deviation from the camera's usual value, by rain level (daytime) ===")
    order = [lv for lv in ["dry", "trace", "light", "moderate", "heavy"] if lv in set(d["rain_level"])]
    g = d.groupby("rain_level")
    out = g[dev].mean().reindex(order).round(3)
    out.insert(0, "n_hours", g.size().reindex(order))
    print(out.to_string())

print("\n=== D. Camera uptime: camera-hours present vs the 16 x 7 = 112 possible ===")
per_cam = m.groupby("camera_id").size()
print(per_cam.describe().round(1).to_string())
print("cameras with the fewest hours:", per_cam.nsmallest(5).to_dict())