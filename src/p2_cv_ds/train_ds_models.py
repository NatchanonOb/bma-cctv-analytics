# ==============================================================================
# File: src/p2_cv_ds/train_ds_models.py
# Owner: Person 2 (Computer Vision & Data Science Lead)
# Responsibility:
#   - Execute Component 2 (Data Science) & Component 4 (Insights Generation):
#     1. Filter out whiteout/overexposed sensor glitches (brightness >= 245).
#     2. Compute hourly Z-Score traffic anomaly indicators per camera.
#     3. Quantify rain/wet-road congestion sensitivity per camera location.
#     4. Apply K-Means clustering across multi-source features with dynamic
#        centroid-based archetype naming.
#   - Save enriched table to 'data/mart/traffic_analytics.parquet'.
# ==============================================================================

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def assign_dynamic_cluster_labels(centroids: pd.DataFrame) -> dict[int, str]:
    """Map K-Means cluster IDs to urban archetypes based on centroid values."""
    c_df = centroids.copy()
    c_df["overall_congestion"] = c_df[["morning_pcu", "midday_pcu", "evening_pcu"]].mean(axis=1)

    assigned: dict[int, str] = {}
    remaining = set(c_df.index.tolist())

    if remaining:
        rain_cid = int(c_df.loc[list(remaining), "rain_impact_pct"].idxmax())
        assigned[rain_cid] = "Rain-Sensitive Bottleneck (High Wet Surge)"
        remaining.remove(rain_cid)

    if remaining:
        comm_cid = int(c_df.loc[list(remaining), "overall_congestion"].idxmax())
        assigned[comm_cid] = "Commercial Core (All-Day Congestion)"
        remaining.remove(comm_cid)

    if remaining:
        heavy_cid = int(c_df.loc[list(remaining), "heavy_vehicle_avg"].idxmax())
        assigned[heavy_cid] = "Logistics & Heavy Transit Corridor"
        remaining.remove(heavy_cid)

    for cid in remaining:
        assigned[int(cid)] = "Commuter Arterial (Rush-Hour Peaks)"

    return assigned


def enrich_with_ds_models(input_parquet: str | Path, output_parquet: str | Path) -> pd.DataFrame:
    """
    Read the joined hourly traffic table from Person 1, compute anomaly scores
    and spatial-temporal cluster labels, and export the final analytics mart.
    """
    df = pd.read_parquet(input_parquet)
    if df.empty:
        print("[DS Models Warning] Input DataFrame is empty. Exporting empty schema.")
        df["anomaly_score"] = pd.Series(dtype="float64")
        df["rain_impact_pct"] = pd.Series(dtype="float64")
        df["cluster_group"] = pd.Series(dtype="str")
        df.to_parquet(output_parquet, index=False)
        return df

    df["camera_id"] = df["camera_id"].astype(str)

    # Guard against whiteout sensor frames skewing glare & PCU metrics
    if "avg_brightness" in df.columns:
        df = df[(df["avg_brightness"] > 10.0) & (df["avg_brightness"] < 245.0)].copy()

    # 1. Temporal Anomaly Detection: Hourly Z-Score per camera
    df["anomaly_score"] = (
        df.groupby(["camera_id", "hour_of_day"])["avg_pcu"]
        .transform(lambda s: (s - s.mean()) / (s.std() + 1e-5))
        .round(2)
    )

    # 2. Aggregate Multi-Source Camera Signatures (adapted to 06:00-21:00 active window)
    sig_records = []
    for cam_id, group in df.groupby("camera_id"):
        morning_pcu = group.loc[group["hour_of_day"].isin([7, 8, 9]), "avg_pcu"].mean()
        midday_pcu = group.loc[group["hour_of_day"].isin([11, 12, 13, 14]), "avg_pcu"].mean()
        evening_pcu = group.loc[group["hour_of_day"].isin([17, 18, 19]), "avg_pcu"].mean()
        heavy_vehicle_avg = (group["avg_bus"] + group["avg_truck"]).mean()

        wet_cond = (group["rain_mm"] > 0.5) | ((group["avg_glare"] > 0.08) & (group["avg_brightness"] < 220.0))
        dry_pcu = group.loc[~wet_cond, "avg_pcu"].mean()
        wet_pcu = group.loc[wet_cond, "avg_pcu"].mean()

        if pd.notna(dry_pcu) and dry_pcu > 0.5 and pd.notna(wet_pcu):
            rain_impact_pct = np.clip(((wet_pcu - dry_pcu) / dry_pcu) * 100.0, -80.0, 200.0)
        else:
            rain_impact_pct = 0.0

        poi_density = group["poi_count_300m"].mean() if "poi_count_300m" in group else 0.0
        avg_pm25 = group["pm25_level"].mean() if "pm25_level" in group else 25.0

        sig_records.append({
            "camera_id": str(cam_id),
            "morning_pcu": float(np.nan_to_num(morning_pcu, nan=0.0)),
            "midday_pcu": float(np.nan_to_num(midday_pcu, nan=0.0)),
            "evening_pcu": float(np.nan_to_num(evening_pcu, nan=0.0)),
            "heavy_vehicle_avg": float(np.nan_to_num(heavy_vehicle_avg, nan=0.0)),
            "rain_impact_pct": round(float(np.nan_to_num(rain_impact_pct, nan=0.0)), 2),
            "poi_density": float(np.nan_to_num(poi_density, nan=0.0)),
            "avg_pm25": float(np.nan_to_num(avg_pm25, nan=25.0)),
        })

    cam_features = pd.DataFrame(sig_records)

    # 3. K-Means Clustering integrating Traffic + Weather + Urban POI + Air Quality
    feature_cols = [
        "morning_pcu",
        "midday_pcu",
        "evening_pcu",
        "heavy_vehicle_avg",
        "rain_impact_pct",
        "poi_density",
        "avg_pm25",
    ]
    n_clusters = min(4, len(cam_features))

    if n_clusters >= 2:
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(cam_features[feature_cols])
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cam_features["cluster_id"] = kmeans.fit_predict(x_scaled)

        centroids_df = pd.DataFrame(kmeans.cluster_centers_, columns=feature_cols)
        cluster_label_map = assign_dynamic_cluster_labels(centroids_df)
    else:
        cam_features["cluster_id"] = 0
        cluster_label_map = {0: "Commuter Arterial (Rush-Hour Peaks)"}

    cam_features["cluster_group"] = cam_features["cluster_id"].map(cluster_label_map)

    # Merge camera-level insights back into the main hourly analytics table
    df_enriched = df.merge(
        cam_features[["camera_id", "rain_impact_pct", "cluster_group"]],
        on="camera_id",
        how="left",
    )

    Path(output_parquet).parent.mkdir(parents=True, exist_ok=True)
    df_enriched.to_parquet(output_parquet, index=False)
    print(f"[DS Models] Enriched {len(df_enriched)} rows saved to {output_parquet}")
    return df_enriched