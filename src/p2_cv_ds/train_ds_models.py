# ==============================================================================
# File: dashboard/src/p2_cv_ds/train_ds_models.py
# Owner: Person 2 (Computer Vision & Data Science Lead)
# Responsibility:
#   - Execute Component 2 (Data Science) & Component 4 (Insights Generation):
#     1. Compute hourly Z-Score traffic anomaly indicators per camera.
#     2. Quantify rain/wet-road congestion sensitivity per camera location.
#     3. Apply K-Means clustering on spatial-temporal traffic signatures to
#        classify the 100 cameras into interpretable urban mobility archetypes.
#   - Save enriched table to 'data/mart/traffic_analytics.parquet'.
# ==============================================================================

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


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

    # 1. Temporal Anomaly Detection: Hourly Z-Score per camera
    df["anomaly_score"] = (
        df.groupby(["camera_id", "hour_of_day"])["avg_pcu"]
        .transform(lambda s: (s - s.mean()) / (s.std() + 1e-5))
        .round(2)
    )

    # 2. Aggregate Camera-Level Behavioral Signatures for Spatial Clustering
    def calc_camera_signature(group: pd.DataFrame) -> pd.Series:
        morning_pcu = group.loc[group["hour_of_day"].isin([7, 8, 9]), "avg_pcu"].mean()
        midday_pcu = group.loc[group["hour_of_day"].isin([11, 12, 13, 14]), "avg_pcu"].mean()
        evening_pcu = group.loc[group["hour_of_day"].isin([17, 18, 19]), "avg_pcu"].mean()
        night_heavy = group.loc[group["hour_of_day"].isin([22, 23, 0, 1, 2, 3]), "avg_truck"].mean()

        wet_cond = (group["rain_mm"] > 0.5) | (group["avg_glare"] > 0.15)
        dry_pcu = group.loc[~wet_cond, "avg_pcu"].mean()
        wet_pcu = group.loc[wet_cond, "avg_pcu"].mean()

        if pd.notna(dry_pcu) and dry_pcu > 0 and pd.notna(wet_pcu):
            rain_impact_pct = ((wet_pcu - dry_pcu) / dry_pcu) * 100.0
        else:
            rain_impact_pct = 0.0

        return pd.Series({
            "morning_pcu": float(np.nan_to_num(morning_pcu, nan=0.0)),
            "midday_pcu": float(np.nan_to_num(midday_pcu, nan=0.0)),
            "evening_pcu": float(np.nan_to_num(evening_pcu, nan=0.0)),
            "night_heavy": float(np.nan_to_num(night_heavy, nan=0.0)),
            "rain_impact_pct": round(float(np.nan_to_num(rain_impact_pct, nan=0.0)), 2),
        })

    cam_features = df.groupby("camera_id", as_index=False).apply(
        calc_camera_signature, include_groups=False
    )

    # 3. K-Means Clustering across Camera Signatures
    feature_cols = ["morning_pcu", "midday_pcu", "evening_pcu", "night_heavy", "rain_impact_pct"]
    n_clusters = min(4, len(cam_features))

    if n_clusters >= 2:
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(cam_features[feature_cols])
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cam_features["cluster_id"] = kmeans.fit_predict(x_scaled)
    else:
        cam_features["cluster_id"] = 0

    cluster_label_map = {
        0: "Commuter Arterial (Rush-Hour Peaks)",
        1: "Commercial Core (All-Day Congestion)",
        2: "Rain-Sensitive Bottleneck (High Wet Surge)",
        3: "Logistics & Night Freight Corridor",
    }
    cam_features["cluster_group"] = cam_features["cluster_id"].map(cluster_label_map)

    # Merge camera-level insights back into the main hourly analytics table
    df_enriched = df.merge(
        cam_features[["camera_id", "rain_impact_pct", "cluster_group"]],
        on="camera_id",
        how="left",
    )

    df_enriched.to_parquet(output_parquet, index=False)
    print(f"[DS Models] Enriched {len(df_enriched)} rows saved to {output_parquet}")
    return df_enriched