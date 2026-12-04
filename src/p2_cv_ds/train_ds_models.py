# ==============================================================================
# File: src/p2_cv_ds/train_ds_models.py
# Owner: Person 2 (Computer Vision & Data Science Lead)
# Responsibility:
#   - Execute Component 2 (Data Science) & Component 4 (Insights Generation):
#     1. Filter out whiteout/overexposed sensor glitches (brightness >= 245).
#     2. Compute hourly Z-Score traffic anomaly indicators per camera.
#     3. Quantify rain/wet-road congestion sensitivity per camera location.
#     4. Apply K-Means clustering across multi-source features with Silhouette
#        evaluation and dynamic centroid-based archetype naming.
#     5. Train & benchmark Supervised Regression models (Ridge vs Random Forest
#        vs HistGradientBoosting) using a chronological Train/Test split to
#        predict hourly PCU congestion from exogenous features (no data leakage).
#   - Save enriched table to 'data/mart/traffic_analytics.parquet' and metrics
#     report to 'data/mart/model_metrics.json'.
# ==============================================================================

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def assign_dynamic_cluster_labels(centroids: pd.DataFrame) -> dict[int, str]:
    """Map K-Means cluster IDs to urban archetypes based on standardized centroid values."""
    c_df = centroids.copy()
    c_df["overall_congestion"] = c_df[["morning_pcu", "midday_pcu", "evening_pcu"]].mean(axis=1)

    assigned: dict[int, str] = {}
    remaining = set(c_df.index.tolist())

    if remaining:
        rain_cid = int(c_df.loc[list(remaining), "rain_impact_pct"].idxmax())
        assigned[rain_cid] = "Rain-Sensitive Bottleneck (High Wet Surge)"
        remaining.remove(rain_cid)

    if remaining:
        arterial_cid = int(c_df.loc[list(remaining), "overall_congestion"].idxmax())
        assigned[arterial_cid] = "Major Arterial & Heavy Transit Corridor"
        remaining.remove(arterial_cid)

    if remaining:
        poi_cid = int(c_df.loc[list(remaining), "poi_density"].idxmax())
        assigned[poi_cid] = "Dense Urban Commercial / POI Hub"
        remaining.remove(poi_cid)

    for cid in remaining:
        assigned[int(cid)] = "Baseline / Moderate Secondary Roads"

    return assigned


def _prepare_supervised_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Build strictly exogenous (leakage-free) feature matrix to predict avg_pcu.
    Excludes all camera-derived target components (avg_car/moto/bus/truck,
    avg_brightness, avg_glare, anomaly_score, cluster_group).
    """
    ts = pd.to_datetime(df["hour_bucket"])
    hour = df["hour_of_day"].astype(float)
    day_of_week = ts.dt.dayofweek.astype(float)

    feat = pd.DataFrame(index=df.index)
    feat["camera_id"] = df["camera_id"].astype(str)
    feat["hour_of_day"] = hour
    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat["day_of_week"] = day_of_week
    feat["is_weekend"] = (day_of_week >= 5).astype(float)

    optional_numeric = [
        "rain_mm",
        "temperature",
        "flood_risk_flag",
        "pm25_level",
        "poi_count_300m",
        "transit_dist_m",
        "lat",
        "lon",
    ]
    for col in optional_numeric:
        if col in df.columns:
            feat[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    cat_cols = ["camera_id"]
    num_cols = [c for c in feat.columns if c not in cat_cols]
    return feat, cat_cols, num_cols


def _train_and_benchmark_pcu_models(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series, dict]:
    """
    Benchmark Ridge (Baseline), RandomForestRegressor (Bagging), and
    HistGradientBoostingRegressor (Boosting) on a chronological Train/Test split.
    Returns (predicted_pcu, pcu_residual, model_split, metrics_dict).
    """
    feat, cat_cols, num_cols = _prepare_supervised_features(df)
    y = pd.to_numeric(df["avg_pcu"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    dates = pd.to_datetime(df["hour_bucket"]).dt.normalize()
    unique_dates = sorted(dates.dropna().unique())

    if len(unique_dates) >= 3:
        # Chronological split (~70% earliest days Train, ~30% latest days Test)
        n_test_days = max(1, int(round(len(unique_dates) * 0.3)))
        split_idx = len(unique_dates) - n_test_days
        train_dates = set(unique_dates[:split_idx])
        test_dates = set(unique_dates[split_idx:])
        train_mask = dates.isin(train_dates).to_numpy()
        test_mask = dates.isin(test_dates).to_numpy()
        split_strategy = f"chronological_day_split ({len(train_dates)} train days / {len(test_dates)} test days)"
    else:
        order = np.argsort(pd.to_datetime(df["hour_bucket"]).to_numpy())
        cutoff = max(1, int(len(df) * 0.7))
        train_mask = np.zeros(len(df), dtype=bool)
        train_mask[order[:cutoff]] = True
        test_mask = ~train_mask
        train_dates = set(dates[train_mask].unique())
        test_dates = set(dates[test_mask].unique())
        split_strategy = "chronological_row_split (70/30)"

    if test_mask.sum() == 0 or train_mask.sum() == 0:
        pred_series = pd.Series(np.full(len(df), y.mean()), index=df.index).round(2)
        resid_series = (df["avg_pcu"] - pred_series).round(2)
        split_series = pd.Series("train", index=df.index)
        return pred_series, resid_series, split_series, {"status": "skipped_insufficient_rows"}

    X_train, y_train = feat.loc[train_mask], y[train_mask]
    X_test, y_test = feat.loc[test_mask], y[test_mask]

    onehot_prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    rf_prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    hgb_prep = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    candidates: dict[str, Pipeline] = {
        "Ridge (Baseline)": Pipeline([
            ("prep", onehot_prep),
            ("model", Ridge(alpha=1.0)),
        ]),
        "RandomForestRegressor": Pipeline([
            ("prep", rf_prep),
            ("model", RandomForestRegressor(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "HistGradientBoostingRegressor": Pipeline([
            ("prep", hgb_prep),
            ("model", HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.06,
                max_leaf_nodes=31,
                min_samples_leaf=15,
                categorical_features=[0],
                random_state=42,
            )),
        ]),
    }

    benchmarks: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds_test = np.clip(pipe.predict(X_test), 0.0, None)
        mae = float(mean_absolute_error(y_test, preds_test))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds_test)))
        r2 = float(r2_score(y_test, preds_test))
        benchmarks[name] = {
            "test_mae": round(mae, 4),
            "test_rmse": round(rmse, 4),
            "test_r2": round(r2, 4),
        }
        fitted_models[name] = pipe
        print(f"[DS Benchmark] {name:<30} | Test MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.4f}")

    best_name = min(benchmarks, key=lambda k: benchmarks[k]["test_mae"])
    best_pipe = fitted_models[best_name]
    print(f"[DS Benchmark] Selected best model: {best_name}")

    # Permutation Importance on held-out Test Set (model-agnostic & unbiased)
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    feat_importance = sorted(
        [
            {"feature": col, "mae_increase": round(float(imp), 4)}
            for col, imp in zip(feat.columns, perm.importances_mean)
        ],
        key=lambda x: x["mae_increase"],
        reverse=True,
    )

    # Generate predictions using the chronological Train-fitted winning model
    # (Test rows match reported Test MAE/RMSE/R2 identically)
    all_preds = np.clip(best_pipe.predict(feat), 0.0, None)
    pred_series = pd.Series(all_preds, index=df.index).round(2)
    resid_series = (pd.to_numeric(df["avg_pcu"], errors="coerce") - pred_series).round(2)
    split_series = pd.Series(np.where(test_mask, "test", "train"), index=df.index)

    metrics = {
        "target": "avg_pcu",
        "split_strategy": split_strategy,
        "train_dates": sorted(pd.Timestamp(d).date().isoformat() for d in train_dates),
        "test_dates": sorted(pd.Timestamp(d).date().isoformat() for d in test_dates),
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "features_used": list(feat.columns),
        "best_model": best_name,
        "benchmarks": benchmarks,
        "permutation_importance_test": feat_importance,
    }
    return pred_series, resid_series, split_series, metrics


def enrich_with_ds_models(input_parquet: str | Path, output_parquet: str | Path) -> pd.DataFrame:
    """
    Read the joined hourly traffic table from Person 1, compute anomaly scores,
    spatial-temporal cluster labels, and supervised PCU predictions, then export
    the final analytics mart and model evaluation metrics JSON.
    """
    df = pd.read_parquet(input_parquet)
    output_path = Path(output_parquet)

    if df.empty:
        print("[DS Models Warning] Input DataFrame is empty. Exporting empty schema.")
        df["anomaly_score"] = pd.Series(dtype="float64")
        df["rain_impact_pct"] = pd.Series(dtype="float64")
        df["cluster_group"] = pd.Series(dtype="str")
        df["predicted_pcu"] = pd.Series(dtype="float64")
        df["pcu_residual"] = pd.Series(dtype="float64")
        df["model_split"] = pd.Series(dtype="str")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        return df

    df["camera_id"] = df["camera_id"].astype(str)

    # Guard against whiteout/blackout sensor frames skewing glare & PCU metrics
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
    sil_score = None

    if n_clusters >= 2:
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(cam_features[feature_cols])
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cam_features["cluster_id"] = kmeans.fit_predict(x_scaled)

        if len(cam_features) > n_clusters:
            sil_score = round(float(silhouette_score(x_scaled, cam_features["cluster_id"])), 4)
            print(f"[DS Clustering] K={n_clusters} Silhouette Score: {sil_score:.4f}")

        centroids_df = pd.DataFrame(kmeans.cluster_centers_, columns=feature_cols)
        cluster_label_map = assign_dynamic_cluster_labels(centroids_df)
    else:
        cam_features["cluster_id"] = 0
        cluster_label_map = {0: "Baseline / Moderate Secondary Roads"}

    cam_features["cluster_group"] = cam_features["cluster_id"].map(cluster_label_map)

    cluster_summary = {}
    for grp, gdf in cam_features.groupby("cluster_group"):
        cluster_summary[str(grp)] = {
            "camera_count": int(len(gdf)),
            **{col: round(float(gdf[col].mean()), 2) for col in feature_cols},
        }

    # Merge camera-level insights back into the main hourly analytics table
    df_enriched = df.merge(
        cam_features[["camera_id", "rain_impact_pct", "cluster_group"]],
        on="camera_id",
        how="left",
    )

    # 4. Supervised Learning: Benchmark & Predict Hourly Traffic Congestion (avg_pcu)
    pred_pcu, resid_pcu, model_split, reg_metrics = _train_and_benchmark_pcu_models(df_enriched)
    df_enriched["predicted_pcu"] = pred_pcu
    df_enriched["pcu_residual"] = resid_pcu
    df_enriched["model_split"] = model_split

    # Save enriched analytics mart & evaluation metrics JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_enriched.to_parquet(output_path, index=False)

    metrics_path = output_path.parent / "model_metrics.json"
    report = {
        "clustering": {
            "n_clusters": int(n_clusters),
            "silhouette_score": sil_score,
            "cluster_summary": cluster_summary,
        },
        "supervised_regression": reg_metrics,
    }
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[DS Models] Enriched {len(df_enriched)} rows saved to {output_path}")
    print(f"[DS Models] Evaluation metrics saved to {metrics_path}")
    return df_enriched