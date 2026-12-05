# ==============================================================================
# File: src/p1_de_scraping/build_pipeline.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Responsibility:
#   - Execute Component 1 (Data Engineering) via DuckDB:
#     1. Filter out corrupted blackout (<=10) and whiteout (>=245) CCTV frames.
#     2. Aggregate CV features to hourly buckets per camera, adding quality flags
#        (low_coverage, light_condition) and calendar fields.
#     3. Relationally join all staging sources:
#          - image_features.parquet       (Person 2: YOLOv8 + OpenCV)
#          - dim_cameras.parquet          (Person 3: OSM POIs + transit distance)
#          - weather_events.parquet       (Person 1: aligned Open-Meteo rain + temp)
#          - pm25_stations.parquet        (Person 1: OpenAQ measured PM2.5 + fallback)
#          - camera_flood_context.parquet (Person 1: Playwright BMA flood sensors)
#     4. Verify schema/row integrity and export 'data/mart/traffic_base.parquet'.
#   - Trigger Person 2's Data Science enrichment module ('train_ds_models.py')
#     to produce 'data/mart/traffic_analytics.parquet' and 'data/mart/model_metrics.json'.
# ==============================================================================

from __future__ import annotations

import logging
import sys
from pathlib import Path

import duckdb
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from p2_cv_ds.train_ds_models import enrich_with_ds_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("build_pipeline")

MIN_IMAGES_PER_HOUR = 3  # hours with fewer valid frames are flagged low_coverage (kept, not dropped)


def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


def _require_file(path: Path, hint: str) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Required staging file missing: '{path}'. {hint}")


def _parquet_columns(con: duckdb.DuckDBPyConnection, parquet_posix: str) -> set[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{parquet_posix}')").fetchall()
    return {r[0] for r in rows}


def run_end_to_end_de_pipeline() -> pd.DataFrame:
    """
    Join all staging tables into an hourly analytics base table via DuckDB,
    verify data integrity, and invoke Person 2's DS modeling pipeline.
    """
    data_dir = get_data_dir()
    staging_dir = data_dir / "staging"
    mart_dir = data_dir / "mart"
    mart_dir.mkdir(parents=True, exist_ok=True)

    img_feat_file = staging_dir / "image_features.parquet"
    dim_cam_file = staging_dir / "dim_cameras.parquet"
    weather_file = staging_dir / "weather_events.parquet"
    pm25_file = staging_dir / "pm25_stations.parquet"
    flood_file = staging_dir / "camera_flood_context.parquet"

    _require_file(img_feat_file, "Run Person 2's extract_vision.py or pull image_features.parquet first.")
    _require_file(dim_cam_file, "Run Person 3's fetch_overpass_poi.py or pull dim_cameras.parquet first.")
    _require_file(weather_file, "Run Person 1's fetch_weather_api.py first.")

    img_feat_path = img_feat_file.as_posix()
    dim_cam_path = dim_cam_file.as_posix()
    weather_path = weather_file.as_posix()
    intermediate_mart_path = (mart_dir / "traffic_base.parquet").as_posix()
    final_mart_path = (mart_dir / "traffic_analytics.parquet").as_posix()

    con = duckdb.connect(database=":memory:")

    # Detect aligned rain columns from updated fetch_weather_api.py (graceful fallback if older schema)
    w_cols = _parquet_columns(con, weather_path)
    if {"rain_mm_hour", "rain_3h", "is_raining", "rain_level", "heavy_rain_flag"} <= w_cols:
        log.info("Using image-aligned Open-Meteo rain features (rain_mm_hour, rain_3h, rain_level).")
        weather_select = """
            COALESCE(w.rain_mm_hour, w.rain_mm, 0.0) AS rain_mm,
            COALESCE(w.rain_mm, 0.0) AS rain_mm_raw,
            COALESCE(w.rain_3h, w.rain_mm_hour, w.rain_mm, 0.0) AS rain_3h,
            COALESCE(w.is_raining, FALSE) AS is_raining,
            COALESCE(CAST(w.rain_level AS VARCHAR), 'dry') AS rain_level,
            COALESCE(w.heavy_rain_flag, FALSE) AS heavy_rain_flag,
            COALESCE(w.heavy_rain_flag, FALSE) AS flood_risk_flag,
            COALESCE(w.temperature, 30.0) AS temperature"""
    else:
        log.warning("weather_events.parquet uses legacy schema; re-run fetch_weather_api.py for aligned rain_mm_hour.")
        weather_select = """
            COALESCE(w.rain_mm, 0.0) AS rain_mm,
            COALESCE(w.rain_mm, 0.0) AS rain_mm_raw,
            COALESCE(w.rain_mm, 0.0) AS rain_3h,
            (COALESCE(w.rain_mm, 0.0) >= 0.5) AS is_raining,
            CASE
                WHEN COALESCE(w.rain_mm, 0.0) < 0.1 THEN 'dry'
                WHEN COALESCE(w.rain_mm, 0.0) < 0.5 THEN 'trace'
                WHEN COALESCE(w.rain_mm, 0.0) < 2.5 THEN 'light'
                WHEN COALESCE(w.rain_mm, 0.0) < 7.6 THEN 'moderate'
                ELSE 'heavy'
            END AS rain_level,
            COALESCE(w.flood_risk_flag, FALSE) AS heavy_rain_flag,
            COALESCE(w.flood_risk_flag, FALSE) AS flood_risk_flag,
            COALESCE(w.temperature, 30.0) AS temperature"""

    # Optional OpenAQ ground-station PM2.5 (fallback to Open-Meteo model PM2.5)
    has_pm25_stations = pm25_file.exists() and pm25_file.stat().st_size > 0
    if has_pm25_stations:
        pm25_path = pm25_file.as_posix()
        pm25_select = """
            COALESCE(p.pm25_station, w.pm25_level, 25.0) AS pm25_level,
            w.pm25_level AS pm25_model,
            p.pm25_station_id,
            p.pm25_station_dist_km"""
        pm25_join = f"""
        LEFT JOIN read_parquet('{pm25_path}') p
            ON t.camera_id = CAST(p.camera_id AS VARCHAR)
            AND t.hour_bucket = CAST(p.hour_bucket AS TIMESTAMP)"""
        log.info("Integrating OpenAQ measured PM2.5 with Open-Meteo fallback.")
    else:
        pm25_select = """
            COALESCE(w.pm25_level, 25.0) AS pm25_level,
            w.pm25_level AS pm25_model"""
        pm25_join = ""
        log.info("pm25_stations.parquet not found; using Open-Meteo pm25_level.")

    # Optional Playwright BMA flood sensor context (from scrape_playwright.py)
    has_flood_ctx = flood_file.exists() and flood_file.stat().st_size > 0
    if has_flood_ctx:
        flood_path = flood_file.as_posix()
        flood_select = """,
            f.flood_sensor_dist_m,
            f.nearest_flood_sensor,
            f.nearest_flood_sensor_name,
            f.nearest_flood_district,
            f.flood_sensors_500m,
            f.flood_sensors_1000m,
            (COALESCE(f.flood_sensors_500m, 0) > 0) AS near_flood_sensor_500m"""
        flood_join = f"""
        LEFT JOIN (
            SELECT DISTINCT ON (CAST(camera_id AS VARCHAR)) *
            FROM read_parquet('{flood_path}')
        ) f
            ON t.camera_id = CAST(f.camera_id AS VARCHAR)"""
        log.info("Integrating BMA flood sensor spatial context (camera_flood_context.parquet).")
    else:
        flood_select = ""
        flood_join = ""
        log.info("camera_flood_context.parquet not found; run scrape_playwright.py to include flood sensor features.")

    query = f"""
    COPY (
        WITH cleaned_images AS (
            SELECT
                CAST(camera_id AS VARCHAR) AS camera_id,
                date_trunc('hour', CAST(captured_at AS TIMESTAMP)) AS hour_bucket,
                EXTRACT('hour' FROM CAST(captured_at AS TIMESTAMP)) AS hour_of_day,
                pcu_density,
                car_count,
                motorcycle_count,
                bus_count,
                truck_count,
                brightness,
                wet_glare_score
            FROM read_parquet('{img_feat_path}')
            -- Data Quality Filter: remove broken blackout (<=10) and whiteout (>=245) camera frames
            WHERE brightness > 10.0 AND brightness < 245.0
        ),
        hourly_traffic AS (
            SELECT
                camera_id,
                hour_bucket,
                CAST(hour_of_day AS INTEGER) AS hour_of_day,
                COUNT(*) AS frame_count,
                (COUNT(*) < {MIN_IMAGES_PER_HOUR}) AS low_coverage,
                CASE
                    WHEN hour_of_day <= 7 THEN 'dawn'
                    WHEN hour_of_day <= 17 THEN 'day'
                    WHEN hour_of_day = 18 THEN 'dusk'
                    ELSE 'night'
                END AS light_condition,
                CAST(date_trunc('day', hour_bucket) AS DATE) AS date,
                CAST(EXTRACT('isodow' FROM hour_bucket) AS INTEGER) AS day_of_week,
                (EXTRACT('isodow' FROM hour_bucket) >= 6) AS is_weekend,
                ROUND(AVG(pcu_density), 2) AS avg_pcu,
                ROUND(AVG(car_count), 2) AS avg_car,
                ROUND(AVG(motorcycle_count), 2) AS avg_moto,
                ROUND(AVG(bus_count), 2) AS avg_bus,
                ROUND(AVG(truck_count), 2) AS avg_truck,
                ROUND(AVG(brightness), 2) AS avg_brightness,
                ROUND(AVG(wet_glare_score), 4) AS avg_glare
            FROM cleaned_images
            GROUP BY camera_id, hour_bucket, hour_of_day
        )
        SELECT
            t.*,
            c.lat,
            c.lon,
            c.district,
            c.location_th,
            c.poi_count_300m,
            c.transit_dist_m,{weather_select},{pm25_select}{flood_select}
        FROM hourly_traffic t
        LEFT JOIN (
            SELECT DISTINCT ON (CAST(camera_id AS VARCHAR)) *
            FROM read_parquet('{dim_cam_path}')
        ) c
            ON t.camera_id = CAST(c.camera_id AS VARCHAR)
        LEFT JOIN read_parquet('{weather_path}') w
            ON t.camera_id = CAST(w.camera_id AS VARCHAR)
            AND t.hour_bucket = CAST(w.hour_bucket AS TIMESTAMP){pm25_join}{flood_join}
        ORDER BY t.camera_id, t.hour_bucket
    ) TO '{intermediate_mart_path}' (FORMAT PARQUET);
    """

    log.info("Running DuckDB cleansing and relational integration...")
    con.execute(query)

    # Integrity checks on the base mart before DS enrichment
    base_df = pd.read_parquet(intermediate_mart_path)
    assert not base_df.duplicated(["camera_id", "hour_bucket"]).any(), "Duplicate (camera_id, hour_bucket) rows!"
    log.info(
        "Base mart: %d rows x %d cols | %d cameras | %s -> %s | low_coverage hours: %d",
        len(base_df), len(base_df.columns), base_df["camera_id"].nunique(),
        base_df["hour_bucket"].min(), base_df["hour_bucket"].max(),
        int(base_df["low_coverage"].sum()),
    )
    key_check = [c for c in ("avg_pcu", "lat", "poi_count_300m", "rain_mm", "temperature", "pm25_level", "flood_sensor_dist_m") if c in base_df.columns]
    null_report = {c: int(base_df[c].isna().sum()) for c in key_check}
    log.info("Base mart null check: %s", null_report)

    log.info("Handing off to DS module (train_ds_models.py)...")
    final_df = enrich_with_ds_models(
        input_parquet=intermediate_mart_path,
        output_parquet=final_mart_path,
    )
    log.info("Completed! Final analytics mart saved to: %s (%d rows x %d cols)", final_mart_path, *final_df.shape)
    return final_df


if __name__ == "__main__":
    run_end_to_end_de_pipeline()