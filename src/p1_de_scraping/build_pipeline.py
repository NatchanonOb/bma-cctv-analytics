# ==============================================================================
# File: src/p1_de_scraping/build_pipeline.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Responsibility:
#   - Execute Component 1 (Data Engineering): Data cleansing, timestamp rounding,
#     corrupted image filtering (blackout & whiteout), and relational joining via DuckDB.
#   - Integrate ground-station PM2.5 (OpenAQ) with Open-Meteo weather fallback.
#   - Trigger Person 2's Data Science enrichment module to produce the final
#     analytics mart ('data/mart/traffic_analytics.parquet').
# ==============================================================================

import sys
from pathlib import Path
import duckdb

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from p2_cv_ds.train_ds_models import enrich_with_ds_models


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


def run_end_to_end_de_pipeline() -> None:
    """
    Join staging tables (image_features, dim_cameras, weather_events, and optional
    pm25_stations) into an hourly aggregated dataset, filter out corrupted blackout
    and whiteout frames, and run DS models.
    """
    data_dir = get_data_dir()
    staging_dir = data_dir / "staging"
    mart_dir = data_dir / "mart"
    mart_dir.mkdir(parents=True, exist_ok=True)

    img_feat_file = staging_dir / "image_features.parquet"
    dim_cam_file = staging_dir / "dim_cameras.parquet"
    weather_file = staging_dir / "weather_events.parquet"
    pm25_file = staging_dir / "pm25_stations.parquet"

    _require_file(img_feat_file, "Run Person 2's extract_vision.py or pull image_features.parquet first.")
    _require_file(dim_cam_file, "Run Person 3's fetch_overpass_poi.py or pull dim_cameras.parquet first.")
    _require_file(weather_file, "Run Person 1's fetch_weather_api.py first.")

    img_feat_path = img_feat_file.as_posix()
    dim_cam_path = dim_cam_file.as_posix()
    weather_path = weather_file.as_posix()
    intermediate_mart_path = (mart_dir / "traffic_base.parquet").as_posix()
    final_mart_path = (mart_dir / "traffic_analytics.parquet").as_posix()

    has_pm25_stations = pm25_file.exists() and pm25_file.stat().st_size > 0
    if has_pm25_stations:
        pm25_path = pm25_file.as_posix()
        pm25_select = """
            COALESCE(p.pm25_station, w.pm25_level, 25.0) AS pm25_level,
            p.pm25_station_id,
            p.pm25_station_dist_km"""
        pm25_join = f"""
        LEFT JOIN read_parquet('{pm25_path}') p
            ON t.camera_id = CAST(p.camera_id AS VARCHAR)
            AND t.hour_bucket = CAST(p.hour_bucket AS TIMESTAMP)"""
        print("[DE Pipeline] Using measured ground-station PM2.5 (OpenAQ) with Open-Meteo fallback.")
    else:
        pm25_select = """
            COALESCE(w.pm25_level, 25.0) AS pm25_level"""
        pm25_join = ""
        print("[DE Pipeline Info] pm25_stations.parquet not found; using Open-Meteo pm25_level.")

    con = duckdb.connect(database=":memory:")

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
                hour_of_day,
                COUNT(*) AS frame_count,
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
            c.transit_dist_m,
            COALESCE(w.rain_mm, 0.0) AS rain_mm,
            COALESCE(w.temperature, 30.0) AS temperature,
            COALESCE(w.flood_risk_flag, FALSE) AS flood_risk_flag,{pm25_select}
        FROM hourly_traffic t
        LEFT JOIN read_parquet('{dim_cam_path}') c
            ON t.camera_id = CAST(c.camera_id AS VARCHAR)
        LEFT JOIN read_parquet('{weather_path}') w
            ON t.camera_id = CAST(w.camera_id AS VARCHAR)
            AND t.hour_bucket = CAST(w.hour_bucket AS TIMESTAMP){pm25_join}
    ) TO '{intermediate_mart_path}' (FORMAT PARQUET);
    """

    print("[DE Pipeline] Running DuckDB cleansing and relational integration...")
    con.execute(query)

    print("[DE Pipeline] Handing off to DS module for clustering & anomaly scoring...")
    enrich_with_ds_models(
        input_parquet=intermediate_mart_path,
        output_parquet=final_mart_path,
    )
    print(f"[DE Pipeline] Completed! Final mart saved to: {final_mart_path}")


if __name__ == "__main__":
    run_end_to_end_de_pipeline()