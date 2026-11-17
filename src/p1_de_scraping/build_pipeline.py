# ==============================================================================
# File: src/p1_de_scraping/build_pipeline.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Responsibility:
#   - Execute Component 1 (Data Engineering): Data cleansing, timestamp rounding,
#     corrupted image filtering, and relational joining via DuckDB.
#   - Trigger Person 2's Data Science enrichment module (`enrich_with_ds_models`)
#     to produce 'data/mart/traffic_analytics.parquet'.
# ==============================================================================

import sys
from pathlib import Path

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


def run_end_to_end_de_pipeline() -> None:
    """
    TODO (Person 1):
      1. Use DuckDB or Pandas to read staging tables:
         - 'data/staging/image_features.parquet' (from Person 2)
         - 'data/staging/dim_cameras.parquet' (from Person 3)
         - 'data/staging/weather_events.parquet' (from Person 1)
      2. Perform Data Cleansing:
         - Filter out corrupted/blackout camera frames (e.g., `brightness <= 10.0`).
         - Truncate `captured_at` to hourly buckets (`hour_bucket`) and extract `hour_of_day` (0-23).
      3. Aggregate image metrics by (`camera_id`, `hour_bucket`, `hour_of_day`) and LEFT JOIN
         with camera metadata and hourly weather data.
      4. Save intermediate table to 'data/mart/traffic_base.parquet' with columns:
         ['camera_id', 'hour_bucket', 'hour_of_day', 'frame_count', 'avg_pcu',
          'avg_car', 'avg_moto', 'avg_bus', 'avg_truck', 'avg_brightness', 'avg_glare',
          'lat', 'lon', 'district', 'poi_count_300m', 'transit_dist_m',
          'rain_mm', 'temperature', 'flood_risk_flag', 'pm25_level']
      5. Call `enrich_with_ds_models('data/mart/traffic_base.parquet', 'data/mart/traffic_analytics.parquet')`.
    """
    # TODO: Implement DuckDB / ETL pipeline logic here
    raise NotImplementedError("Person 1: Implement run_end_to_end_de_pipeline()")


if __name__ == "__main__":
    run_end_to_end_de_pipeline()