# ==============================================================================
# File: src/p1_de_scraping/fetch_weather_api.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Responsibility:
#   1. Scan 'data/cctv_images/<camera_id>/' folders, parse exact timestamps from
#      filenames (<id>_<location>_<detail>_<YYYYMMDD>_<HHMMSS>.jpg), and save
#      'data/staging/image_manifest.parquet'.
#   2. Fetch historical hourly weather (Open-Meteo API) across all 100 cameras
#      and save 'data/staging/weather_events.parquet'.
# ==============================================================================

from pathlib import Path
import pandas as pd


def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


def build_image_manifest(raw_images_dir: Path, output_parquet: Path) -> pd.DataFrame:
    """
    TODO (Person 1):
      1. Recursively scan `raw_images_dir` ('data/cctv_images/').
      2. Parse `camera_id` and `captured_at` timestamp from each image filename:
         Format: <camera_id>_<location>_<location_detail>_<YYYYMMDD>_<HHMMSS>.jpg
         Example: 11_ใกล้ซอยราชวิถี-6-ถนนราชวิถี_รถมาจากอนุสาวรีย์ชัยสมรภูม_20260825_063509.jpg
      3. Save the resulting DataFrame to `output_parquet` ('data/staging/image_manifest.parquet').

    REQUIRED OUTPUT SCHEMA (Must match exact column names for Person 2):
      - image_name (str)      : Filename with extension
      - camera_id (str)       : Camera ID as string (e.g., '11', '18')
      - file_path (str)       : Full resolved file path to the image
      - captured_at (datetime): Parsed timestamp
    """
    # TODO: Implement manifest indexing logic here
    raise NotImplementedError("Person 1: Implement build_image_manifest()")


def fetch_hourly_weather_for_cameras(
    dim_cameras_parquet: Path,
    output_parquet: Path,
    start_date: str = "2026-08-24",
    end_date: str = "2026-09-02",
) -> pd.DataFrame:
    """
    TODO (Person 1):
      1. Read camera coordinates from `dim_cameras_parquet` ('data/staging/dim_cameras.parquet').
      2. Call historical weather / air quality APIs (e.g., Open-Meteo Archive API)
         for each camera's (lat, lon) between `start_date` and `end_date`.
      3. Save the resulting DataFrame to `output_parquet` ('data/staging/weather_events.parquet').

    REQUIRED OUTPUT SCHEMA:
      - camera_id (str)       : Camera ID as string
      - hour_bucket (datetime): Timestamp truncated to the hour
      - rain_mm (float)       : Hourly precipitation in mm
      - temperature (float)   : Hourly temperature in Celsius
      - flood_risk_flag (bool): True if heavy rain/flood alert is active
      - pm25_level (float)    : Hourly PM2.5 concentration
    """
    # TODO: Implement weather API fetching logic here
    raise NotImplementedError("Person 1: Implement fetch_hourly_weather_for_cameras()")


if __name__ == "__main__":
    data_dir = get_data_dir()
    # TODO (Person 1): Uncomment and run once implemented
    # build_image_manifest(data_dir / "cctv_images", data_dir / "staging" / "image_manifest.parquet")
    # fetch_hourly_weather_for_cameras(data_dir / "staging" / "dim_cameras.parquet", data_dir / "staging" / "weather_events.parquet")