# ==============================================================================
# File: src/p3_bi_spatial/fetch_overpass_poi.py
# Owner: Person 3 (Spatial Analyst & BI Dashboard Lead)
# Responsibility:
#   - Load all 100 cameras from 'data/cctv_info.csv'.
#   - Clean missing/placeholder English location names ('connect BMAcctv' or NaN).
#   - Query OpenStreetMap Overpass API for urban POIs within 300m of each camera.
#   - Save master dimension table to 'data/staging/dim_cameras.parquet'.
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


def build_dim_cameras_from_csv(csv_path: Path, output_parquet: Path) -> pd.DataFrame:
    """
    TODO (Person 3):
      1. Read `csv_path` ('data/cctv_info.csv') containing the 100 BMA cameras.
      2. Convert `camera_id` to string so it matches folder names ('11', '18', '26', ...).
      3. Clean location names: Fallback to Thai `location` when `location_en` is NaN
         or equals 'connect BMAcctv'.
      4. Query OpenStreetMap Overpass API around each camera's (`latitude`, `longitude`)
         within a 300m radius to count surrounding POIs (amenities, shops, transit stations).
      5. Save the enriched DataFrame to `output_parquet` ('data/staging/dim_cameras.parquet').

    REQUIRED OUTPUT SCHEMA (Must match exact column names for Person 1 & 2):
      - camera_id (str)       : Camera ID as string
      - lat (float)           : Latitude
      - lon (float)           : Longitude
      - district (str)        : Cleaned location/district name
      - location_th (str)     : Original Thai location name
      - expected_images (int) : Image count from CSV
      - poi_count_300m (int)  : Number of POIs within 300m from Overpass API
      - transit_dist_m (float): Estimated distance to nearest transit node
    """
    # TODO: Implement CSV cleaning and Overpass API spatial enrichment here
    raise NotImplementedError("Person 3: Implement build_dim_cameras_from_csv()")


if __name__ == "__main__":
    data_dir = get_data_dir()
    # TODO (Person 3): Uncomment and run once implemented
    # build_dim_cameras_from_csv(data_dir / "cctv_info.csv", data_dir / "staging" / "dim_cameras.parquet")