# ==============================================================================
# File: src/p1_de_scraping/fetch_weather_api.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Responsibility:
#   1. Scan 'data/cctv_images/<camera_id>/' folders, parse exact timestamps from
#      filenames (<id>_<location>_<detail>_<YYYYMMDD>_<HHMMSS>.jpg), and save
#      'data/staging/image_manifest.parquet'.
#   2. Fetch historical hourly weather + PM2.5 (Open-Meteo) for all 100 cameras
#      and save 'data/staging/weather_events.parquet'.
#
# Timezone convention (whole project): every timestamp is NAIVE local time
# (Asia/Bangkok, UTC+7). Filenames are already local; Open-Meteo is asked for
# timezone=Asia/Bangkok, so hour buckets join cleanly with no offset math.
# ==============================================================================

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fetch_weather_api")

# --- Config -------------------------------------------------------------------
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
TIMEZONE = "Asia/Bangkok"
BATCH_SIZE = 20            # coordinates per API call
COORD_DECIMALS = 2         # ~1 km; cameras sharing a rounded point share one fetch
HEAVY_RAIN_MM_PER_HR = 7.6  # WMO "heavy rain" threshold (mm/hour)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# <camera_id>_<location>_<detail>_<YYYYMMDD>_<HHMMSS>.jpg
# Anchored on the tail so Thai location text (which may contain '_') can't break it.
_FILENAME_RE = re.compile(
    r"^(?P<cam>[^_]+)_.*_(?P<date>\d{8})_(?P<time>\d{6})\.(?:jpe?g|png)$",
    re.IGNORECASE | re.DOTALL,
)

# Accepted column names in dim_cameras.parquet (cctv_info.csv headers may vary)
_ID_CANDIDATES = ("camera_id", "cctv_id", "id", "cam_id")
_LAT_CANDIDATES = ("lat", "latitude")
_LON_CANDIDATES = ("lon", "lng", "long", "longitude")


def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


# ==============================================================================
# 1. Image manifest
# ==============================================================================
def build_image_manifest(raw_images_dir: Path, output_parquet: Path) -> pd.DataFrame:
    """
    Scan raw_images_dir recursively, parse camera_id + captured_at from filenames
    and save the manifest.

    OUTPUT SCHEMA (contract with Person 2):
      image_name (str), camera_id (str), file_path (str), captured_at (datetime)
    """
    raw_images_dir = Path(raw_images_dir)
    if not raw_images_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {raw_images_dir}")

    rows, skipped, folder_mismatch = [], [], 0
    for path in raw_images_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        m = _FILENAME_RE.match(path.name)
        if not m:
            skipped.append(path.name)
            continue
        try:
            captured_at = datetime.strptime(m["date"] + m["time"], "%Y%m%d%H%M%S")
        except ValueError:  # e.g. 20260231 or 256100
            skipped.append(path.name)
            continue
        if path.parent.name != m["cam"]:
            folder_mismatch += 1
        rows.append(
            {
                "image_name": path.name,
                "camera_id": m["cam"],
                "file_path": str(path.resolve()),
                "captured_at": captured_at,
            }
        )

    df = pd.DataFrame(rows, columns=["image_name", "camera_id", "file_path", "captured_at"])
    if df.empty:
        raise ValueError(f"No parsable images found under {raw_images_dir}")

    df["captured_at"] = pd.to_datetime(df["captured_at"])
    df = df.drop_duplicates(subset=["camera_id", "captured_at"]).sort_values(
        ["camera_id", "captured_at"], ignore_index=True
    )

    per_cam = df.groupby("camera_id").size()
    log.info(
        "Manifest: %d images, %d cameras, %d-%d images/camera, %s -> %s",
        len(df), per_cam.size, per_cam.min(), per_cam.max(),
        df["captured_at"].min(), df["captured_at"].max(),
    )
    if skipped:
        log.warning("Skipped %d files with unparsable names (e.g. %s)", len(skipped), skipped[:3])
    if folder_mismatch:
        log.warning("%d files sit in a folder that differs from their filename camera_id", folder_mismatch)

    output_parquet = Path(output_parquet)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    log.info("Saved %s", output_parquet)
    return df


# ==============================================================================
# 2. Weather + PM2.5
# ==============================================================================
def _get_json_cached(url: str, params: dict, cache_dir: Path, retries: int = 5) -> object:
    """GET with disk cache + exponential backoff on 429/5xx/network errors."""
    key = hashlib.md5((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    cache_file = cache_dir / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()
            data = resp.json()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data), encoding="utf-8")
            return data
        except (requests.RequestException, ValueError) as err:
            last_err = err
            wait = 2 ** attempt
            log.warning("Request failed (%s); retry %d/%d in %ds", err, attempt + 1, retries, wait)
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {url}: {last_err}")


def _fetch_grid(
    url: str,
    hourly_vars: list[str],
    points: list[tuple[float, float]],
    start_date: str,
    end_date: str,
    cache_dir: Path,
) -> pd.DataFrame:
    """Fetch hourly vars for many (lat, lon) points; returns a long DataFrame."""
    frames = []
    for i in range(0, len(points), BATCH_SIZE):
        batch = points[i : i + BATCH_SIZE]
        params = {
            "latitude": ",".join(str(lat) for lat, _ in batch),
            "longitude": ",".join(str(lon) for _, lon in batch),
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(hourly_vars),
            "timezone": TIMEZONE,
        }
        payload = _get_json_cached(url, params, cache_dir)
        results = payload if isinstance(payload, list) else [payload]  # 1 point -> dict
        if len(results) != len(batch):
            raise RuntimeError(f"Expected {len(batch)} results, got {len(results)}")

        for (lat, lon), res in zip(batch, results):
            df = pd.DataFrame(res["hourly"])
            df["hour_bucket"] = pd.to_datetime(df.pop("time"))
            df["lat_key"], df["lon_key"] = lat, lon
            frames.append(df)
        log.info("Fetched %d/%d points from %s", min(i + BATCH_SIZE, len(points)), len(points), url)
        time.sleep(0.5)  # be polite to the free API
    return pd.concat(frames, ignore_index=True)


def _pick_column(df: pd.DataFrame, candidates: tuple[str, ...], what: str) -> str:
    lowered = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    raise KeyError(f"dim_cameras has no {what} column. Looked for {candidates}; found {list(df.columns)}")


def fetch_hourly_weather_for_cameras(
    dim_cameras_parquet: Path,
    output_parquet: Path,
    start_date: str = "2026-08-24",
    end_date: str = "2026-09-02",
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Fetch hourly rain / temperature / PM2.5 for every camera and save the result.

    OUTPUT SCHEMA:
      camera_id (str), hour_bucket (datetime), rain_mm (float), temperature (float),
      flood_risk_flag (bool), pm25_level (float)

    NOTE on flood_risk_flag: here it is a heavy-rain proxy (rain_mm >= 7.6 mm/h).
    scrape_playwright.py can OR real flood-alert info into it later.
    """
    dim_cameras_parquet, output_parquet = Path(dim_cameras_parquet), Path(output_parquet)
    cache_dir = Path(cache_dir) if cache_dir else output_parquet.parent.parent / "cache" / "open_meteo"

    cams = pd.read_parquet(dim_cameras_parquet)
    id_col = _pick_column(cams, _ID_CANDIDATES, "camera id")
    lat_col = _pick_column(cams, _LAT_CANDIDATES, "latitude")
    lon_col = _pick_column(cams, _LON_CANDIDATES, "longitude")

    cams = cams[[id_col, lat_col, lon_col]].rename(
        columns={id_col: "camera_id", lat_col: "lat", lon_col: "lon"}
    )
    cams["camera_id"] = cams["camera_id"].astype(str)
    n_before = len(cams)
    cams = cams.dropna(subset=["lat", "lon"]).drop_duplicates("camera_id")
    if len(cams) < n_before:
        log.warning("Dropped %d camera rows with missing coords / duplicate ids", n_before - len(cams))

    # Open-Meteo grids are ~10-40 km, so many cameras share one data cell.
    # Fetch each unique rounded point once, then fan out to cameras.
    cams["lat_key"] = cams["lat"].astype(float).round(COORD_DECIMALS)
    cams["lon_key"] = cams["lon"].astype(float).round(COORD_DECIMALS)
    points = list(cams[["lat_key", "lon_key"]].drop_duplicates().itertuples(index=False, name=None))
    log.info("%d cameras -> %d unique API points", len(cams), len(points))

    weather = _fetch_grid(WEATHER_URL, ["precipitation", "temperature_2m"], points, start_date, end_date, cache_dir)
    try:
        air = _fetch_grid(AIR_URL, ["pm2_5"], points, start_date, end_date, cache_dir)
        grid = weather.merge(air, on=["lat_key", "lon_key", "hour_bucket"], how="left")
    except RuntimeError as err:  # keep the pipeline alive, but be loud about it
        log.warning("PM2.5 fetch failed, pm25_level will be NaN: %s", err)
        grid = weather.assign(pm2_5=float("nan"))

    out = cams[["camera_id", "lat_key", "lon_key"]].merge(grid, on=["lat_key", "lon_key"], how="left")
    out = out.rename(
        columns={"precipitation": "rain_mm", "temperature_2m": "temperature", "pm2_5": "pm25_level"}
    )
    out["flood_risk_flag"] = out["rain_mm"].fillna(0) >= HEAVY_RAIN_MM_PER_HR
    out = out[["camera_id", "hour_bucket", "rain_mm", "temperature", "flood_risk_flag", "pm25_level"]]
    out = out.sort_values(["camera_id", "hour_bucket"], ignore_index=True)

    log.info(
        "Weather table: %d rows | missing rain=%d, temp=%d, pm25=%d | heavy-rain hours=%d",
        len(out), out["rain_mm"].isna().sum(), out["temperature"].isna().sum(),
        out["pm25_level"].isna().sum(), int(out["flood_risk_flag"].sum()),
    )

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_parquet, index=False)
    log.info("Saved %s", output_parquet)
    return out


if __name__ == "__main__":
    data_dir = get_data_dir()
    manifest = build_image_manifest(
        data_dir / "cctv_images", data_dir / "staging" / "image_manifest.parquet"
    )
    # Fetch exactly the date window covered by the images (+/- nothing needed:
    # the API returns full local days).
    fetch_hourly_weather_for_cameras(
        data_dir / "staging" / "dim_cameras.parquet",
        data_dir / "staging" / "weather_events.parquet",
        start_date=manifest["captured_at"].min().date().isoformat(),
        end_date=manifest["captured_at"].max().date().isoformat(),
    )