# ==============================================================================
# File: src/p1_de_scraping/fetch_weather_api.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Responsibility:
#   1. Scan 'data/cctv_images/<camera_id>/' to build 'data/staging/image_manifest.parquet'
#      (preserves existing non-empty manifest on machines without raw images).
#   2. Fetch historical hourly weather + modeled PM2.5 (Open-Meteo) for all 100 cameras
#      using rounded spatial grid batching + disk caching.
#   3. Derive image-aligned rain features (rain_mm_hour via shift(-1), rain_3h,
#      is_raining, rain_level, heavy_rain_flag) and save 'data/staging/weather_events.parquet'.
#
# Timezone convention (whole project): every timestamp is NAIVE local time
# (Asia/Bangkok, UTC+7).
# ==============================================================================

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fetch_weather_api")

# --- Config -------------------------------------------------------------------
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
TIMEZONE = "Asia/Bangkok"
BATCH_SIZE = 20               # coordinates per API call
COORD_DECIMALS = 2            # ~1.1 km; cameras sharing a rounded point share one fetch
REQUEST_PAUSE_S = 0.5
HEAVY_RAIN_MM_PER_HR = 7.6    # WMO "heavy rain" threshold (mm/hour)
TRACE_MM = 0.1                # below this = dry (API resolution is 0.1 mm)
RAIN_MIN_MM = 0.5             # >= this counts as raining; 0.1-0.4 mm/h is model drizzle
RAIN_LEVEL_BINS = [-np.inf, TRACE_MM, RAIN_MIN_MM, 2.5, HEAVY_RAIN_MM_PER_HR, np.inf]
RAIN_LEVEL_LABELS = ["dry", "trace", "light", "moderate", "heavy"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# <camera_id>_<location>_<detail>_<YYYYMMDD>_<HHMMSS>.jpg
_FILENAME_RE = re.compile(
    r"^(?P<cam>[^_]+)_.*_(?P<date>\d{8})_(?P<time>\d{6})\.(?:jpe?g|png)$",
    re.IGNORECASE | re.DOTALL,
)

# Accepted column names in dim_cameras.parquet (imported by sibling P1 scripts)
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


def _pick_column(df: pd.DataFrame, candidates: tuple[str, ...], what: str) -> str:
    lowered = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    raise KeyError(f"dim_cameras has no {what} column. Looked for {candidates}; found {list(df.columns)}")


# ==============================================================================
# 1. Image manifest
# ==============================================================================
def build_image_manifest(
    raw_images_dir: Path,
    output_parquet: Path,
    force: bool = False,
) -> pd.DataFrame:
    """
    Scan raw_images_dir recursively, parse camera_id + captured_at from filenames,
    and save 'data/staging/image_manifest.parquet'.
    Preserves an existing non-empty manifest unless force=True so teammates without
    local raw images do not overwrite it.
    """
    raw_images_dir = Path(raw_images_dir)
    output_parquet = Path(output_parquet)

    if not force and output_parquet.exists() and output_parquet.stat().st_size > 0:
        try:
            existing = pd.read_parquet(output_parquet)
            if not existing.empty:
                log.info("Reusing existing manifest (%d rows): %s", len(existing), output_parquet)
                return existing
        except Exception:
            pass

    if not raw_images_dir.exists():
        log.warning("Raw image folder not found locally (%s); skipping manifest rebuild.", raw_images_dir)
        return pd.DataFrame(columns=["image_name", "camera_id", "file_path", "captured_at"])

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
        except ValueError:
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

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    log.info("Saved %s", output_parquet)
    return df


# ==============================================================================
# 2. Weather + modeled PM2.5
# ==============================================================================
def _get_json_cached(url: str, params: dict, cache_dir: Path, retries: int = 5) -> object:
    """GET with disk cache + exponential backoff on 429/5xx/network errors."""
    key = hashlib.md5((url + json.dumps(params, sort_keys=True)).encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"{key}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            cache_file.unlink(missing_ok=True)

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
            time.sleep(REQUEST_PAUSE_S)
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
        results = payload if isinstance(payload, list) else [payload]
        if len(results) != len(batch):
            raise RuntimeError(f"Expected {len(batch)} results, got {len(results)}")

        for (lat, lon), res in zip(batch, results):
            df = pd.DataFrame(res["hourly"])
            df["hour_bucket"] = pd.to_datetime(df.pop("time"))
            df["lat_key"], df["lon_key"] = lat, lon
            frames.append(df)
        log.info("Fetched %d/%d points from %s", min(i + BATCH_SIZE, len(points)), len(points), url)
    return pd.concat(frames, ignore_index=True)


def add_rain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive image-aligned rain features. Needs one row per camera per consecutive hour.

    Open-Meteo labels hourly precipitation with the END of the hour (the value at
    13:00 is the sum over 12:00-13:00). An image taken at 13:20 belongs to 13:00-14:00,
    i.e. the value labelled 14:00:
      rain_mm_hour     rain that fell during [hour_bucket, hour_bucket + 1h) (= next label)
      rain_3h          rain_mm_hour summed over this hour and the 2 before it (wet-road memory)
      is_raining       rain_mm_hour >= 0.5 mm (trace 0.1-0.4 mm excluded)
      rain_level       dry (<0.1) / trace (<0.5) / light (<2.5) / moderate (<7.6) / heavy (>=7.6)
      heavy_rain_flag  rain_mm_hour >= 7.6 mm (WMO heavy rain threshold)
      flood_risk_flag  backward-compatible alias of heavy_rain_flag
    """
    df = df.sort_values(["camera_id", "hour_bucket"], ignore_index=True)
    df["rain_mm_hour"] = df.groupby("camera_id")["rain_mm"].shift(-1)
    df["rain_3h"] = df.groupby("camera_id")["rain_mm_hour"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    )
    r = df["rain_mm_hour"]
    df["is_raining"] = r >= RAIN_MIN_MM
    df["heavy_rain_flag"] = r >= HEAVY_RAIN_MM_PER_HR
    df["flood_risk_flag"] = df["heavy_rain_flag"]
    df["rain_level"] = pd.cut(
        r, bins=RAIN_LEVEL_BINS, labels=RAIN_LEVEL_LABELS, right=False
    ).astype(object)
    return df


def fetch_hourly_weather_for_cameras(
    dim_cameras_parquet: Path,
    output_parquet: Path,
    start_date: str = "2026-08-24",
    end_date: str = "2026-09-02",
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Fetch hourly rain / temperature / modeled PM2.5 for every camera and save
    'data/staging/weather_events.parquet'.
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
    cams["camera_id"] = cams["camera_id"].astype(str).str.strip()
    n_before = len(cams)
    cams = cams.dropna(subset=["lat", "lon"]).drop_duplicates("camera_id")
    if len(cams) < n_before:
        log.warning("Dropped %d camera rows with missing coords / duplicate ids", n_before - len(cams))

    cams["lat_key"] = cams["lat"].astype(float).round(COORD_DECIMALS)
    cams["lon_key"] = cams["lon"].astype(float).round(COORD_DECIMALS)
    points = list(cams[["lat_key", "lon_key"]].drop_duplicates().itertuples(index=False, name=None))
    log.info("%d cameras -> %d unique API points (%s..%s)", len(cams), len(points), start_date, end_date)

    weather = _fetch_grid(WEATHER_URL, ["precipitation", "temperature_2m"], points, start_date, end_date, cache_dir)
    try:
        air = _fetch_grid(AIR_URL, ["pm2_5"], points, start_date, end_date, cache_dir)
        grid = weather.merge(air, on=["lat_key", "lon_key", "hour_bucket"], how="left")
    except RuntimeError as err:
        log.warning("PM2.5 fetch failed, pm25_level will be NaN: %s", err)
        grid = weather.assign(pm2_5=float("nan"))

    out = cams[["camera_id", "lat_key", "lon_key"]].merge(grid, on=["lat_key", "lon_key"], how="left")
    out = out.rename(
        columns={"precipitation": "rain_mm", "temperature_2m": "temperature", "pm2_5": "pm25_level"}
    )
    out = add_rain_features(out)
    out = out[
        [
            "camera_id", "hour_bucket", "rain_mm", "rain_mm_hour", "rain_3h",
            "is_raining", "rain_level", "heavy_rain_flag", "flood_risk_flag",
            "temperature", "pm25_level",
        ]
    ]

    log.info(
        "Weather table: %d rows | missing rain=%d, temp=%d, pm25=%d | raining=%.1f%%, heavy=%d | levels: %s",
        len(out), int(out["rain_mm"].isna().sum()), int(out["temperature"].isna().sum()),
        int(out["pm25_level"].isna().sum()), 100 * out["is_raining"].mean(),
        int(out["heavy_rain_flag"].sum()), out["rain_level"].value_counts().to_dict(),
    )

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_parquet, index=False)
    log.info("Saved %s", output_parquet)
    return out


def _resolve_date_window(staging_dir: Path) -> tuple[str, str]:
    """Derive exact [start_date, end_date] from manifest or extracted features."""
    for fname in ("image_manifest.parquet", "image_features.parquet"):
        p = staging_dir / fname
        if p.exists() and p.stat().st_size > 0:
            try:
                df = pd.read_parquet(p, columns=["captured_at"]).dropna()
                if not df.empty:
                    ts = pd.to_datetime(df["captured_at"])
                    return ts.min().date().isoformat(), ts.max().date().isoformat()
            except Exception:
                pass
    log.warning("No manifest/features found; using default window 2026-08-24..2026-09-02")
    return "2026-08-24", "2026-09-02"


if __name__ == "__main__":
    data_dir = get_data_dir()
    staging_dir = data_dir / "staging"
    build_image_manifest(
        data_dir / "cctv_images",
        staging_dir / "image_manifest.parquet",
    )
    start_date, end_date = _resolve_date_window(staging_dir)
    fetch_hourly_weather_for_cameras(
        staging_dir / "dim_cameras.parquet",
        staging_dir / "weather_events.parquet",
        start_date=start_date,
        end_date=end_date,
    )