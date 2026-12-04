# ==============================================================================
# File: src/p1_de_scraping/fetch_weather_api.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Responsibility:
#   1. Build 'data/staging/image_manifest.parquet' only if missing/empty and
#      raw CCTV images exist locally.
#   2. Fetch historical hourly weather (precipitation, temperature) and modeled
#      PM2.5 from Open-Meteo Archive & Air Quality APIs across all cameras using
#      rounded spatial grid batching + disk caching.
#   3. Save hourly weather table to 'data/staging/weather_events.parquet'.
# ==============================================================================

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
TIMEZONE = "Asia/Bangkok"

_ID_CANDIDATES = ("camera_id", "cam_id", "id")
_LAT_CANDIDATES = ("lat", "latitude")
_LON_CANDIDATES = ("lon", "lng", "longitude")

GRID_DECIMALS = 2          # ~1.1 km grid deduplication (Open-Meteo grid is ~9-11 km)
BATCH_SIZE = 25            # multi-location batch size per HTTP request
REQUEST_PAUSE_S = 0.5
FILENAME_PATTERN = re.compile(r"^(\d+)_.*_(\d{8})_(\d{6})$")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


def _pick_column(df: pd.DataFrame, candidates: tuple[str, ...], label: str) -> str:
    """Return the first matching column name from candidates (case-insensitive fallback)."""
    for col in candidates:
        if col in df.columns:
            return col
    lower_map = {c.lower(): c for c in df.columns}
    for col in candidates:
        if col.lower() in lower_map:
            return lower_map[col.lower()]
    raise KeyError(f"Cannot find {label} column. Tried {candidates}, found {list(df.columns)}.")


def build_image_manifest(raw_images_dir: Path, output_parquet: Path) -> pd.DataFrame:
    """
    Scan 'data/cctv_images/' and build 'data/staging/image_manifest.parquet'.
    Preserves existing non-empty manifest so machines without raw images do not
    overwrite Person 2's manifest.
    """
    if output_parquet.exists() and output_parquet.stat().st_size > 0:
        try:
            df_existing = pd.read_parquet(output_parquet)
            if not df_existing.empty:
                print(f"[Manifest] Reusing existing manifest ({len(df_existing)} rows): {output_parquet}")
                return df_existing
        except Exception:
            pass

    if not raw_images_dir.exists():
        print(f"[Manifest Info] '{raw_images_dir}' not found locally; skipping manifest rebuild.")
        return pd.DataFrame(columns=["image_name", "camera_id", "file_path", "captured_at"])

    records = []
    for img_path in raw_images_dir.rglob("*"):
        if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTENSIONS:
            continue

        match = FILENAME_PATTERN.match(img_path.stem)
        if match:
            cam_id, ymd_str, hms_str = match.groups()
            captured_at = datetime.strptime(f"{ymd_str}_{hms_str}", "%Y%m%d_%H%M%S")
        else:
            cam_id = img_path.parent.name
            captured_at = pd.NaT

        records.append({
            "image_name": img_path.name,
            "camera_id": str(cam_id),
            "file_path": str(img_path.resolve()),
            "captured_at": captured_at,
        })

    df_manifest = pd.DataFrame(records).dropna(subset=["captured_at"])
    df_manifest = df_manifest.sort_values(["camera_id", "captured_at"]).reset_index(drop=True)

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_manifest.to_parquet(output_parquet, index=False)
    print(f"[Manifest] Indexed {len(df_manifest)} valid images across {df_manifest['camera_id'].nunique()} cameras.")
    return df_manifest


def _cached_open_meteo_batch(
    url: str,
    points: list[tuple[float, float]],
    hourly_vars: str,
    start_date: str,
    end_date: str,
    cache_dir: Path,
    retries: int = 5,
) -> dict[tuple[float, float], dict]:
    """Fetch Open-Meteo hourly JSON for a batch of rounded (lat, lon) points with disk cache."""
    params = {
        "latitude": ",".join(f"{lat:.{GRID_DECIMALS}f}" for lat, _ in points),
        "longitude": ",".join(f"{lon:.{GRID_DECIMALS}f}" for _, lon in points),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": hourly_vars,
        "timezone": TIMEZONE,
    }
    cache_key = hashlib.md5((url + json.dumps(params, sort_keys=True)).encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"{cache_key}.json"

    body = None
    if cache_file.exists():
        try:
            body = json.loads(cache_file.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            cache_file.unlink(missing_ok=True)

    if body is None:
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                resp = requests.get(url, params=params, timeout=60)
                if resp.status_code == 429 or resp.status_code >= 500:
                    wait = 2 ** (attempt + 1)
                    print(f"[Open-Meteo] HTTP {resp.status_code}; retrying in {wait}s...")
                    last_err = requests.HTTPError(f"HTTP {resp.status_code}")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                body = resp.json()
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(body), encoding="utf-8")
                time.sleep(REQUEST_PAUSE_S)
                break
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                time.sleep(2 ** attempt)
        if body is None:
            raise RuntimeError(f"Open-Meteo request failed for {url}: {last_err}")

    items = body if isinstance(body, list) else [body]
    if len(items) != len(points):
        raise RuntimeError(f"Expected {len(points)} locations from {url}, got {len(items)}.")

    return {pt: item.get("hourly", {}) for pt, item in zip(points, items)}


def fetch_hourly_weather_for_cameras(
    dim_cameras_parquet: Path,
    output_parquet: Path,
    start_date: str = "2026-08-24",
    end_date: str = "2026-09-02",
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Query Open-Meteo Archive API (precipitation, temperature_2m) and Air Quality API (pm2_5)
    across all cameras, deduplicated onto a rounded spatial grid with disk caching.
    Output Schema:
      - camera_id (str)
      - hour_bucket (timestamp)
      - rain_mm (float)
      - temperature (float)
      - flood_risk_flag (bool)
      - pm25_level (float)
    """
    dim_cameras_parquet = Path(dim_cameras_parquet)
    output_parquet = Path(output_parquet)

    if not dim_cameras_parquet.exists() or dim_cameras_parquet.stat().st_size == 0:
        print("[Weather API] Waiting for dim_cameras.parquet from Person 3.")
        return pd.DataFrame()

    cache_dir = Path(cache_dir) if cache_dir else output_parquet.parent.parent / "cache" / "open_meteo"

    cams = pd.read_parquet(dim_cameras_parquet)
    id_col = _pick_column(cams, _ID_CANDIDATES, "camera id")
    lat_col = _pick_column(cams, _LAT_CANDIDATES, "latitude")
    lon_col = _pick_column(cams, _LON_CANDIDATES, "longitude")

    cams = cams[[id_col, lat_col, lon_col]].rename(
        columns={id_col: "camera_id", lat_col: "lat", lon_col: "lon"}
    )
    cams["camera_id"] = cams["camera_id"].astype(str).str.strip()
    cams["lat"] = cams["lat"].astype(float)
    cams["lon"] = cams["lon"].astype(float)
    cams = cams.dropna(subset=["lat", "lon"]).drop_duplicates("camera_id").reset_index(drop=True)

    cams["grid_pt"] = list(
        zip(cams["lat"].round(GRID_DECIMALS), cams["lon"].round(GRID_DECIMALS))
    )
    unique_pts = list(dict.fromkeys(cams["grid_pt"].tolist()))
    print(f"[Weather] Fetching {start_date}..{end_date} for {len(cams)} cameras ({len(unique_pts)} grid points)...")

    weather_by_pt: dict[tuple[float, float], dict] = {}
    air_by_pt: dict[tuple[float, float], dict] = {}

    for i in range(0, len(unique_pts), BATCH_SIZE):
        batch = unique_pts[i : i + BATCH_SIZE]
        weather_by_pt.update(
            _cached_open_meteo_batch(
                WEATHER_URL, batch, "precipitation,temperature_2m", start_date, end_date, cache_dir
            )
        )
        try:
            air_by_pt.update(
                _cached_open_meteo_batch(
                    AIR_URL, batch, "pm2_5", start_date, end_date, cache_dir
                )
            )
        except Exception as exc:
            print(f"[Air Quality Warning] Batch {i // BATCH_SIZE + 1} failed ({exc}); using fallback PM2.5.")

    frames: list[pd.DataFrame] = []
    for row in cams.itertuples():
        w_hourly = weather_by_pt.get(row.grid_pt, {})
        times = pd.to_datetime(w_hourly.get("time", []))
        if len(times) == 0:
            continue

        rains = pd.to_numeric(pd.Series(w_hourly.get("precipitation", [])), errors="coerce").fillna(0.0).clip(lower=0.0)
        temps = pd.to_numeric(pd.Series(w_hourly.get("temperature_2m", [])), errors="coerce").ffill().bfill().fillna(30.0)

        a_hourly = air_by_pt.get(row.grid_pt, {})
        if a_hourly.get("time") and a_hourly.get("pm2_5"):
            air_series = pd.Series(
                pd.to_numeric(a_hourly["pm2_5"], errors="coerce"),
                index=pd.to_datetime(a_hourly["time"]),
            )
            pm25 = air_series.reindex(times).ffill().bfill().fillna(25.0).to_numpy(dtype=float)
        else:
            pm25 = pd.Series(25.0, index=range(len(times))).to_numpy(dtype=float)

        frames.append(
            pd.DataFrame({
                "camera_id": str(row.camera_id),
                "hour_bucket": times,
                "rain_mm": rains.to_numpy(dtype=float),
                "temperature": temps.to_numpy(dtype=float),
                "flood_risk_flag": (rains >= 10.0).to_numpy(dtype=bool),
                "pm25_level": pm25,
            })
        )

    if frames:
        df_weather = pd.concat(frames, ignore_index=True)
    else:
        df_weather = pd.DataFrame(
            columns=["camera_id", "hour_bucket", "rain_mm", "temperature", "flood_risk_flag", "pm25_level"]
        )

    df_weather["camera_id"] = df_weather["camera_id"].astype(str)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_weather.to_parquet(output_parquet, index=False)
    print(f"[Weather] Saved {len(df_weather)} hourly records to {output_parquet}")
    return df_weather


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
    return "2026-08-24", "2026-09-02"


if __name__ == "__main__":
    data_dir = get_data_dir()
    staging_dir = data_dir / "staging"
    build_image_manifest(
        raw_images_dir=data_dir / "cctv_images",
        output_parquet=staging_dir / "image_manifest.parquet",
    )
    start_date, end_date = _resolve_date_window(staging_dir)
    fetch_hourly_weather_for_cameras(
        dim_cameras_parquet=staging_dir / "dim_cameras.parquet",
        output_parquet=staging_dir / "weather_events.parquet",
        start_date=start_date,
        end_date=end_date,
    )