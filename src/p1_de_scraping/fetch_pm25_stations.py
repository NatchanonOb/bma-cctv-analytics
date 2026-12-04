# ==============================================================================
# File: src/p1_de_scraping/fetch_pm25_stations.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Responsibility:
#   Fetch MEASURED hourly PM2.5 from ground stations (OpenAQ API v3, which
#   re-publishes Thailand's Pollution Control Department / Air4Thai monitors)
#   and assign every camera the PM2.5 of its nearest station.
#
# Why OpenAQ and not Air4Thai directly: Air4Thai's history endpoint only keeps
# the most recent weeks/months, so late-Aug 2026 data is likely gone by now.
#
# Needs a FREE API key: https://explore.openaq.org/register
#   macOS/Linux: export OPENAQ_API_KEY="your-key"
#   PowerShell:  $env:OPENAQ_API_KEY="your-key"
#   or put OPENAQ_API_KEY=your-key in a .env file at the repo root (git-ignore it!)
#
# Outputs:
#   data/staging/pm25_stations.parquet      (camera x hour)
#       camera_id (str), hour_bucket (datetime), pm25_station (float),
#       pm25_station_id (str), pm25_station_dist_km (float)
#   data/staging/pm25_station_meta.parquet  (one row per station used)
#
# Timestamps: naive local time (Asia/Bangkok), same convention as the rest of
# the project. hour_bucket = START of the averaging hour.
# ==============================================================================

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from fetch_weather_api import (  # same folder; reuses tested helpers
    _ID_CANDIDATES,
    _LAT_CANDIDATES,
    _LON_CANDIDATES,
    TIMEZONE,
    _pick_column,
    get_data_dir,
)

log = logging.getLogger("fetch_pm25_stations")

# --- Config -------------------------------------------------------------------
OPENAQ_BASE = "https://api.openaq.org/v3"
BBOX_PAD_DEG = 0.15       # search area = cameras' bounding box + padding (~16 km)
MAX_STATION_KM = 15.0     # cameras farther than this from any station get NaN
MIN_COVERAGE = 0.5        # drop stations with valid data in < 50% of the window hours
REQUEST_PAUSE_S = 1.1     # free key allows 60 requests/minute
PAGE_LIMIT = 1000
MAX_5XX_RETRIES = 3       # fail fast on broken sensors returning persistent HTTP 500


# ==============================================================================
# API access
# ==============================================================================
def load_api_key(data_dir: Path) -> str:
    key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if key:
        return key
    for env_file in (data_dir.parent / ".env", Path(".env")):
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                name, _, val = line.partition("=")
                if name.strip() == "OPENAQ_API_KEY" and val.strip():
                    return val.strip().strip("\"'")
    raise RuntimeError(
        "OPENAQ_API_KEY not found. Register free at https://explore.openaq.org/register, then "
        'run: export OPENAQ_API_KEY="your-key"  (or add it to a .env file at the repo root).'
    )


def _get(path: str, params: dict, api_key: str, cache_dir: Path, retries: int = 5) -> dict:
    """GET with disk cache (key excluded from the cache hash) and backoff."""
    ckey = hashlib.md5((path + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    cache_file = cache_dir / f"{ckey}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            cache_file.unlink(missing_ok=True)

    last_err: Exception | None = None
    server_err_count = 0
    for attempt in range(retries):
        try:
            resp = requests.get(
                OPENAQ_BASE + path, params=params, headers={"X-API-Key": api_key}, timeout=60
            )
            if resp.status_code in (401, 403):
                raise PermissionError(f"OpenAQ rejected the API key (HTTP {resp.status_code}).")
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = requests.HTTPError(f"HTTP {resp.status_code}")
                if resp.status_code >= 500:
                    server_err_count += 1
                    if server_err_count >= MAX_5XX_RETRIES:
                        log.warning(
                            "HTTP %s on %s after %d attempts; giving up on this endpoint.",
                            resp.status_code, path, server_err_count,
                        )
                        break
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after and retry_after.isdigit() else 2 ** (attempt + 1)
                log.warning("HTTP %s on %s; sleeping %ds", resp.status_code, path, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(REQUEST_PAUSE_S)
            return data
        except PermissionError:
            raise
        except (requests.RequestException, ValueError) as err:
            last_err = err
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Giving up on {path}: {last_err}")


def find_pm25_stations(bbox: tuple[float, float, float, float], api_key: str, cache_dir: Path) -> pd.DataFrame:
    """List reference-grade locations with a PM2.5 sensor inside bbox (minLon,minLat,maxLon,maxLat)."""
    rows, skipped_lowcost, page = [], 0, 1
    while True:
        data = _get(
            "/locations",
            {"bbox": ",".join(f"{v:.4f}" for v in bbox), "parameters_id": 2, "limit": PAGE_LIMIT, "page": page},
            api_key, cache_dir,
        )
        results = data.get("results", [])
        for loc in results:
            if loc.get("isMonitor") is False:  # keep reference monitors; skip low-cost sensors
                skipped_lowcost += 1
                continue
            sensor = next(
                (s for s in loc.get("sensors", []) if (s.get("parameter") or {}).get("name") == "pm25"),
                None,
            )
            coords = loc.get("coordinates") or {}
            if sensor is None or coords.get("latitude") is None:
                continue
            rows.append(
                {
                    "station_id": str(loc["id"]),
                    "station_name": loc.get("name"),
                    "lat": float(coords["latitude"]),
                    "lon": float(coords["longitude"]),
                    "provider": (loc.get("provider") or {}).get("name"),
                    "sensor_id": sensor["id"],
                }
            )
        if len(results) < PAGE_LIMIT:
            break
        page += 1
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates("station_id").reset_index(drop=True)
    log.info("Found %d PM2.5 stations in bbox (skipped %d low-cost sensors)", len(df), skipped_lowcost)
    return df


def fetch_station_hours(
    sensor_id: int, start_utc: str, end_utc: str, api_key: str, cache_dir: Path
) -> pd.Series:
    """Hourly PM2.5 for one sensor -> Series indexed by local naive hour start."""
    vals, page = [], 1
    while True:
        data = _get(
            f"/sensors/{sensor_id}/hours",
            {"datetime_from": start_utc, "datetime_to": end_utc, "limit": PAGE_LIMIT, "page": page},
            api_key, cache_dir,
        )
        results = data.get("results", [])
        for r in results:
            ts = ((r.get("period") or {}).get("datetimeFrom") or {}).get("utc")
            if ts is not None and r.get("value") is not None:
                vals.append((ts, r["value"]))
        if len(results) < PAGE_LIMIT:
            break
        page += 1
    if not vals:
        return pd.Series(dtype=float)

    df = pd.DataFrame(vals, columns=["ts", "value"])
    df["hour_bucket"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(TIMEZONE).dt.tz_localize(None).dt.floor("h")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df.loc[(df["value"] < 0) | (df["value"] > 1000), "value"] = np.nan  # sentinels / sensor faults
    return df.dropna(subset=["value"]).groupby("hour_bucket")["value"].mean()


# ==============================================================================
# Camera <-> station assignment
# ==============================================================================
def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def assign_to_cameras(cams: pd.DataFrame, stations: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    """
    For each camera: PM2.5 of the nearest station; hours missing there are filled
    from the next-nearest station (within MAX_STATION_KM). The station that
    actually supplied each hour is recorded, so fallbacks stay transparent.
    """
    dist = _haversine_km(
        cams["lat"].to_numpy()[:, None], cams["lon"].to_numpy()[:, None],
        stations["lat"].to_numpy()[None, :], stations["lon"].to_numpy()[None, :],
    )  # (n_cameras, n_stations)
    ids = stations["station_id"].tolist()
    frames = []
    for i, cam_id in enumerate(cams["camera_id"]):
        order = [j for j in np.argsort(dist[i]) if dist[i, j] <= MAX_STATION_KM]
        vals = pd.Series(np.nan, index=wide.index)
        src = pd.Series([None] * len(wide), index=wide.index, dtype=object)
        for j in order:
            col = wide[ids[j]]
            fill = vals.isna() & col.notna()
            vals[fill] = col[fill]
            src[fill] = ids[j]
        d_by_id = {ids[j]: round(float(dist[i, j]), 2) for j in order}
        frames.append(
            pd.DataFrame(
                {
                    "camera_id": cam_id,
                    "hour_bucket": wide.index,
                    "pm25_station": vals.to_numpy(),
                    "pm25_station_id": src.to_numpy(),
                    "pm25_station_dist_km": src.map(d_by_id).to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# ==============================================================================
# Orchestration
# ==============================================================================
def fetch_station_pm25_for_cameras(
    dim_cameras_parquet: Path,
    output_parquet: Path,
    meta_parquet: Path,
    start_date: str,
    end_date: str,
    api_key: str,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    output_parquet, meta_parquet = Path(output_parquet), Path(meta_parquet)
    cache_dir = Path(cache_dir) if cache_dir else output_parquet.parent.parent / "cache" / "openaq"

    cams = pd.read_parquet(dim_cameras_parquet)
    id_col = _pick_column(cams, _ID_CANDIDATES, "camera id")
    lat_col = _pick_column(cams, _LAT_CANDIDATES, "latitude")
    lon_col = _pick_column(cams, _LON_CANDIDATES, "longitude")
    cams = cams[[id_col, lat_col, lon_col]].rename(columns={id_col: "camera_id", lat_col: "lat", lon_col: "lon"})
    cams["camera_id"] = cams["camera_id"].astype(str)
    cams = cams.dropna(subset=["lat", "lon"]).drop_duplicates("camera_id").reset_index(drop=True)
    cams[["lat", "lon"]] = cams[["lat", "lon"]].astype(float)

    bbox = (
        cams["lon"].min() - BBOX_PAD_DEG, cams["lat"].min() - BBOX_PAD_DEG,
        cams["lon"].max() + BBOX_PAD_DEG, cams["lat"].max() + BBOX_PAD_DEG,
    )
    stations = find_pm25_stations(bbox, api_key, cache_dir)
    if stations.empty:
        raise RuntimeError("OpenAQ returned no PM2.5 reference stations for the camera area.")

    # Local-day window -> UTC bounds for the API
    t0 = pd.Timestamp(start_date, tz=TIMEZONE)
    t1 = pd.Timestamp(end_date, tz=TIMEZONE) + pd.Timedelta(days=1)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    start_utc, end_utc = t0.tz_convert("UTC").strftime(fmt), t1.tz_convert("UTC").strftime(fmt)
    hour_index = pd.date_range(t0.tz_localize(None), t1.tz_localize(None), freq="h", inclusive="left")

    series = {}
    failed_sensors = []
    for idx, row in enumerate(stations.itertuples(), start=1):
        try:
            s = fetch_station_hours(row.sensor_id, start_utc, end_utc, api_key, cache_dir)
        except RuntimeError as exc:
            log.warning(
                "[%d/%d] Skipping broken sensor %s (station %s %s): %s",
                idx, len(stations), row.sensor_id, row.station_id, str(row.station_name)[:35], exc,
            )
            failed_sensors.append(row.sensor_id)
            s = pd.Series(dtype=float)
        series[row.station_id] = s.reindex(hour_index)
        log.info(
            "[%d/%d] Station %-8s %-35s valid hours: %3d / %d",
            idx, len(stations), row.station_id, str(row.station_name)[:35], s.size, len(hour_index),
        )

    if failed_sensors:
        log.warning("Skipped %d broken sensor(s) due to OpenAQ server errors: %s", len(failed_sensors), failed_sensors)

    wide = pd.DataFrame(series, index=hour_index)
    stations["n_valid_hours"] = stations["station_id"].map(wide.notna().sum())
    stations["coverage_pct"] = (100 * stations["n_valid_hours"] / len(hour_index)).round(1)
    keep = stations[stations["n_valid_hours"] >= MIN_COVERAGE * len(hour_index)].reset_index(drop=True)
    if keep.empty:
        raise RuntimeError(
            f"No station has >= {MIN_COVERAGE:.0%} hourly coverage for {start_date}..{end_date}. "
            "OpenAQ may not have archived this window; build_pipeline.py will fall back to Open-Meteo pm25_level."
        )
    log.info("Using %d / %d stations with enough data", len(keep), len(stations))
    wide = wide[keep["station_id"].tolist()]

    out = assign_to_cameras(cams, keep, wide)
    out = out.sort_values(["camera_id", "hour_bucket"], ignore_index=True)

    no_station = out.groupby("camera_id")["pm25_station"].apply(lambda s: s.isna().all()).sum()
    log.info(
        "PM2.5 table: %d rows | non-null %.1f%% | cameras with no station <= %.0f km: %d",
        len(out), 100 * out["pm25_station"].notna().mean(), MAX_STATION_KM, no_station,
    )

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_parquet, index=False)
    keep.to_parquet(meta_parquet, index=False)
    log.info("Saved %s and %s", output_parquet, meta_parquet)
    return out


def _resolve_date_window(staging: Path) -> tuple[str, str]:
    for fname in ("image_manifest.parquet", "image_features.parquet"):
        p = staging / fname
        if p.exists() and p.stat().st_size > 0:
            try:
                m = pd.read_parquet(p, columns=["captured_at"]).dropna()
                if not m.empty:
                    ts = pd.to_datetime(m["captured_at"])
                    return ts.min().date().isoformat(), ts.max().date().isoformat()
            except Exception:
                pass
    log.warning("No non-empty manifest/features found; using default window 2026-08-24..2026-09-02")
    return "2026-08-24", "2026-09-02"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(levelname)s: %(message)s")
    data_dir = get_data_dir()
    staging = data_dir / "staging"
    start, end = _resolve_date_window(staging)
    log.info("Fetching OpenAQ PM2.5 for date window %s..%s", start, end)

    fetch_station_pm25_for_cameras(
        staging / "dim_cameras.parquet",
        staging / "pm25_stations.parquet",
        staging / "pm25_station_meta.parquet",
        start, end,
        api_key=load_api_key(data_dir),
    )