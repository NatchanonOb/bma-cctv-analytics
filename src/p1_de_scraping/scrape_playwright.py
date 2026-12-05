# ==============================================================================
# File: src/p1_de_scraping/scrape_playwright.py
# Owner: Person 1 (Data Engineer & Web Scraper Lead)
# Source: BMA Drainage & Sewerage Dept. road-flood map  https://weather.bangkok.go.th/flood
#
# The page is a JavaScript map app (Google Maps). We drive headless Chromium and take
# two things from the page:
#   1. the background call /Flood/PageMap/GetData?id=0  -> the sensor table
#      (names, district, status, water level, reading time)
#   2. the JSON embedded in the page's own script       -> sensor coordinates
#      (latitude / longitude per flood_code)
# They are joined on `flood_code`.
#
# SNAPSHOT: this is the state at scraping time, not history. Sensor LOCATIONS are
# stable (good camera features); readings are only a snapshot (`scraped_at`).
#
# Outputs:
#   data/raw/flood/getdata_<ts>.json, flood_page_<ts>.html, flood_page_<ts>.png
#   data/staging/flood_sensors.parquet        one row per sensor
#   data/staging/camera_flood_context.parquet one row per camera (nearest sensor, counts)
# ==============================================================================

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_weather_api import _ID_CANDIDATES, _LAT_CANDIDATES, _LON_CANDIDATES, _pick_column, get_data_dir

log = logging.getLogger("scrape_playwright")

PAGE_URL = "https://weather.bangkok.go.th/flood"
DATA_CALL = "PageMap/GetData"
TIMEOUT_MS = 90_000
LAT_RANGE, LON_RANGE = (13.4, 14.1), (100.2, 100.95)  # sanity box around Bangkok
NEAR_RADII_M = (500, 1000)


# ==============================================================================
# 1. Browser capture
# ==============================================================================
def capture_flood_page(raw_dir: Path) -> tuple[str, str, str]:
    """Load the page; return (GetData response text, rendered HTML, timestamp)."""
    from playwright.sync_api import sync_playwright  # imported here so parsing is testable without it

    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 900}, locale="th-TH")
        try:
            with page.expect_response(
                lambda r: DATA_CALL in r.url and r.status == 200, timeout=TIMEOUT_MS
            ) as info:
                page.goto(PAGE_URL, wait_until="domcontentloaded", timeout=TIMEOUT_MS)
            getdata_text = info.value.text()
            log.info("Captured GetData response (%d chars)", len(getdata_text))
            try:  # let the map/table finish drawing
                page.wait_for_load_state("networkidle", timeout=30_000)
            except Exception:
                pass
            html = page.content()
            page.screenshot(path=str(raw_dir / f"flood_page_{stamp}.png"), full_page=True)
        finally:
            browser.close()

    (raw_dir / f"getdata_{stamp}.json").write_text(getdata_text, encoding="utf-8")
    (raw_dir / f"flood_page_{stamp}.html").write_text(html, encoding="utf-8")
    return getdata_text, html, stamp


# ==============================================================================
# 2. Parsing (no browser needed -> testable)
# ==============================================================================
def _largest_record_list(obj) -> list[dict]:
    best: list[dict] = []

    def walk(o) -> None:
        nonlocal best
        if isinstance(o, list):
            if o and all(isinstance(x, dict) for x in o) and len(o) > len(best):
                best = o
            for item in o:
                walk(item)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)

    walk(obj)
    return best


def parse_payload(text: str, scraped_at: datetime) -> pd.DataFrame:
    """GetData response text -> flat DataFrame (generic: keeps every field)."""
    try:
        obj = json.loads(text)
        if isinstance(obj, str):  # some ASP.NET endpoints double-encode
            obj = json.loads(obj)
    except ValueError as err:
        raise ValueError(f"GetData response is not JSON. First 300 chars: {text[:300]!r}") from err

    records = _largest_record_list(obj)
    if not records:
        top = list(obj.keys())[:10] if isinstance(obj, dict) else type(obj).__name__
        raise ValueError(f"No list of records found in the response (top level: {top}).")

    df = pd.json_normalize(records)
    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue
        df[col] = df[col].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
        non_null = df[col].notna().sum()
        if non_null:
            as_num = pd.to_numeric(df[col], errors="coerce")
            df[col] = as_num if as_num.notna().sum() >= 0.9 * non_null else df[col].astype("string")
    df["scraped_at"] = pd.Timestamp(scraped_at)
    return df


_MARKER_START = re.compile(r'\{"flood_id":\d+,')


def extract_embedded_markers(html: str) -> pd.DataFrame:
    """Pull sensor coordinates out of the JSON embedded in the page's script."""
    decoder = json.JSONDecoder()
    rows = []
    for m in _MARKER_START.finditer(html):
        try:
            obj, _ = decoder.raw_decode(html, m.start())
        except ValueError:
            continue
        rows.append(
            {"flood_code": obj.get("flood_code"), "lat": obj.get("latitude"), "lon": obj.get("longitude")}
        )
    df = pd.DataFrame(rows, columns=["flood_code", "lat", "lon"])
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    ok = df["flood_code"].notna() & df["lat"].between(*LAT_RANGE) & df["lon"].between(*LON_RANGE)
    log.info("Embedded markers: %d objects found, %d with valid Bangkok coordinates", len(df), int(ok.sum()))
    return df[ok].drop_duplicates("flood_code").reset_index(drop=True)


def _parse_be_datetime(value) -> pd.Timestamp:
    """'04/12/2569 17:10' (Buddhist Era) -> Timestamp(2026-12-04 17:10)."""
    if value is None or pd.isna(value):
        return pd.NaT
    m = re.match(r"\s*(\d{1,2})/(\d{1,2})/(\d{4})\s+(\d{1,2}):(\d{2})", str(value))
    if not m:
        return pd.NaT
    d, mo, y, hh, mm = map(int, m.groups())
    if y > 2400:
        y -= 543
    try:
        return pd.Timestamp(y, mo, d, hh, mm)
    except ValueError:
        return pd.NaT


def build_flood_sensors(records: pd.DataFrame, markers: pd.DataFrame, scraped_at: datetime) -> pd.DataFrame:
    """
    FINAL SCHEMA (one row per sensor):
      flood_code (key), station_name_en/th, road_name_en/th, district_en/th, direction,
      lat, lon, water_level (raw 'flood' field, unit unconfirmed), status_code (1 normal, 0 out of order),
      status_text, in_service (bool), flood_flag (bool: water_level > 0),
      reported_time (sensor timestamp, Gregorian), scraped_at
    """
    def c(name: str) -> pd.Series:
        return records[name] if name in records.columns else pd.Series(pd.NA, index=records.index)

    out = pd.DataFrame(
        {
            "flood_code": c("flood_code").astype("string"),
            "station_name_en": c("flood_shortname_en"),
            "station_name_th": c("flood_shortname"),
            "road_name_en": c("road_name_en"),
            "road_name_th": c("road_name"),
            "district_en": c("distrct_name_en"),  # (sic) the API's spelling
            "district_th": c("districtName"),
            "direction": c("tunnel_sub_name_en"),
            "water_level": pd.to_numeric(c("flood"), errors="coerce"),
            "status_code": pd.to_numeric(c("status"), errors="coerce"),
            "status_text": c("chkStatustxt_en"),
            "reported_time": pd.to_datetime(c("site_timestatmpTH").map(_parse_be_datetime)),
        }
    )
    n_before = len(out)
    out = out.drop_duplicates("flood_code", keep="first")
    if len(out) < n_before:
        log.warning("Dropped %d duplicate flood_code rows", n_before - len(out))

    out = out.merge(markers[["flood_code", "lat", "lon"]], on="flood_code", how="left")
    out["in_service"] = out["status_code"] == 1
    out["flood_flag"] = out["water_level"].fillna(0) > 0
    out["scraped_at"] = pd.Timestamp(scraped_at)

    no_xy = int(out["lat"].isna().sum())
    if no_xy:
        log.warning("%d sensors have no coordinates (ignored for camera features)", no_xy)
    log.info(
        "Sensors: %d | in service: %d | flood_flag: %d | districts: %d",
        len(out), int(out["in_service"].sum()), int(out["flood_flag"].sum()), out["district_en"].nunique(),
    )
    return out


# ==============================================================================
# 3. Camera features
# ==============================================================================
def _haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000.0 * 2 * np.arcsin(np.sqrt(a))


def _as_obj(s: pd.Series) -> np.ndarray:
    return s.astype(object).where(s.notna(), None).to_numpy()


def compute_camera_flood_context(sensors: pd.DataFrame, dim_cameras_parquet: Path) -> pd.DataFrame:
    """
    Per camera (all sensors with coordinates, in service or not: they mark flood-prone road points):
      flood_sensor_dist_m, nearest_flood_sensor, nearest_flood_sensor_name, nearest_flood_district,
      flood_sensors_500m, flood_sensors_1000m, scraped_at
    """
    cams = pd.read_parquet(dim_cameras_parquet)
    id_col = _pick_column(cams, _ID_CANDIDATES, "camera id")
    lat_col = _pick_column(cams, _LAT_CANDIDATES, "latitude")
    lon_col = _pick_column(cams, _LON_CANDIDATES, "longitude")
    cams = cams[[id_col, lat_col, lon_col]].rename(columns={id_col: "camera_id", lat_col: "lat", lon_col: "lon"})
    cams["camera_id"] = cams["camera_id"].astype(str)
    cams = cams.dropna(subset=["lat", "lon"]).drop_duplicates("camera_id").reset_index(drop=True)

    s = sensors.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    if s.empty:
        raise ValueError("No sensors with coordinates; cannot compute camera features.")

    dist = _haversine_m(
        cams["lat"].astype(float).to_numpy()[:, None], cams["lon"].astype(float).to_numpy()[:, None],
        s["lat"].to_numpy()[None, :], s["lon"].to_numpy()[None, :],
    )
    nearest = dist.argmin(axis=1)
    out = pd.DataFrame(
        {
            "camera_id": cams["camera_id"],
            "flood_sensor_dist_m": dist[np.arange(len(cams)), nearest].round(0),
            "nearest_flood_sensor": _as_obj(s["flood_code"])[nearest],
            "nearest_flood_sensor_name": _as_obj(s["station_name_en"])[nearest],
            "nearest_flood_district": _as_obj(s["district_en"])[nearest],
        }
    )
    for r in NEAR_RADII_M:
        out[f"flood_sensors_{r}m"] = (dist <= r).sum(axis=1)
    out["scraped_at"] = s["scraped_at"].iloc[0]
    return out


# ==============================================================================
# 4. Orchestration
# ==============================================================================
def scrape_flood_sensors(
    raw_dir: Path, sensors_parquet: Path, camera_parquet: Path, dim_cameras_parquet: Path | None = None
) -> pd.DataFrame:
    getdata_text, html, stamp = capture_flood_page(raw_dir)
    scraped_at = datetime.strptime(stamp, "%Y%m%d_%H%M%S")

    sensors = build_flood_sensors(parse_payload(getdata_text, scraped_at), extract_embedded_markers(html), scraped_at)
    sensors_parquet.parent.mkdir(parents=True, exist_ok=True)
    sensors.to_parquet(sensors_parquet, index=False)
    log.info("Saved %s", sensors_parquet)

    if dim_cameras_parquet is not None and Path(dim_cameras_parquet).exists():
        ctx = compute_camera_flood_context(sensors, dim_cameras_parquet)
        ctx.to_parquet(camera_parquet, index=False)
        log.info("Saved %s (%d cameras)", camera_parquet, len(ctx))
    else:
        log.warning("dim_cameras.parquet not found; skipped camera features")
    return sensors


def scrape_bma_interactive_alerts(target_url: str = PAGE_URL) -> pd.DataFrame:
    """Kept for the README/contract name. Only the BMA flood page is supported."""
    if target_url != PAGE_URL:
        raise ValueError(f"Only {PAGE_URL} is supported")
    data_dir = get_data_dir()
    return scrape_flood_sensors(
        data_dir / "raw" / "flood",
        data_dir / "staging" / "flood_sensors.parquet",
        data_dir / "staging" / "camera_flood_context.parquet",
        data_dir / "staging" / "dim_cameras.parquet",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sensors = scrape_bma_interactive_alerts()

    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 30)
    staging = get_data_dir() / "staging"
    print("\nSENSORS:", sensors.shape, "| with coordinates:", int(sensors["lat"].notna().sum()))
    print("status:", sensors["status_text"].value_counts(dropna=False).to_dict())
    print(sensors[["flood_code", "station_name_en", "district_en", "lat", "lon", "water_level", "reported_time"]].head(5).to_string(index=False))
    cam_file = staging / "camera_flood_context.parquet"
    if cam_file.exists():
        ctx = pd.read_parquet(cam_file)
        print("\nCAMERA FLOOD CONTEXT:", ctx.shape)
        print(ctx[["flood_sensor_dist_m", "flood_sensors_500m", "flood_sensors_1000m"]].describe().round(1).to_string())