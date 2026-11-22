# ==============================================================================
# File: src/p3_bi_spatial/fetch_overpass_poi.py
# Owner: Person 3 (Spatial Analyst & BI Dashboard Lead)
# Responsibility:
#   - Load all 100 cameras from 'data/cctv_info.csv'.
#   - Clean missing/placeholder English location names ('connect BMAcctv' or NaN).
#   - Query OpenStreetMap Overpass API for urban POIs within 300m of each camera.
#   - Save master dimension table to 'data/staging/dim_cameras.parquet'.
# ==============================================================================

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------- config ----
# Adjust this list after testing which endpoints work from your network.
OVERPASS_ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
HEADERS = {"User-Agent": "chula-dsde-project/1.0 (student project)"}
POI_RADIUS_M = 300
BBOX_BUFFER_DEG = 0.05         # ~5.5 km margin around all cameras for the station query
REQUEST_SLEEP_S = 5            # be polite to the public Overpass server
MAX_RETRIES = 6
MAX_CONSECUTIVE_FAILS = 3      # stop early if the API is clearly down
PLACEHOLDER_NAMES = {"connect bmacctv", "", "nan", "none"}

# amenity values that are street furniture, not meaningful "places"
TRIVIAL_AMENITIES = {
    "bench", "waste_basket", "waste_disposal", "recycling", "bicycle_parking",
    "motorcycle_parking", "parking_space", "parking_entrance", "post_box",
    "vending_machine", "shelter", "drinking_water", "clock", "telephone",
}
POI_KEYS = ("amenity", "shop", "tourism", "office", "leisure", "healthcare")
IMAGE_COL_CANDIDATES = (
    "expected_images", "image_count", "num_images", "n_images",
    "images", "count", "total_images",
)


# --------------------------------------------------------------- helpers ----
def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _clean_name(en: object, th: object) -> str:
    """Use English name unless missing/placeholder, else fall back to Thai."""
    en_s = "" if pd.isna(en) else str(en).strip()
    th_s = "" if pd.isna(th) else str(th).strip()
    if en_s.lower() in PLACEHOLDER_NAMES:
        return th_s
    return en_s


def _find_image_col(df: pd.DataFrame) -> str:
    for c in IMAGE_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError(
        f"Cannot find image-count column. Columns are: {list(df.columns)}. "
        f"Add the right name to IMAGE_COL_CANDIDATES."
    )


# ------------------------------------------------------------- overpass -----
def _build_poi_query(lat: float, lon: float) -> str:
    """Light query: only POIs within POI_RADIUS_M of one camera."""
    poi_parts = "\n".join(
        f"  nwr(around:{POI_RADIUS_M},{lat},{lon})[{k}];" for k in POI_KEYS
    )
    return f"""
[out:json][timeout:90];
(
{poi_parts}
);
out tags center;
"""


def _build_station_query(south: float, west: float, north: float, east: float) -> str:
    """One query for all rail stations / entrances in a bbox covering every camera."""
    bbox = f"{south},{west},{north},{east}"
    return f"""
[out:json][timeout:180];
(
  nwr({bbox})[railway~"^(station|halt|subway_entrance|tram_stop)$"];
  nwr({bbox})[public_transport=station][~"^(train|subway|light_rail)$"~"^yes$"];
);
out tags center;
"""


def _post_overpass(query: str) -> dict:
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        url = OVERPASS_ENDPOINTS[attempt % len(OVERPASS_ENDPOINTS)]
        wait = min(15 * (attempt + 1), 90)
        try:
            resp = requests.post(
                url, data={"data": query}, headers=HEADERS,
                timeout=(10, 120),              # (connect, read)
            )
            if resp.status_code == 200:
                data = resp.json()
                if "remark" in data:            # HTTP 200 but timeout / out of memory
                    last_err = RuntimeError(f"remark from {url}: {data['remark']}")
                else:
                    return data
            else:
                last_err = RuntimeError(f"HTTP {resp.status_code} from {url}")
                if resp.status_code == 429:
                    try:
                        wait = max(wait, int(resp.headers.get("Retry-After", 60)))
                    except ValueError:
                        wait = max(wait, 60)
        except (requests.RequestException, ValueError) as e:
            last_err = RuntimeError(f"{type(e).__name__} from {url}")
        print(f"   retry {attempt + 1}/{MAX_RETRIES}: {last_err} (waiting {wait}s)")
        time.sleep(wait)
    raise RuntimeError(f"Overpass failed after {MAX_RETRIES} tries: {last_err}")


def _fetch_cached(cache_file: Path, query: str) -> list[dict]:
    """Return elements from cache, or fetch + cache. Poisoned/corrupt cache is refetched."""
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if "remark" not in cached and "elements" in cached:
                return cached["elements"]
        except (ValueError, OSError):
            pass
        cache_file.unlink(missing_ok=True)
    data = _post_overpass(query)
    cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    time.sleep(REQUEST_SLEEP_S)
    return data["elements"]


def _element_xy(el: dict) -> tuple[float, float] | None:
    if "lat" in el and "lon" in el:                       # node
        return el["lat"], el["lon"]
    c = el.get("center")                                  # way / relation
    return (c["lat"], c["lon"]) if c else None


def _is_poi(tags: dict) -> bool:
    if not any(k in tags for k in POI_KEYS):
        return False
    if tags.get("amenity") in TRIVIAL_AMENITIES and not any(
        k in tags for k in POI_KEYS if k != "amenity"
    ):
        return False
    return True


def _count_pois(elements: list[dict], lat: float, lon: float) -> int:
    seen: set[tuple[str, int]] = set()
    n = 0
    for el in elements:
        key = (el["type"], el["id"])
        if key in seen:
            continue
        seen.add(key)
        xy = _element_xy(el)
        if xy is None:
            continue
        if haversine_m(lat, lon, *xy) <= POI_RADIUS_M and _is_poi(el.get("tags", {})):
            n += 1
    return n


def _station_points(elements: list[dict]) -> list[tuple[float, float]]:
    pts, seen = [], set()
    for el in elements:
        key = (el["type"], el["id"])
        if key in seen:
            continue
        seen.add(key)
        xy = _element_xy(el)
        if xy is not None:
            pts.append(xy)
    return pts


def _nearest_station_m(pts: list[tuple[float, float]], lat: float, lon: float) -> float:
    if not pts:
        return float("nan")
    return min(haversine_m(lat, lon, *p) for p in pts)


# ----------------------------------------------------------------- main -----
def build_dim_cameras_from_csv(csv_path: Path, output_parquet: Path) -> pd.DataFrame:
    """Build dim_cameras with the required schema (see module header)."""
    df = pd.read_csv(csv_path, dtype={"camera_id": str})
    df["camera_id"] = df["camera_id"].astype(str).str.strip()

    if df["camera_id"].duplicated().any():
        raise ValueError(f"Duplicate camera_id: {df.loc[df['camera_id'].duplicated(), 'camera_id'].tolist()}")
    if df[["latitude", "longitude"]].isna().any().any():
        raise ValueError("Some cameras have missing latitude/longitude")

    img_col = _find_image_col(df)

    out = pd.DataFrame({
        "camera_id": df["camera_id"],
        "lat": df["latitude"].astype(float),
        "lon": df["longitude"].astype(float),
        "district": [_clean_name(en, th) for en, th in zip(df["location_en"], df["location"])],
        "location_th": df["location"].astype(str).str.strip(),
        "expected_images": df[img_col].astype(int),
    })

    cache_dir = output_parquet.parent / "overpass_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: ALL stations in one request (bbox around every camera + margin)
    south, north = out.lat.min() - BBOX_BUFFER_DEG, out.lat.max() + BBOX_BUFFER_DEG
    west, east = out.lon.min() - BBOX_BUFFER_DEG, out.lon.max() + BBOX_BUFFER_DEG
    print(f"Fetching stations once for bbox S{south:.3f} W{west:.3f} N{north:.3f} E{east:.3f} ...")
    station_els = _fetch_cached(
        cache_dir / "_stations.json", _build_station_query(south, west, north, east)
    )
    stations = _station_points(station_els)
    print(f"Stations/entrances found: {len(stations)}")
    if not stations:
        raise RuntimeError("Station query returned 0 elements; check the cache/endpoint and retry.")

    # ---- Step 2: light POI query per camera (300 m)
    poi_counts, transit_dists, failed = [], [], []
    consecutive_fail = 0
    for i, row in out.iterrows():
        tdist = _nearest_station_m(stations, row.lat, row.lon)
        try:
            els = _fetch_cached(cache_dir / f"{row.camera_id}.json",
                                _build_poi_query(row.lat, row.lon))
            poi = _count_pois(els, row.lat, row.lon)
            consecutive_fail = 0
        except RuntimeError as e:
            print(f"[WARN] camera {row.camera_id}: {e}")
            failed.append(row.camera_id)
            consecutive_fail += 1
            if consecutive_fail >= MAX_CONSECUTIVE_FAILS:
                raise RuntimeError(
                    f"{MAX_CONSECUTIVE_FAILS} failures in a row (cameras {failed[-MAX_CONSECUTIVE_FAILS:]}). "
                    "Stopping. Wait a few minutes or change endpoint, then re-run to resume from cache."
                ) from e
            poi = -1
        poi_counts.append(poi)
        transit_dists.append(tdist)
        print(f"[{i + 1}/{len(out)}] cam {row.camera_id}: poi={poi}, transit={tdist:.0f} m")

    if failed:
        # Don't write a silently-wrong table; cached cameras are kept, so re-running resumes.
        raise RuntimeError(f"Overpass failed for cameras {failed}. Re-run to resume from cache.")

    out["poi_count_300m"] = pd.Series(poi_counts, dtype="int64")
    out["transit_dist_m"] = pd.Series(transit_dists, dtype="float64")

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_parquet, index=False)
    print(f"Saved {len(out)} cameras -> {output_parquet}")
    return out


if __name__ == "__main__":
    data_dir = get_data_dir()
    build_dim_cameras_from_csv(
        data_dir / "cctv_info.csv",
        data_dir / "staging" / "dim_cameras.parquet",
    )