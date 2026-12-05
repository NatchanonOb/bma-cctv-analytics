# ==============================================================================
# File: src/p3_bi_spatial/app_dashboard.py
# Owner: Person 3 (Spatial Analyst & BI Dashboard Lead)
# Responsibility:
#   - Execute Component 3 (BI Dashboard) & showcase Component 4 (Insights):
#     1. Load final analytics mart from 'data/mart/traffic_analytics.parquet'.
#     2. Build interactive sidebar filters (Hour of day, Weather condition, Cluster group).
#     3. Render a 3D PyDeck map (ColumnLayer/HeatmapLayer) of the 100 cameras across Bangkok.
#     4. Display camera time-series charts, side-by-side CCTV image comparisons
#        (dry vs wet road), and top rain-sensitive bottleneck insights.
#
# Run:  streamlit run src/p3_bi_spatial/app_dashboard.py
#
# EXPECTED MART SCHEMA (one row per camera x timestamp). Only camera_id and
# avg_pcu are mandatory; everything else is optional and the matching widgets
# hide themselves when a column is missing.
#   camera_id (str) | timestamp (datetime) | hour (int, derived if missing)
#   avg_pcu (float) | rain_mm (float) | wet_glare_score (float)
#   anomaly_score (float) | cluster_group (str) | rain_impact_pct (float, per camera)
#   weather (str, derived from rain_mm if missing) | image_path (str, optional)
#   lat, lon, district, poi_count_300m, transit_dist_m
#     -> joined from data/staging/dim_cameras.parquet if absent from the mart.
# If the mart file does not exist, the app runs on clearly-labelled DEMO data.
# ==============================================================================

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from plotly.subplots import make_subplots

BASEMAP = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"  # no API token needed
BKK_CENTER = (13.75, 100.53)
RAIN_BINS = [-np.inf, 0.1, 2.5, np.inf]
RAIN_LABELS = ["Dry", "Light rain", "Heavy rain"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Real mart column names -> names used inside this app
COLUMN_ALIASES = {
    "hour_bucket": "timestamp",
    "hour_of_day": "hour",
    "avg_glare": "wet_glare_score",
}

METRIC_LABELS = {
    "avg_pcu": "Mean PCU density",
    "rain_impact_pct": "Rain impact (%)",
    "wet_glare_score": "Wet glare score",
    "anomaly_score": "Peak anomaly score",
    "poi_count_300m": "POIs within 300 m",
    "abs_residual": "Model error (mean |actual - predicted| PCU)",
    "pm25_level": "PM2.5",
    "temperature": "Temperature",
}


def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


# ============================================================ data layer =====
def _demo_cameras(data_dir: Path) -> pd.DataFrame:
    dim = data_dir / "staging" / "dim_cameras.parquet"
    if dim.exists():
        d = pd.read_parquet(dim)[["camera_id", "lat", "lon", "district"]]
    else:
        c = pd.read_csv(data_dir / "cctv_info.csv", dtype={"camera_id": str})
        d = c.rename(columns={"latitude": "lat", "longitude": "lon", "location_en": "district"})
        d = d[["camera_id", "lat", "lon", "district"]]
    return d.reset_index(drop=True)


def _make_demo(data_dir: Path) -> pd.DataFrame:
    """Synthetic mart so the UI can be developed before Person 1/2 finish."""
    rng = np.random.default_rng(42)
    cams = _demo_cameras(data_dir)
    times = pd.date_range("2026-08-25 00:00", "2026-08-31 23:30", freq="30min")
    times = times[(times.hour >= 6) & (times.hour <= 21)]          # daytime only
    rain_t = np.clip(rng.gamma(0.25, 3.0, len(times)) * (rng.random(len(times)) < 0.25), 0, 25)
    cluster = rng.choice(["Arterial", "Intersection", "Residential"], len(cams))
    sens = rng.uniform(-0.1, 0.6, len(cams))
    frames = []
    for i, cam in cams.iterrows():
        hr = times.hour + times.minute / 60
        rush = np.exp(-((hr - 8) ** 2) / 4) + np.exp(-((hr - 18) ** 2) / 5)
        base = rng.uniform(5, 25)
        pcu = base * (0.4 + rush) * (1 + sens[i] * np.minimum(rain_t, 10) / 10)
        pcu = np.clip(pcu + rng.normal(0, 1.5, len(times)), 0, None)
        dry_glare = rng.normal(0.015, 0.008, len(times))
        wet_glare = rain_t / 10 + rng.normal(0.1, 0.05, len(times))
        frames.append(pd.DataFrame({
            "camera_id": cam.camera_id,
            "timestamp": times,
            "avg_pcu": pcu,
            "rain_mm": rain_t,
            "wet_glare_score": np.clip(np.where(rain_t == 0, dry_glare, wet_glare), 0, 1),
            "anomaly_score": np.abs(rng.normal(0, 1, len(times))),
            "cluster_group": cluster[i],
        }))
    df = pd.concat(frames, ignore_index=True)
    # per-camera rain impact computed from the synthetic series
    wet = df.rain_mm > 2.5
    imp = (df[wet].groupby("camera_id").avg_pcu.mean() / df[~wet].groupby("camera_id").avg_pcu.mean() - 1) * 100
    df["rain_impact_pct"] = df.camera_id.map(imp)
    return df


@st.cache_data(show_spinner="Loading analytics mart ...")
def load_data(data_dir_str: str) -> tuple[pd.DataFrame, str | None]:
    data_dir = Path(data_dir_str)
    mart_path = data_dir / "mart" / "traffic_analytics.parquet"
    dim_path = data_dir / "staging" / "dim_cameras.parquet"

    # Fall back to demo data if the mart is missing, a 0-byte placeholder, unreadable or has no rows
    demo_reason: str | None = None
    df = pd.DataFrame()
    if not mart_path.exists():
        demo_reason = "data/mart/traffic_analytics.parquet not found"
    elif mart_path.stat().st_size == 0:
        demo_reason = "data/mart/traffic_analytics.parquet is an empty placeholder file"
    else:
        try:
            df = pd.read_parquet(mart_path)
            if df.empty:
                demo_reason = "data/mart/traffic_analytics.parquet has 0 rows"
        except Exception as e:                     # corrupt / half-written file
            demo_reason = f"cannot read data/mart/traffic_analytics.parquet ({type(e).__name__})"
    demo = demo_reason is not None
    if demo:
        df = _make_demo(data_dir)

    df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items()
                            if k in df.columns and v not in df.columns})

    for need in ("camera_id", "avg_pcu"):
        if need not in df.columns:
            raise KeyError(f"Mart is missing required column '{need}'. Columns: {list(df.columns)}")
    df["camera_id"] = df["camera_id"].astype(str).str.strip()

    # join static camera attributes from dim_cameras when the mart lacks them
    if dim_path.exists():
        dim = pd.read_parquet(dim_path)
        dim["camera_id"] = dim["camera_id"].astype(str).str.strip()
        want = [c for c in ("lat", "lon", "district", "poi_count_300m", "transit_dist_m")
                if c not in df.columns and c in dim.columns]
        if want:
            df = df.merge(dim[["camera_id"] + want], on="camera_id", how="left")
    elif demo:
        df = df.merge(_demo_cameras(data_dir), on="camera_id", how="left")

    for need in ("lat", "lon"):
        if need not in df.columns:
            raise KeyError(f"No '{need}' in mart or data/staging/dim_cameras.parquet")
    if "district" not in df.columns:
        df["district"] = df["camera_id"]
    else:
        df["district"] = df["district"].fillna(df["camera_id"])

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"])
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)
        df["timestamp"] = ts
        if "hour" not in df.columns:
            df["hour"] = df["timestamp"].dt.hour
    elif "hour" not in df.columns:
        df["hour"] = 0

    if "weather" not in df.columns:
        if "rain_mm" in df.columns:
            df["weather"] = pd.cut(df["rain_mm"], RAIN_BINS, labels=RAIN_LABELS).astype(str)
        else:
            df["weather"] = "Unknown"
    if "pcu_residual" in df.columns:
        df["abs_residual"] = df["pcu_residual"].abs()
    if "cluster_group" not in df.columns:
        df["cluster_group"] = "All"
    df["cluster_group"] = df["cluster_group"].astype(str)
    return df, demo_reason


@st.cache_data(show_spinner=False)
def load_metrics(data_dir_str: str) -> dict | None:
    """model_metrics.json from the modelling step (searched in a few likely places)."""
    d = Path(data_dir_str)
    for p in (d / "mart" / "model_metrics.json", d / "model_metrics.json",
              d / "staging" / "model_metrics.json"):
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                return None
    return None


def camera_summary(f: pd.DataFrame) -> pd.DataFrame:
    """One row per camera for the map and the insight tables."""
    agg = {
        "lat": ("lat", "first"),
        "lon": ("lon", "first"),
        "district": ("district", "first"),
        "cluster_group": ("cluster_group", "first"),
        "avg_pcu": ("avg_pcu", "mean"),
    }
    for col in ("wet_glare_score", "rain_impact_pct", "poi_count_300m", "transit_dist_m",
                "pm25_level", "temperature"):
        if col in f.columns:
            agg[col] = (col, "mean")
    # Z-score anomaly averages ~0 per camera; use peak (max) so spatial anomalies are meaningful
    if "anomaly_score" in f.columns:
        agg["anomaly_score"] = ("anomaly_score", "max")
    cam = f.groupby("camera_id").agg(**agg).reset_index()

    if "abs_residual" in f.columns:
        src = f
        if "model_split" in f.columns:                      # judge model error on held-out days only
            test = f[f["model_split"].astype(str).str.lower().str.contains("test")]
            if not test.empty:
                src = test
        cam["abs_residual"] = cam["camera_id"].map(src.groupby("camera_id")["abs_residual"].mean())

    # fallback: compute rain impact from data if the mart does not carry it
    if "rain_impact_pct" not in cam.columns and "weather" in f.columns:
        wet = f[f["weather"].isin(["Light rain", "Heavy rain"])].groupby("camera_id").avg_pcu.mean()
        dry = f[f["weather"] == "Dry"].groupby("camera_id").avg_pcu.mean()
        imp = ((wet / dry.replace(0, np.nan)) - 1) * 100
        cam["rain_impact_pct"] = cam["camera_id"].map(imp)
    return cam


def minmax(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else pd.Series(0.5, index=s.index)


def list_images(data_dir: Path, camera_id: str) -> list[Path]:
    folder = data_dir / "cctv_images" / camera_id
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


_IMG_TS = re.compile(r"_(\d{8})_(\d{6})\.[A-Za-z]+$")      # ..._20260825_061505.jpg


def image_time(p: Path) -> pd.Timestamp | None:
    """Capture time parsed from the file name (assumed same clock as hour_bucket)."""
    m = _IMG_TS.search(p.name)
    if not m:
        return None
    try:
        return pd.to_datetime(m.group(1) + m.group(2), format="%Y%m%d%H%M%S")
    except ValueError:
        return None


def _hourly_index(cam_df: pd.DataFrame) -> pd.DataFrame:
    h = cam_df.sort_values("timestamp").drop_duplicates("timestamp").copy()
    h["hour_start"] = h["timestamp"].dt.floor("h")
    h = h.drop_duplicates("hour_start").set_index("hour_start")
    h["rain_recent"] = h["rain_mm"].rolling("4h").max()     # this hour + previous 3 hours
    return h


def hour_info(cam_df: pd.DataFrame, img: Path, feats: pd.DataFrame | None = None) -> dict:
    """Rain / brightness / glare of the hour an image belongs to (for captions)."""
    t = image_time(img)
    out = {"time": t, "rain_mm": None, "brightness": None, "glare": None}
    if t is None or "timestamp" not in cam_df.columns or "rain_mm" not in cam_df.columns:
        return out
    h = _hourly_index(cam_df)
    key = t.floor("h")
    if key in h.index:
        out["rain_mm"] = float(h.loc[key, "rain_mm"])
        if "avg_brightness" in h.columns and pd.notna(h.loc[key, "avg_brightness"]):
            out["brightness"] = float(h.loc[key, "avg_brightness"])
        glare_col = "avg_glare" if "avg_glare" in h.columns else "wet_glare_score"
        if glare_col in h.columns and pd.notna(h.loc[key, glare_col]):
            out["glare"] = float(h.loc[key, glare_col])
    if feats is not None and not feats.empty:               # per-frame values override hourly ones
        row = feats[feats["captured_at"] == t]
        if not row.empty:
            if "brightness" in row.columns and pd.notna(row["brightness"].iloc[0]):
                out["brightness"] = float(row["brightness"].iloc[0])
            if "wet_glare_score" in row.columns and pd.notna(row["wet_glare_score"].iloc[0]):
                out["glare"] = float(row["wet_glare_score"].iloc[0])
    return out


@st.cache_data(show_spinner=False)
def load_image_features(data_dir_str: str) -> pd.DataFrame | None:
    """Per-frame table from data/staging/image_features.(parquet|csv): brightness, wet_glare_score, ..."""
    d = Path(data_dir_str) / "staging"
    try:
        if (d / "image_features.parquet").exists():
            df = pd.read_parquet(d / "image_features.parquet")
        elif (d / "image_features.csv").exists():
            df = pd.read_csv(d / "image_features.csv", dtype={"camera_id": str}, encoding="utf-8")
        else:
            return None
    except Exception:
        return None
    if df.empty or not {"camera_id", "captured_at"} <= set(df.columns):
        return None
    df["camera_id"] = df["camera_id"].astype(str).str.strip()
    cap = pd.to_datetime(df["captured_at"], errors="coerce")
    if cap.dt.tz is not None:
        cap = cap.dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)
    df["captured_at"] = cap
    keep = [c for c in ("camera_id", "captured_at", "brightness", "wet_glare_score", "pcu_density")
            if c in df.columns]
    return df[keep].dropna(subset=["captured_at"])


def classify_dry_wet_frames(
    cam_df: pd.DataFrame,
    imgs: list[Path],
    feats: pd.DataFrame | None = None,
    wet_rain_thr: float = 1.5,
    dry_glare_thr: float = 0.03,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Filter camera frames into valid dry and wet candidate DataFrames.

    Excludes broken blackout (<=10) and whiteout (>=245) frames.
    dry = no rain for the past 4 hours (rain_recent == 0) with low glare (< dry_glare_thr),
          relaxed gracefully to rain_recent == 0 or rain_mm == 0 if baseline glare >= dry_glare_thr.
    wet = strictly rain_mm >= wet_rain_thr (never includes dry frames).
    Returns (all_valid_frames, dry_frames, wet_frames, frame_level).
    """
    empty = pd.DataFrame(columns=["path", "ts", "hour_start", "rain_mm", "rain_recent",
                                  "avg_glare", "brightness", "glare"])
    if not {"timestamp", "rain_mm"} <= set(cam_df.columns):
        return empty, empty, empty, False
    h = _hourly_index(cam_df)

    rows = [(p, t) for p in imgs if (t := image_time(p)) is not None]
    if not rows:
        return empty, empty, empty, False
    fr = pd.DataFrame(rows, columns=["path", "ts"]).sort_values("ts").reset_index(drop=True)
    fr["hour_start"] = fr["ts"].dt.floor("h")
    fr = fr[fr["hour_start"].isin(h.index)].copy()
    if fr.empty:
        return empty, empty, empty, False

    glare_col = "avg_glare" if "avg_glare" in h.columns else "wet_glare_score"
    fr["rain_mm"] = fr["hour_start"].map(h["rain_mm"])
    fr["rain_recent"] = fr["hour_start"].map(h["rain_recent"])
    fr["avg_glare"] = fr["hour_start"].map(h[glare_col]) if glare_col in h.columns else np.nan
    fr["brightness"] = fr["hour_start"].map(h["avg_brightness"]) if "avg_brightness" in h.columns else np.nan
    fr["glare"] = fr["avg_glare"]

    frame_level = False
    if feats is not None and not feats.empty:
        m = feats.drop_duplicates("captured_at").set_index("captured_at")
        if "brightness" in m.columns:
            b = fr["ts"].map(m["brightness"])
            if b.notna().any():
                fr["brightness"] = b.fillna(fr["brightness"])
                frame_level = True
        if "wet_glare_score" in m.columns:
            g = fr["ts"].map(m["wet_glare_score"])
            if g.notna().any():
                fr["glare"] = g.fillna(fr["glare"])

    # Drop corrupted blackout/whiteout frames so neither auto-pick nor manual dropdown includes glitches
    fr = fr[fr["brightness"].isna() | ((fr["brightness"] > 10.0) & (fr["brightness"] < 245.0))].copy()
    if fr.empty:
        return empty, empty, empty, frame_level

    # Wet candidates: strictly rain_mm >= wet_rain_thr
    wet_df = fr[fr["rain_mm"] >= wet_rain_thr].copy()

    # Dry candidates: prefer sustained dry spell (rain_recent == 0) + low glare,
    # falling back gracefully for cameras whose baseline glare is slightly above dry_glare_thr.
    glare_col_use = "glare" if frame_level else "avg_glare"
    dry_df = fr[(fr["rain_recent"] == 0) & (fr[glare_col_use] < dry_glare_thr)].copy()
    if dry_df.empty:
        dry_df = fr[fr["rain_recent"] == 0].copy()
    if dry_df.empty:
        dry_df = fr[fr["rain_mm"] == 0].copy()

    return fr, dry_df, wet_df, frame_level


def pick_dry_wet(
    cam_df: pd.DataFrame,
    imgs: list[Path],
    feats: pd.DataFrame | None = None,
    wet_rain_thr: float = 1.5,
    dry_glare_thr: float = 0.03,
) -> dict | None:
    """Choose a comparable dry/wet pair of frames and return filtered dry/wet lists for ONE camera."""
    fr, dry_df, wet_df, frame_level = classify_dry_wet_frames(
        cam_df, imgs, feats, wet_rain_thr=wet_rain_thr, dry_glare_thr=dry_glare_thr
    )
    if fr.empty:
        return None

    dry_names = dry_df["path"].map(lambda p: p.name).tolist()
    wet_names = wet_df["path"].map(lambda p: p.name).tolist()

    if dry_df.empty or wet_df.empty:
        return {
            "dry_path": dry_df["path"].iloc[0] if not dry_df.empty else None,
            "wet_path": wet_df["path"].iloc[0] if not wet_df.empty else None,
            "dry_names": dry_names,
            "wet_names": wet_names,
            "hour_gap": None,
            "frame_level": frame_level,
        }

    wet = wet_df.copy()
    dry = dry_df.copy()
    if not frame_level:                                   # fall back: one frame per hour for scoring
        wet = wet.sort_values("ts").groupby("hour_start", as_index=False).first()
        dry = dry.sort_values("ts").groupby("hour_start", as_index=False).first()

    wet = wet.nlargest(10, "glare") if wet["glare"].notna().any() else wet.nlargest(5, "rain_mm")
    glare_col_use = "glare" if frame_level else "avg_glare"
    if len(dry) > 10 and dry[glare_col_use].notna().any():
        dry = dry.nsmallest(10, glare_col_use)

    bstd = float(fr["brightness"].std()) if fr["brightness"].notna().any() else 0.0
    gstd = float(fr["glare"].std()) if fr["glare"].notna().any() else 0.0
    best = None
    for _, w in wet.iterrows():
        for _, d in dry.iterrows():
            gap = abs(w["ts"].hour - d["ts"].hour)
            gap = min(gap, 24 - gap)
            score = float(gap)
            if bstd > 0:
                bd = abs(w["brightness"] - d["brightness"]) / bstd
                score += bd if np.isfinite(bd) else 1.0
            if gstd > 0 and np.isfinite(w["glare"]) and np.isfinite(d["glare"]):
                score -= 0.5 * float(np.clip((w["glare"] - d["glare"]) / gstd, -2, 3))
            score -= 0.05 * float(w["rain_mm"])
            if not 7 <= w["ts"].hour <= 17:
                score += 1.0                                   # prefer daylight
            if best is None or score < best[0]:
                best = (score, w, d, gap)
    _, w, d, gap = best
    return {
        "dry_path": d["path"],
        "wet_path": w["path"],
        "dry_names": dry_names,
        "wet_names": wet_names,
        "hour_gap": gap,
        "frame_level": frame_level,
    }


def explain_missing(cam_full: pd.DataFrame, imgs: list[Path], res: dict | None,
                    wet_thr: float, dry_thr: float) -> list[str]:
    """Human-readable reason(s) why no dry/wet frames were found (so the warning names the real cause)."""
    if not any(image_time(p) is not None for p in imgs):
        return ["Image file names carry no capture time (expected ..._YYYYMMDD_HHMMSS.jpg)."]
    if not {"timestamp", "rain_mm"} <= set(cam_full.columns):
        return ["The mart has no timestamp / rain_mm for this camera."]
    if res is None:
        return ["No image falls in an hour that exists in the mart for this camera "
                "(check the date range and timezone), or every frame was a blackout/whiteout."]
    msgs = []
    if not res["wet_names"]:
        mx = float(cam_full["rain_mm"].max())
        msgs.append(f"No wet frames: no image falls in an hour with rain >= {wet_thr:g} mm "
                    f"(this camera's maximum is {mx:.1f} mm/h). Lower the rain threshold.")
    if not res["dry_names"]:
        msgs.append(f"No dry frames: every image is within 4 h of rain or has wet glare >= {dry_thr:g}. "
                    "Raise the glare threshold.")
    return msgs


# ============================================================== UI layer =====
def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")
    h0, h1 = st.sidebar.slider("Hour of day", 0, 23, (0, 23))
    weathers = sorted(df["weather"].unique())
    sel_w = st.sidebar.multiselect("Weather condition", weathers, default=weathers)
    clusters = sorted(df["cluster_group"].unique())
    sel_c = st.sidebar.multiselect("Cluster group", clusters, default=clusters)
    f = df[df["hour"].between(h0, h1) & df["weather"].isin(sel_w) & df["cluster_group"].isin(sel_c)]
    st.sidebar.caption(f"{len(f):,} of {len(df):,} rows selected")
    return f


def kpi_row(f: pd.DataFrame) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active cameras", f["camera_id"].nunique())
    c2.metric("Mean PCU density", f"{f['avg_pcu'].mean():.1f}")
    if "wet_glare_score" in f.columns:
        c3.metric("Wet glare score", f"{f['wet_glare_score'].mean():.3f}")
    else:
        c3.metric("Wet glare score", "n/a")
    if "anomaly_score" in f.columns and f["anomaly_score"].notna().any():
        c4.metric("Max anomaly", f"{f['anomaly_score'].max():.2f}")
    else:
        c4.metric("Max anomaly", "n/a")


def tab_map(cam: pd.DataFrame) -> None:
    options = [m for m in METRIC_LABELS if m in cam.columns and cam[m].notna().any()]
    c1, c2 = st.columns([2, 1])
    metric = c1.selectbox("Map metric", options, format_func=lambda m: METRIC_LABELS[m])
    mode = c2.radio("Layer", ["Columns (3D)", "Heatmap"], horizontal=True)

    m = cam.dropna(subset=["lat", "lon", metric]).copy()
    if m.empty:
        st.warning("No cameras to draw for the current filters.")
        return
    t = minmax(m[metric])
    m["elev"] = t * 100                      # normalised 0-100, scaled by elevation_scale
    m["r"], m["g"], m["b"] = 255, (220 * (1 - t)).astype(int), 40
    m["color"] = m[["r", "g", "b"]].values.tolist()
    m["value"] = m[metric].round(2)
    m["label"] = METRIC_LABELS[metric]

    if mode.startswith("Columns"):
        layer = pdk.Layer(
            "ColumnLayer", data=m, get_position=["lon", "lat"], get_elevation="elev",
            elevation_scale=40, radius=250, get_fill_color="color", pickable=True, extruded=True,
        )
        view = pdk.ViewState(latitude=BKK_CENTER[0], longitude=BKK_CENTER[1], zoom=10.3, pitch=55)
    else:
        m["weight"] = t + 0.05
        layer = pdk.Layer("HeatmapLayer", data=m, get_position=["lon", "lat"],
                          get_weight="weight", radiusPixels=60, aggregation="SUM")
        view = pdk.ViewState(latitude=BKK_CENTER[0], longitude=BKK_CENTER[1], zoom=10.3, pitch=0)

    tooltip = {"html": "<b>{district}</b><br/>Camera {camera_id}<br/>{label}: {value}<br/>Cluster: {cluster_group}"}
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style=BASEMAP, tooltip=tooltip))
    st.caption("Column height and color scale min-max across the selected cameras.")


def tab_deep_dive(f: pd.DataFrame, cam: pd.DataFrame, data_dir: Path, full: pd.DataFrame) -> None:
    ordered_cams = sorted(
        cam.itertuples(),
        key=lambda r: (0, int(r.camera_id)) if str(r.camera_id).isdigit() else (1, str(r.camera_id)),
    )
    labels = {r.camera_id: f"{r.camera_id} - {r.district}" for r in ordered_cams}
    cid = st.selectbox("Camera", list(labels), format_func=lambda k: labels[k])
    d = f[f["camera_id"] == cid]
    if d.empty:
        st.warning("No data for this camera under the current filters.")
        return

    # --- time series: PCU (line) vs rain (bars)
    if "timestamp" in d.columns:
        d = d.sort_values("timestamp")
        x, xtitle = d["timestamp"], "Time"
    else:
        d = d.groupby("hour", as_index=False).mean(numeric_only=True)
        x, xtitle = d["hour"], "Hour"
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if "rain_mm" in d.columns:
        fig.add_trace(go.Bar(x=x, y=d["rain_mm"], name="Rain (mm)", opacity=0.35, marker_color="#3b82f6"),
                      secondary_y=True)
    fig.add_trace(go.Scatter(x=x, y=d["avg_pcu"], name="Avg PCU (actual)", mode="lines",
                             line=dict(color="#ef4444")), secondary_y=False)
    if "predicted_pcu" in d.columns:
        fig.add_trace(go.Scatter(x=x, y=d["predicted_pcu"], name="Predicted PCU", mode="lines",
                                 line=dict(color="#111827", dash="dot")), secondary_y=False)
    fig.update_yaxes(title_text="Avg PCU", secondary_y=False)
    fig.update_yaxes(title_text="Rain (mm)", secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text=xtitle)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    if "predicted_pcu" in d.columns:
        st.caption("Dotted line = model prediction. The model was trained on the first 5 days; "
                   "only the last 2 days (30-31 Aug) are true out-of-sample predictions.")

    # --- dry vs wet image comparison (uses UNFILTERED data for this camera)
    st.subheader("Dry vs wet road")
    imgs = list_images(data_dir, cid)
    if not imgs:
        st.info(f"No images found in data/cctv_images/{cid}/")
        return
    img_by_name = {p.name: p for p in imgs}
    all_names = [p.name for p in imgs]
    cam_full = full[full["camera_id"] == cid]

    feats_all = load_image_features(str(data_dir))
    feats = feats_all[feats_all["camera_id"] == cid] if feats_all is not None else None

    crit = st.expander("Selection criteria and manual choice")
    with crit:
        wet_thr = st.slider("Wet frames: minimum rain (mm/h)", 0.1, 10.0, 1.5, 0.1)
        dry_thr = st.slider("Dry frames: maximum wet-glare score", 0.005, 0.200, 0.030, 0.005,
                            format="%.3f")
        show_all = st.checkbox("Show all images in the dropdowns (ignore criteria)", value=False)

    res = pick_dry_wet(cam_full, imgs, feats, wet_rain_thr=wet_thr, dry_glare_thr=dry_thr)
    dry_names = res["dry_names"] if res else []
    wet_names = res["wet_names"] if res else []

    problems = explain_missing(cam_full, imgs, res, wet_thr, dry_thr)
    if problems:
        st.warning(" ".join(problems))
    elif res and res["hour_gap"] is not None and res["hour_gap"] > 2:
        st.caption(f"Closest available pair differs by {res['hour_gap']} h in time of day; "
                   "lighting may differ.")

    dry_opts = all_names if show_all else dry_names
    wet_opts = all_names if show_all else wet_names
    pref_dry = res["dry_path"].name if res and res.get("dry_path") is not None else None
    pref_wet = res["wet_path"].name if res and res.get("wet_path") is not None else None
    sig = f"{cid}_{int(show_all)}_{wet_thr}_{dry_thr}"      # reset defaults when criteria change

    dry: str | None = None
    wet: str | None = None
    with crit:
        if dry_opts:
            dry = st.selectbox(f"Dry-road image ({len(dry_opts)} {'total' if show_all else 'matching'})",
                               dry_opts, index=dry_opts.index(pref_dry) if pref_dry in dry_opts else 0,
                               key=f"dry_{sig}")
        if wet_opts:
            wet = st.selectbox(f"Wet-road image ({len(wet_opts)} {'total' if show_all else 'matching'})",
                               wet_opts, index=wet_opts.index(pref_wet) if pref_wet in wet_opts else 0,
                               key=f"wet_{sig}")

    def caption(label: str, name: str) -> str:
        info = hour_info(cam_full, img_by_name[name], feats)
        t = f"{info['time']:%d %b %H:%M}" if info["time"] is not None else name
        rain = f", rain {info['rain_mm']:.1f} mm that hour" if info["rain_mm"] is not None else ""
        br = f", brightness {info['brightness']:.0f}" if info["brightness"] is not None else ""
        gl = f", wet glare {info['glare']:.3f}" if info["glare"] is not None else ""
        return f"{label}: {t}{rain}{br}{gl}"

    c1, c2 = st.columns(2)
    if dry:
        c1.image(str(img_by_name[dry]), caption=caption("Dry", dry), use_container_width=True)
    else:
        c1.info("No dry-road image available under the current criteria.")
    if wet:
        c2.image(str(img_by_name[wet]), caption=caption("Wet", wet), use_container_width=True)
    else:
        c2.info("No wet-road image available under the current criteria.")
    st.caption(f"Wet = hourly rain >= {wet_thr:g} mm; dry = no rain this hour or the previous 3 h and wet glare "
               f"< {dry_thr:g}; blackout/whiteout frames excluded. Rain is hourly weather data, not read from "
               "the picture, so always check that the road really looks wet.")


def tab_insights(cam: pd.DataFrame) -> None:
    if "rain_impact_pct" not in cam.columns or cam["rain_impact_pct"].notna().sum() == 0:
        st.info("Rain impact needs both dry and rainy observations under the current filters "
                "(widen the weather and hour filters).")
        return
    c = cam.dropna(subset=["rain_impact_pct"]).copy()

    top_n = st.slider("Top N cameras", 5, 25, 10)
    top = c.nlargest(top_n, "rain_impact_pct").iloc[::-1].copy()
    top["name"] = top["camera_id"] + " - " + top["district"].str.slice(0, 40)
    fig = px.bar(top, x="rain_impact_pct", y="name", color="cluster_group", orientation="h",
                 labels={"rain_impact_pct": "Change in PCU density in rain (%)", "name": ""})
    fig.update_layout(height=max(320, 28 * top_n), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    best = c.loc[c["rain_impact_pct"].idxmax()]
    st.success(f"Most rain-sensitive bottleneck: **camera {best.camera_id}** ({best.district}), "
               f"PCU density changes **{best.rain_impact_pct:+.1f}%** in rain vs dry.")

    st.subheader("Cluster comparison")
    g = c.groupby("cluster_group").agg(cameras=("camera_id", "count"), avg_pcu=("avg_pcu", "mean"),
                                       rain_impact_pct=("rain_impact_pct", "mean")).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.bar(g, x="cluster_group", y="avg_pcu", title="Mean PCU density"),
                   use_container_width=True)
    b.plotly_chart(px.bar(g, x="cluster_group", y="rain_impact_pct", title="Mean rain impact (%)"),
                   use_container_width=True)

    if {"transit_dist_m", "poi_count_300m"} <= set(c.columns):
        st.subheader("Does location context explain rain sensitivity?")
        sc = c.dropna(subset=["transit_dist_m", "poi_count_300m"]).copy()
        sc["poi_size"] = sc["poi_count_300m"].clip(lower=5)
        st.plotly_chart(
            px.scatter(
                sc,
                x="transit_dist_m",
                y="rain_impact_pct",
                size="poi_size",
                color="cluster_group",
                hover_name="district",
                hover_data={"poi_size": False, "poi_count_300m": True},
                labels={
                    "transit_dist_m": "Distance to rail station (m)",
                    "rain_impact_pct": "Rain impact (%)",
                    "poi_count_300m": "POIs within 300 m",
                },
            ),
            use_container_width=True,
        )
        st.caption("transit_dist_m is a straight-line distance to rail stations. "
                   "Bubble size = POIs within 300 m (OpenStreetMap, density depends on mapping completeness).")

    with st.expander("Data table"):
        st.dataframe(c.sort_values("rain_impact_pct", ascending=False), use_container_width=True)


def tab_model(metrics: dict | None) -> None:
    """Cluster profiles + model benchmarks from model_metrics.json."""
    st.divider()
    if not metrics:
        st.info("model_metrics.json not found (looked in data/mart/, data/, data/staging/). "
                "Cluster and model sections are hidden.")
        return

    # ---------------- clustering
    cl = metrics.get("clustering", {})
    summary = cl.get("cluster_summary", {})
    if summary:
        st.subheader("Camera clusters")
        cs = pd.DataFrame(summary).T.reset_index().rename(columns={"index": "cluster"})
        cs["label"] = cs["cluster"] + " (n=" + cs["camera_count"].astype(int).astype(str) + ")"
        sil_val = cl.get("silhouette_score")
        sil_str = f"{sil_val:.2f}" if isinstance(sil_val, (int, float)) else "n/a"
        st.caption(f"{cl.get('n_clusters', len(cs))} clusters, silhouette = {sil_str} "
                   "(about 0.3 = overlapping, only loosely separated groups; treat labels as descriptive, not hard categories).")
        a, b = st.columns(2)
        long = cs.melt(id_vars="label", value_vars=["morning_pcu", "midday_pcu", "evening_pcu"],
                       var_name="period", value_name="avg_pcu")
        long["period"] = long["period"].str.replace("_pcu", "")
        a.plotly_chart(px.bar(long, y="label", x="avg_pcu", color="period", barmode="group",
                              orientation="h", title="PCU by time of day",
                              labels={"label": "", "avg_pcu": "Mean PCU"}), use_container_width=True)
        b.plotly_chart(px.bar(cs, y="label", x="rain_impact_pct", orientation="h",
                              title="Rain impact (%) by cluster",
                              labels={"label": "", "rain_impact_pct": "Rain impact (%)"}), use_container_width=True)
        st.dataframe(cs.drop(columns="label").set_index("cluster"), use_container_width=True)

    # ---------------- supervised model
    sr = metrics.get("supervised_regression", {})
    if sr:
        st.subheader("Can we predict PCU?")
        best = sr.get("best_model", "")
        bm = sr.get("benchmarks", {}).get(best, {})
        c1, c2, c3 = st.columns(3)
        c1.metric(f"R2 ({best})", f"{bm.get('test_r2', float('nan')):.2f}")
        c2.metric("MAE (PCU)", f"{bm.get('test_mae', float('nan')):.2f}")
        c3.metric("RMSE (PCU)", f"{bm.get('test_rmse', float('nan')):.2f}")

        tr_rows = sr.get("train_rows")
        te_rows = sr.get("test_rows")
        tr_str = f"{tr_rows:,}" if isinstance(tr_rows, (int, float)) else "?"
        te_str = f"{te_rows:,}" if isinstance(te_rows, (int, float)) else "?"
        tr_dates = sr.get("train_dates", [])
        te_dates = sr.get("test_dates", [])
        tr_span = f"{len(tr_dates)} days" if tr_dates else "train split"
        te_span = f"{te_dates[0]} to {te_dates[-1]}" if len(te_dates) >= 2 else (te_dates[0] if te_dates else "test split")
        st.caption(f"Chronological split: train {tr_str} rows ({tr_span}), "
                   f"test {te_str} rows ({te_span}). Target: {sr.get('target')}.")

        bench = pd.DataFrame(sr.get("benchmarks", {})).T
        if not bench.empty:
            st.dataframe(bench, use_container_width=True)

        imp = pd.DataFrame(sr.get("permutation_importance_test", []))
        if not imp.empty:
            imp = imp.sort_values("mae_increase")
            imp["direction"] = np.where(imp["mae_increase"] > 0, "helps model", "no help / noise")
            st.plotly_chart(
                px.bar(imp, y="feature", x="mae_increase", color="direction", orientation="h",
                       title="Permutation importance on test days (MAE increase when shuffled)",
                       labels={"mae_increase": "MAE increase", "feature": ""},
                       color_discrete_map={"helps model": "#2563eb", "no help / noise": "#9ca3af"}),
                use_container_width=True)
            st.info(
                "How to read this: the model mostly learns **which camera** and **what hour** it is. "
                "Hourly rain adds almost nothing on top of that, so rain sensitivity shows up in a few "
                "specific cameras (the bottleneck cluster) rather than as a city-wide effect. "
                "Static features (POI count, distance to rail, lat/lon) score ~0 partly because they are "
                "redundant with camera_id; that does not prove they are unimportant.")


# ================================================================= main =====
st.set_page_config(page_title="Bangkok CCTV Traffic Analytics", page_icon="🚦", layout="wide")


def main() -> None:
    data_dir = get_data_dir()
    st.title("Bangkok CCTV Traffic Analytics")
    df, demo_reason = load_data(str(data_dir))
    metrics = load_metrics(str(data_dir))
    if demo_reason:
        st.warning(f"DEMO DATA: {demo_reason}. "
                   "Numbers below are synthetic and only show the layout.")

    f = sidebar_filters(df)
    if f.empty:
        st.warning("No rows match the filters. Widen the selection in the sidebar.")
        st.stop()

    kpi_row(f)
    cam = camera_summary(f)
    t1, t2, t3 = st.tabs(["Spatial map", "Camera deep-dive", "DS insights"])
    with t1:
        tab_map(cam)
    with t2:
        tab_deep_dive(f, cam, data_dir, df)
    with t3:
        tab_insights(cam)
        tab_model(metrics)


main()