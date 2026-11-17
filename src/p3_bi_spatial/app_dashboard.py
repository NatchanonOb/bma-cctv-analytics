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
# ==============================================================================

from pathlib import Path
import pandas as pd
import pydeck as pdk
import plotly.express as px
import streamlit as st


def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


# TODO (Person 3):
#   1. Configure Streamlit page settings (`st.set_page_config`).
#   2. Load 'data/mart/traffic_analytics.parquet' using `@st.cache_data`.
#   3. Create KPI metric cards (Active Cameras, Mean PCU Density, Wet Glare Score, Max Anomaly).
#   4. Build 3 Dashboard Tabs:
#      - Tab 1: 3D Spatial Map using `st.pydeck_chart` (`pdk.Layer("ColumnLayer", ...)`).
#      - Tab 2: Camera Deep-Dive (Plotly time-series of `avg_pcu` vs `rain_mm` + CCTV sample images).
#      - Tab 3: DS Insights (Bar charts of `rain_impact_pct` and `cluster_group` comparisons).