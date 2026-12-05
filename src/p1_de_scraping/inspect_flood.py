"""
Inspect the scraped flood sensors and verify embedded coordinates in saved page HTML.
Run from the repo root (venv active) after scrape_playwright.py:
    python src/p1_de_scraping/inspect_flood.py
"""

from pathlib import Path
import re

import pandas as pd

df = pd.read_parquet("data/staging/flood_sensors.parquet")

print("=== SENSOR TABLE ===")
print("rows:", len(df), "| unique flood_code:", df["flood_code"].nunique(), "| with coords:", int(df["lat"].notna().sum()))
if "status_text" in df.columns:
    print("status text:", df["status_text"].value_counts(dropna=False).to_dict())
if "status_code" in df.columns:
    print("status code:", df["status_code"].value_counts(dropna=False).to_dict())
if "water_level" in df.columns:
    print("water level:", df["water_level"].describe().round(2).to_dict())
if "in_service" in df.columns and "flood_flag" in df.columns:
    print("in_service:", int(df["in_service"].sum()), "| flood_flag:", int(df["flood_flag"].sum()))
if "district_en" in df.columns:
    print("districts:", df["district_en"].nunique())
    print("top districts:", df["district_en"].value_counts().head(5).to_dict())
print("code prefixes:", df["flood_code"].astype(str).str.split(".").str[1].value_counts().head(8).to_dict())

# Locate saved HTML from probe_flood.py or the latest scrape_playwright.py capture
html_candidates = [Path("data/cache/flood_probe.html")]
raw_flood_dir = Path("data/raw/flood")
if raw_flood_dir.exists():
    html_candidates.extend(sorted(raw_flood_dir.glob("flood_page_*.html"), reverse=True))
html_path = next((p for p in html_candidates if p.exists()), None)

print("\n=== COORDINATES IN THE SAVED PAGE HTML ===")
if html_path is None:
    print("No saved HTML found (run probe_flood.py or scrape_playwright.py first).")
else:
    print("inspecting:", html_path)
    html = html_path.read_text(encoding="utf-8")
    print("html chars:", f"{len(html):,}")

    key = str(df["flood_code"].dropna().iloc[0]) if not df["flood_code"].dropna().empty else "FL.BBN.01"
    hits = [m.start() for m in re.finditer(re.escape(key), html)]
    print(f"occurrences of {key}:", len(hits))
    for i in hits[:2]:
        print("---", i, repr(html[max(0, i - 200): i + 350]))

    lat_like = [m.start() for m in re.finditer(r"\b13\.[4-9]\d{3,}", html)]
    lon_like = [m.start() for m in re.finditer(r"\b100\.[2-9]\d{3,}", html)]
    print("\nBangkok-looking latitudes (13.4xxx-13.9xxx):", len(lat_like), "| longitudes (100.2xxx-100.9xxx):", len(lon_like))