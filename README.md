# Bangkok CCTV Image Analysis (2110403 DSDE Project)

End-to-end Data Engineering, Computer Vision, Data Science, and BI Dashboard pipeline analyzing **100 BMA traffic cameras (61,319 images)** across Bangkok from **August 25–31, 2026**, enriched with multi-source urban, weather, and air-quality data.

---

## 1. Setup Environment

To prevent dependency conflicts, use a Python virtual environment.

1. **Create the virtual environment:**
   ```bash
   # Windows / macOS / Linux
   python -m venv .venv
   ```

2. **Activate the virtual environment:**
   - **Windows (Command Prompt):**
     ```cmd
     .venv\Scripts\activate
     ```
   - **Windows (PowerShell):** *(if an ExecutionPolicy error occurs, run `Set-ExecutionPolicy Unrestricted -Force` as Administrator first)*
     ```powershell
     .venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

3. **Install required libraries:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Configure OpenAQ API Key (for ground-station PM2.5):**
   - Register for a free API key at [https://explore.openaq.org/register](https://explore.openaq.org/register).
   - Create a `.env` file in the repository root (already excluded in `.gitignore`):
     ```env
     OPENAQ_API_KEY=your_api_key_here
     ```
   - *(Note: If `pm25_stations.parquet` is not generated, `build_pipeline.py` automatically falls back to Open-Meteo modeled PM2.5 without errors.)*

5. **(Optional) Install Playwright Chromium browser** *(only if running the supplementary interactive scraper)*:
   ```bash
   playwright install chromium
   ```

---

## 2. Project Directory Structure

```text
bma-cctv-analytics/
├── data/
│   ├── cctv_info.csv                      # Master metadata & coordinates for 100 cameras
│   ├── cctv_images/                       # Raw CCTV images (git-ignored)
│   │   └── <camera_id>/<camera_id>_<location>_YYYYMMDD_HHMMSS.jpg
│   ├── staging/                           # Intermediate Parquet tables
│   │   ├── dim_cameras.parquet            # [Person 3] Cleaned camera info + Overpass OSM POIs
│   │   ├── image_manifest.parquet         # [Person 1] Indexed image paths & parsed timestamps
│   │   ├── weather_events.parquet         # [Person 1] Hourly rain, temp & modeled PM2.5 (Open-Meteo)
│   │   ├── pm25_stations.parquet          # [Person 1] Measured ground-station PM2.5 (OpenAQ v3)
│   │   ├── pm25_station_meta.parquet      # [Person 1] Metadata of active OpenAQ reference stations
│   │   └── image_features.parquet         # [Person 2] YOLOv8n vehicle counts, PCU & wet glare
│   └── mart/
│       ├── traffic_base.parquet           # [Person 1] Cleansed & joined hourly table (10,659 rows)
│       ├── traffic_analytics.parquet      # [Final] Enriched mart with clusters, anomalies & predictions
│       └── model_metrics.json             # [Person 2] K-Means & Supervised Regression evaluation report
├── src/
│   ├── p1_de_scraping/                    # Person 1: Data Engineering & External APIs
│   │   ├── fetch_weather_api.py
│   │   ├── test_weather_api.py
│   │   ├── fetch_pm25_stations.py
│   │   ├── scrape_playwright.py           # Supplementary interactive flood portal scraper
│   │   └── build_pipeline.py
│   ├── p2_cv_ds/                          # Person 2: Computer Vision & Data Science
│   │   ├── extract_vision.py
│   │   ├── train_ds_models.py
│   │   └── test_sanity.py
│   └── p3_bi_spatial/                     # Person 3: Spatial Analysis & BI Dashboard
│       ├── fetch_overpass_poi.py
│       └── app_dashboard.py
├── .env                                   # Local API secrets (git-ignored)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. Dataset Placement

1. **Camera Metadata CSV:** Place `cctv_info.csv` at `data/cctv_info.csv`.
2. **Raw CCTV Images:** Place the downloaded `cctv_images` folder at `data/cctv_images/` (e.g., `data/cctv_images/11/`, `data/cctv_images/18/`). Raw images, API caches, and local CSV exports are excluded via `.gitignore`.
3. **Quick Start for Dashboard Only:** If you only want to run the BI Dashboard, the finalized `data/mart/traffic_analytics.parquet` and `data/mart/model_metrics.json` are already included in the repository—jump directly to **Step 5**.

---

## 4. End-to-End Execution Order

Run all commands from the root directory (`bma-cctv-analytics/`) with `.venv` activated:

### Step 1 — Build Camera Dimension Table & Spatial POIs (Person 3)
Queries OpenStreetMap Overpass API within a 300m radius and calculates distance to the nearest transit station (`dim_cameras.parquet`).
```bash
python src/p3_bi_spatial/fetch_overpass_poi.py
```

### Step 2 — Index Images & Fetch Weather / Air Quality APIs (Person 1)
Builds `image_manifest.parquet`, fetches hourly rainfall/temperature/PM2.5 from Open-Meteo (`weather_events.parquet`), and fetches measured hourly PM2.5 from 46 active OpenAQ v3 reference stations (`pm25_stations.parquet`).
```bash
# Optional smoke test for Open-Meteo API
python src/p1_de_scraping/test_weather_api.py

# Fetch weather & ground-station PM2.5
python src/p1_de_scraping/fetch_weather_api.py
python src/p1_de_scraping/fetch_pm25_stations.py
```

### Step 3 — Computer Vision Feature Extraction (Person 2)
Applies CLAHE contrast enhancement, YOLOv8n vehicle detection (car, motorcycle, bus, truck $\rightarrow$ PCU density), and OpenCV HSV wet-road glare detection across all 61,319 frames (`image_features.parquet`).
```bash
# Optional sanity check on sample images
python src/p2_cv_ds/test_sanity.py

# Full batch extraction
python src/p2_cv_ds/extract_vision.py
```

### Step 4 — DuckDB DE Pipeline & DS Model Training (Person 1 & Person 2)
Filters corrupted blackout (`brightness <= 10`) and whiteout (`brightness >= 245`) frames, aggregates into hourly buckets, joins all staging tables via DuckDB, and executes `train_ds_models.py` to produce `traffic_analytics.parquet` and `model_metrics.json`.
```bash
python src/p1_de_scraping/build_pipeline.py
```

### Step 5 — Launch Interactive 3D BI Dashboard (Person 3)
Starts the Streamlit + PyDeck dashboard reading from `data/mart/traffic_analytics.parquet`.
```bash
streamlit run src/p3_bi_spatial/app_dashboard.py
```

---

## 5. Data Science Modeling Summary

All model metrics are automatically logged to `data/mart/model_metrics.json`.

### A. Unsupervised Spatial-Temporal Clustering (K-Means, $K=4$, Silhouette = `0.2966`)
Groups all 100 cameras using morning/midday/evening PCU, heavy vehicle volume, rain congestion surge (`rain_impact_pct`), 300m POI density, and PM2.5:

| Cluster Archetype | Cameras | Morning / Midday / Evening PCU | Rain Impact | Avg POI (300m) | Avg PM2.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Major Arterial & Heavy Transit Corridor** | 26 | 12.48 / 13.67 / 9.51 | +11.77% | 54.3 | 11.44 |
| **Rain-Sensitive Bottleneck (High Wet Surge)** | 13 | 5.18 / 5.63 / 3.60 | **+57.89%** | 43.2 | 13.60 |
| **Dense Urban Commercial / POI Hub** | 13 | 4.80 / 5.20 / 3.15 | +7.21% | **242.0** | **14.76** |
| **Baseline / Moderate Secondary Roads** | 48 | 5.23 / 5.75 / 4.17 | +6.09% | 35.8 | 10.34 |

### B. Supervised Congestion Forecasting (`avg_pcu`)
Evaluated on a **chronological split** (Train: Aug 25–29, `7,565` rows / Test: Aug 30–31, `3,094` rows) using strictly exogenous features (no target-component leakage):

| Model | Test MAE (PCU) | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: |
| `Ridge (Baseline)` | 2.3188 | 3.1623 | 0.5607 |
| `RandomForestRegressor` | 2.1233 | 2.9441 | 0.6193 |
| **`HistGradientBoostingRegressor` (Selected)** | **1.9746** | **2.7226** | **0.6744** |

---

## 6. Team Roles & Data Contracts

- **Person 1 (Data Engineer & Web Scraper Lead):** Owns `src/p1_de_scraping/`. Produces `image_manifest.parquet`, `weather_events.parquet`, `pm25_stations.parquet`, and orchestrates `build_pipeline.py`.
- **Person 2 (Computer Vision & Data Science Lead):** Owns `src/p2_cv_ds/`. Produces `image_features.parquet`, enriches `traffic_analytics.parquet` (anomaly Z-scores, K-Means archetypes, supervised PCU predictions), and exports `model_metrics.json`.
- **Person 3 (Spatial Analyst & BI Dashboard Lead):** Owns `src/p3_bi_spatial/`. Produces `dim_cameras.parquet` via Overpass API and builds the interactive Streamlit + PyDeck dashboard in `app_dashboard.py`.