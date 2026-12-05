# Bangkok CCTV Image Analysis (2110403 DSDE Project)

End-to-end Data Engineering, Computer Vision, Data Science, and BI Dashboard pipeline analyzing **100 BMA traffic cameras (61,319 images)** across Bangkok from **August 25–31, 2026**, enriched with multi-source urban, weather, air-quality, and BMA flood-sensor data.

## 1. Setup Environment

To prevent dependency conflicts, use a Python virtual environment.

1. **Create the virtual environment:**

   ```bash
   # Windows / macOS / Linux
   python -m venv .venv
   ```

2. **Activate the virtual environment:**

   * **Windows (Command Prompt):**

     ```cmd
     .venv\Scripts\activate
     ```

   * **Windows (PowerShell):** *(if an ExecutionPolicy error occurs, run `Set-ExecutionPolicy Unrestricted -Force` as Administrator first)*

     ```powershell
     .venv\Scripts\activate
     ```

   * **macOS / Linux:**

     ```bash
     source .venv/bin/activate
     ```

3. **Install required libraries:**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Install Playwright Chromium browser** *(for scraping the interactive BMA road-flood map)*:

   ```bash
   playwright install chromium
   ```

5. **Configure OpenAQ API Key (for ground-station PM2.5):**

   * Register for a free API key at <https://explore.openaq.org/register>.
   * Create a `.env` file in the repository root (already excluded in `.gitignore`):

     ```env
     OPENAQ_API_KEY=your_api_key_here
     ```

   * *(Note: If `pm25_stations.parquet` is not generated, `build_pipeline.py` automatically falls back to Open-Meteo modeled PM2.5 without errors.)*

## 2. Project Directory Structure

```text
bma-cctv-analytics/
├── data/
│   ├── cctv_info.csv                       # Master metadata & coordinates for 100 cameras
│   ├── cctv_images/                        # Raw CCTV images (git-ignored)
│   │   └── <camera_id>/<camera_id>_<location>_YYYYMMDD_HHMMSS.jpg
│   ├── raw/                                # Raw Playwright HTML/JSON/PNG snapshots (git-ignored)
│   ├── staging/                            # Intermediate Parquet tables
│   │   ├── dim_cameras.parquet             # [Person 3] Cleaned camera info + Overpass OSM POIs
│   │   ├── image_manifest.parquet          # [Person 1] Indexed image paths & parsed timestamps
│   │   ├── weather_events.parquet          # [Person 1] Aligned hourly rain (rain_mm_hour, rain_3h), temp & modeled PM2.5
│   │   ├── pm25_stations.parquet           # [Person 1] Measured ground-station PM2.5 (OpenAQ v3)
│   │   ├── pm25_station_meta.parquet       # [Person 1] Metadata of active OpenAQ reference stations
│   │   ├── flood_sensors.parquet           # [Person 1] 248 BMA road-flood sensors (240 with coordinates)
│   │   ├── camera_flood_context.parquet    # [Person 1] Nearest flood sensor & 500m/1000m counts per camera
│   │   └── image_features.parquet          # [Person 2] YOLOv8n vehicle counts, PCU & wet glare
│   └── mart/
│       ├── traffic_base.parquet            # [Person 1] Cleansed & joined hourly table (10,659 rows)
│       ├── traffic_analytics.parquet       # [Final] Enriched mart with clusters, anomalies & predictions
│       ├── camera_profile.parquet          # [Person 1] Daytime per-camera traffic & location profile
│       └── model_metrics.json              # [Person 2] K-Means & Supervised Regression evaluation report
├── src/
│   ├── p1_de_scraping/                     # Person 1: Data Engineering, APIs & Interactive Scraping
│   │   ├── fetch_weather_api.py
│   │   ├── test_weather_api.py
│   │   ├── fetch_pm25_stations.py
│   │   ├── scrape_playwright.py            # Interactive BMA flood map scraper (weather.bangkok.go.th/flood)
│   │   ├── probe_flood.py                  # XHR/DOM probe for the BMA flood portal
│   │   ├── inspect_flood.py                # Validation check on scraped flood sensors
│   │   ├── build_pipeline.py               # DuckDB cleansing, relational joins & DS trigger
│   │   ├── analysis_checks.py              # Detector day/night & rain-deviation diagnostics
│   │   ├── camera_profile.py               # Daytime per-camera profile & Spearman correlations
│   │   └── make_contact_sheets.py          # Visual contact sheets of zero-detection day/night frames
│   ├── p2_cv_ds/                           # Person 2: Computer Vision & Data Science
│   │   ├── extract_vision.py
│   │   ├── train_ds_models.py
│   │   └── test_sanity.py
│   └── p3_bi_spatial/                      # Person 3: Spatial Analysis & BI Dashboard
│       ├── fetch_overpass_poi.py
│       └── app_dashboard.py
├── .env                                    # Local API secrets (git-ignored)
├── .gitignore
├── requirements.txt
└── README.md
```

## 3. Dataset Placement

1. **Camera Metadata CSV:** Place `cctv_info.csv` at `data/cctv_info.csv`.
2. **Raw CCTV Images:** Place the downloaded `cctv_images` folder at `data/cctv_images/` (e.g., `data/cctv_images/11/`, `data/cctv_images/18/`). Raw images, scraped snapshots, API caches, and local CSV exports are excluded via `.gitignore`.
3. **Quick Start for Dashboard Only:** If you only want to run the BI Dashboard, the finalized `data/mart/traffic_analytics.parquet` and `data/mart/model_metrics.json` are already included in the repository—jump directly to **Step 5**.

## 4. End-to-End Execution Order

Run all commands from the root directory (`bma-cctv-analytics/`) with `.venv` activated:

### Step 1 — Build Camera Dimension Table & Spatial POIs (Person 3)

Queries OpenStreetMap Overpass API within a 300m radius and calculates distance to the nearest transit station (`dim_cameras.parquet`).

```bash
python src/p3_bi_spatial/fetch_overpass_poi.py
```

### Step 2 — Index Images, Fetch APIs & Scrape BMA Flood Sensors (Person 1)

Builds `image_manifest.parquet`, fetches image-aligned hourly rainfall (`rain_mm_hour`, `rain_3h`, `rain_level`) & temperature from Open-Meteo (`weather_events.parquet`), fetches measured hourly PM2.5 from active OpenAQ v3 reference stations (`pm25_stations.parquet`), and scrapes **248 BMA road-flood sensors** (`240` with coordinates across 45 districts) via Playwright (`flood_sensors.parquet`, `camera_flood_context.parquet`).

```bash
# Optional smoke test for Open-Meteo API
python src/p1_de_scraping/test_weather_api.py

# Fetch weather, ground-station PM2.5 & interactive BMA flood sensors
python src/p1_de_scraping/fetch_weather_api.py
python src/p1_de_scraping/fetch_pm25_stations.py
python src/p1_de_scraping/scrape_playwright.py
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

Filters corrupted blackout (`brightness <= 10`) and whiteout (`brightness >= 245`) frames, aggregates into hourly buckets with `low_coverage` and `light_condition` quality flags, joins all staging tables via DuckDB, and executes `train_ds_models.py` to produce `traffic_analytics.parquet` and `model_metrics.json`.

```bash
python src/p1_de_scraping/build_pipeline.py
```

### Step 5 — Launch Interactive 3D BI Dashboard (Person 3)

Starts the Streamlit + PyDeck dashboard reading from `data/mart/traffic_analytics.parquet` and `data/mart/model_metrics.json`.

```bash
streamlit run src/p3_bi_spatial/app_dashboard.py
```

### Optional — Diagnostic & Validation Scripts (Person 1)

Generates empirical diagnostics on YOLOv8 day/night detection limits, daytime camera profiles, flood sensor verification, and visual contact sheets (`data/cache/zero_detections_day.jpg`, `zero_detections_night.jpg`):

```bash
python src/p1_de_scraping/analysis_checks.py
python src/p1_de_scraping/camera_profile.py
python src/p1_de_scraping/make_contact_sheets.py
python src/p1_de_scraping/inspect_flood.py
```

## 5. Data Science Modeling & Validation Summary

All model metrics are automatically logged to `data/mart/model_metrics.json`.

### A. Unsupervised Spatial-Temporal Clustering (K-Means, $K=4$, Silhouette = `0.2997`)

Groups all 100 cameras using morning/midday/evening PCU, heavy vehicle volume, aligned rain congestion surge (`rain_impact_pct`), 300m POI density, and PM2.5:

| Cluster Archetype | Cameras | Morning / Midday / Evening PCU | Rain Impact | Avg POI (300m) | Avg PM2.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Major Arterial & Heavy Transit Corridor** | 25 | 12.54 / 13.74 / 9.65 | +8.91% | 56.12 | 11.46 |
| **Rain-Sensitive Bottleneck (High Wet Surge)** | 5 | 7.00 / 6.75 / 4.22 | **+84.77%** | 70.20 | 12.30 |
| **Dense Urban Commercial / POI Hub** | 18 | 4.75 / 5.26 / 2.96 | +9.89% | **185.00** | **15.08** |
| **Baseline / Moderate Secondary Roads** | 52 | 5.22 / 5.77 / 4.22 | +6.72% | 33.75 | 10.44 |

### B. Supervised Congestion Forecasting (`avg_pcu`)

Evaluated on a **chronological split** (Train: Aug 25–29, `7,565` rows / Test: Aug 30–31, `3,094` rows) using 18 strictly exogenous features (calendar, aligned `rain_mm`/`rain_3h`, temperature, PM2.5, OSM POIs/transit distance, and BMA flood-sensor proximity):

| Model | Test MAE (PCU) | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: |
| `Ridge (Baseline)` | 2.2915 | 3.1391 | 0.5672 |
| `RandomForestRegressor` | 2.1146 | 2.9659 | 0.6136 |
| **`HistGradientBoostingRegressor` (Selected)** | **2.0061** | **2.7876** | **0.6587** |

### C. Empirical Detector Diagnostics

* **Day vs. Night Detection Reliability (`analysis_checks.py`):** During daytime (`08:00–17:00`), zero-detection frames remain low at `9%–16%`, whereas after sunset (`19:00–21:00`) zero-detection frames rise to `38%–45%` (`3,521` of `8,731` night frames). Accordingly, `light_condition` (`dawn`/`day`/`dusk`/`night`) is flagged in the mart to support daytime-only profiling (`camera_profile.parquet`).

## 6. Team Roles & Data Contracts

* **Person 1 (Data Engineer & Web Scraper Lead):** Owns `src/p1_de_scraping/`. Produces `image_manifest.parquet`, `weather_events.parquet`, `pm25_stations.parquet`, `flood_sensors.parquet`, `camera_flood_context.parquet`, `camera_profile.parquet`, and orchestrates `build_pipeline.py`.
* **Person 2 (Computer Vision & Data Science Lead):** Owns `src/p2_cv_ds/`. Produces `image_features.parquet`, enriches `traffic_analytics.parquet` (anomaly Z-scores, K-Means archetypes, supervised PCU predictions), and exports `model_metrics.json`.
* **Person 3 (Spatial Analyst & BI Dashboard Lead):** Owns `src/p3_bi_spatial/`. Produces `dim_cameras.parquet` via Overpass API and builds the interactive Streamlit + PyDeck dashboard in `app_dashboard.py`.