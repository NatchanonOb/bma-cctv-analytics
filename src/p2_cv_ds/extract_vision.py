# ==============================================================================
# File: src/p2_cv_ds/extract_vision.py
# Owner: Person 2 (Computer Vision & Data Science Lead)
# Responsibility:
#   - Safely decode CCTV images with Thai filenames across all OS platforms.
#   - Detect and count vehicles by class (car, motorcycle, bus, truck) using YOLO.
#   - Compute Passenger Car Unit (PCU) traffic density metrics.
#   - Quantify road brightness and wet-road surface glare using OpenCV.
#   - Save output to 'data/staging/image_features.parquet'.
# ==============================================================================

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

VEHICLE_CLASS_IDS = [2, 3, 5, 7]


def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


def read_image_unicode_safe(file_path: str) -> np.ndarray | None:
    """
    Read an image from a path containing Thai UTF-8 characters using numpy.fromfile
    and cv2.imdecode to avoid OpenCV C++ path encoding failures.
    """
    try:
        raw_bytes = np.fromfile(file_path, dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        return cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    except Exception:
        return None


def compute_lighting_and_glare(img_bgr: np.ndarray) -> tuple[float, float]:
    """Compute road surface brightness and specular wet-glare reflection ratio."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, s_channel, v_channel = cv2.split(hsv)

    road_start_row = int(v_channel.shape[0] * 0.4)
    road_v = v_channel[road_start_row:, :]
    road_s = s_channel[road_start_row:, :]

    brightness = float(np.mean(road_v))
    glare_mask = (road_v > 220) & (road_s < 40)
    wet_glare_score = float(np.sum(glare_mask) / road_v.size)

    return round(brightness, 2), round(wet_glare_score, 4)


def run_vision_extraction(
    manifest_parquet: Path,
    output_parquet: Path,
    yolo_weights: str = "yolov8n.pt",
    conf_thres: float = 0.30,
) -> pd.DataFrame:
    """Run batch YOLOv8 detection and OpenCV lighting extraction over all manifest images."""
    if not manifest_parquet.exists() or manifest_parquet.stat().st_size == 0:
        raise FileNotFoundError(
            f"Manifest file '{manifest_parquet}' is missing or empty. "
            "Run src/p1_de_scraping/fetch_weather_api.py first."
        )

    manifest_df = pd.read_parquet(manifest_parquet)
    model = YOLO(yolo_weights)
    records = []

    for idx, row in enumerate(manifest_df.itertuples(), start=1):
        img_bgr = read_image_unicode_safe(row.file_path)
        if img_bgr is None:
            continue

        brightness, wet_glare_score = compute_lighting_and_glare(img_bgr)

        results = model.predict(
            source=img_bgr,
            classes=VEHICLE_CLASS_IDS,
            conf=conf_thres,
            verbose=False,
        )[0]

        if len(results.boxes) > 0:
            cls_ids = results.boxes.cls.cpu().numpy().astype(int)
        else:
            cls_ids = np.array([], dtype=int)

        car_count = int(np.sum(cls_ids == 2))
        motorcycle_count = int(np.sum(cls_ids == 3))
        bus_count = int(np.sum(cls_ids == 5))
        truck_count = int(np.sum(cls_ids == 7))

        pcu_density = round(
            car_count * 1.0 + motorcycle_count * 0.3 + (bus_count + truck_count) * 2.5,
            2,
        )

        records.append({
            "image_name": row.image_name,
            "camera_id": str(row.camera_id),
            "captured_at": row.captured_at,
            "car_count": car_count,
            "motorcycle_count": motorcycle_count,
            "bus_count": bus_count,
            "truck_count": truck_count,
            "pcu_density": pcu_density,
            "brightness": brightness,
            "wet_glare_score": wet_glare_score,
        })

        if idx % 500 == 0:
            print(f"[CV Extraction] Processed {idx}/{len(manifest_df)} images...")

    df_features = pd.DataFrame(records)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_parquet(output_parquet, index=False)
    print(f"[CV Extraction] Saved {len(df_features)} rows to {output_parquet}")
    return df_features


if __name__ == "__main__":
    data_dir = get_data_dir()
    run_vision_extraction(
        manifest_parquet=data_dir / "staging" / "image_manifest.parquet",
        output_parquet=data_dir / "staging" / "image_features.parquet",
    )