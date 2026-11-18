# ==============================================================================
# File: src/p2_cv_ds/extract_vision.py
# Owner: Person 2 (Computer Vision & Data Science Lead)
# Responsibility:
#   - Auto-build image manifest if Person 1 has not generated it yet.
#   - Safely decode CCTV images with Thai filenames across all OS platforms.
#   - Enhance low-contrast/hazy CCTV frames using CLAHE before inference.
#   - Run YOLOv8n on GPU/MPS with periodic checkpointing (resume support).
#   - Save output to 'data/staging/image_features.parquet'.
# ==============================================================================

import re
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

VEHICLE_CLASS_IDS = [2, 3, 5, 7]
FILENAME_PATTERN = re.compile(r"^(\d+)_.*_(\d{8})_(\d{6})$")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_data_dir() -> Path:
    """Resolve the root 'data/' directory dynamically."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / "data").exists():
            return parent / "data"
    return Path("data")


def get_compute_device() -> str:
    """Select fastest available hardware accelerator (CUDA, Apple MPS, or CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure_manifest_ready(raw_images_dir: Path, manifest_parquet: Path) -> pd.DataFrame:
    """Load existing manifest or scan 'data/cctv_images/' automatically if empty."""
    if manifest_parquet.exists() and manifest_parquet.stat().st_size > 0:
        df_existing = pd.read_parquet(manifest_parquet)
        if not df_existing.empty:
            return df_existing

    if not raw_images_dir.exists():
        raise FileNotFoundError(
            f"Raw images folder '{raw_images_dir}' not found. "
            "Place 'cctv_images' inside the 'data/' directory first."
        )

    print(f"[Manifest] Scanning images in '{raw_images_dir}'...")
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
    manifest_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_manifest.to_parquet(manifest_parquet, index=False)
    print(f"[Manifest] Indexed {len(df_manifest)} images across {df_manifest['camera_id'].nunique()} cameras.")
    return df_manifest


def read_image_unicode_safe(file_path: str) -> np.ndarray | None:
    """Read an image from a path containing Thai UTF-8 characters safely."""
    try:
        raw_bytes = np.fromfile(file_path, dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        return cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    except Exception:
        return None


def enhance_image_for_yolo(img_bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE on the L-channel in LAB color space to defog hazy CCTV frames."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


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
    conf_thres: float = 0.20,
    checkpoint_interval: int = 1000,
) -> pd.DataFrame:
    """Run full YOLOv8 extraction with hardware acceleration and checkpoint resume."""
    data_dir = get_data_dir()
    manifest_df = ensure_manifest_ready(data_dir / "cctv_images", manifest_parquet)

    # Check for existing progress to allow seamless resume
    existing_records = []
    processed_names = set()
    if output_parquet.exists() and output_parquet.stat().st_size > 0:
        try:
            df_prev = pd.read_parquet(output_parquet)
            if not df_prev.empty and "image_name" in df_prev.columns:
                existing_records = df_prev.to_dict("records")
                processed_names = set(df_prev["image_name"].astype(str))
                print(f"[Resume] Found {len(processed_names)} already processed images. Resuming...")
        except Exception:
            pass

    remaining_df = manifest_df[~manifest_df["image_name"].isin(processed_names)]
    if remaining_df.empty:
        print(f"[CV Extraction] All {len(manifest_df)} images are already processed!")
        return pd.DataFrame(existing_records)

    device = get_compute_device()
    print(f"[CV Extraction] Running on device: '{device}' | Remaining images: {len(remaining_df)}")
    model = YOLO(yolo_weights)

    new_records = []
    t_start = time.perf_counter()
    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(remaining_df.itertuples(), start=1):
        img_bgr = read_image_unicode_safe(row.file_path)
        if img_bgr is None:
            continue

        brightness, wet_glare_score = compute_lighting_and_glare(img_bgr)
        img_enhanced = enhance_image_for_yolo(img_bgr)

        results = model.predict(
            source=img_enhanced,
            classes=VEHICLE_CLASS_IDS,
            conf=conf_thres,
            imgsz=640,
            device=device,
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

        new_records.append({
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

        # Save periodic checkpoints so progress is never lost
        if idx % checkpoint_interval == 0:
            elapsed = time.perf_counter() - t_start
            rate = idx / elapsed
            eta_min = ((len(remaining_df) - idx) / max(rate, 1e-5)) / 60.0
            df_ckpt = pd.DataFrame(existing_records + new_records)
            df_ckpt.to_parquet(output_parquet, index=False)
            print(
                f"[Checkpoint] {len(existing_records) + idx}/{len(manifest_df)} saved "
                f"({rate:.1f} img/s | ETA: {eta_min:.1f} min)"
            )

    df_final = pd.DataFrame(existing_records + new_records)
    df_final.to_parquet(output_parquet, index=False)
    print(f"[CV Extraction] Completed! Saved {len(df_final)} total rows to {output_parquet}")
    return df_final


if __name__ == "__main__":
    data_dir = get_data_dir()
    run_vision_extraction(
        manifest_parquet=data_dir / "staging" / "image_manifest.parquet",
        output_parquet=data_dir / "staging" / "image_features.parquet",
    )