import sys
import time
from pathlib import Path
import cv2
from ultralytics import YOLO

# Ensure parent 'src/' directory is in sys.path
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from p2_cv_ds.extract_vision import (
    VEHICLE_CLASS_IDS,
    compute_lighting_and_glare,
    enhance_image_for_yolo,
    get_data_dir,
    read_image_unicode_safe,
)


def quick_sanity_check(camera_folder_name: str = "119", max_samples: int = 10) -> None:
    data_dir = get_data_dir()
    folder_path = data_dir / "cctv_images" / camera_folder_name
    image_files = sorted(folder_path.glob("*.jpg"))[:max_samples]

    if not image_files:
        print(f"No images found in: {folder_path}")
        return

    model = YOLO("yolov8n.pt")
    out_dir = data_dir / "staging" / "debug_previews"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for img_path in image_files:
        img_bgr = read_image_unicode_safe(str(img_path))
        if img_bgr is None:
            print(f"Failed to decode: {img_path.name}")
            continue

        brightness, glare = compute_lighting_and_glare(img_bgr)
        img_enhanced = enhance_image_for_yolo(img_bgr)

        res = model.predict(
            source=img_enhanced,
            classes=VEHICLE_CLASS_IDS,
            conf=0.20,
            imgsz=640,
            verbose=False,
        )[0]

        annotated = res.plot()
        label = f"Bright: {brightness} | WetGlare: {glare} | Boxes: {len(res.boxes)}"
        cv2.putText(annotated, label, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        save_path = out_dir / f"preview_{camera_folder_name}_{img_path.stem[-15:]}.jpg"
        cv2.imwrite(str(save_path), annotated)
        print(f"{img_path.name} -> {label}")

    elapsed = time.perf_counter() - t0
    print(f"Avg speed: {elapsed / len(image_files):.3f} sec/image | Saved previews to {out_dir}")


if __name__ == "__main__":
    quick_sanity_check(camera_folder_name="119", max_samples=30)