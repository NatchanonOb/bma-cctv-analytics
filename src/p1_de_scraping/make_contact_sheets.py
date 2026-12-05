"""
Visual validation of the vehicle detector: contact sheets of images where NOTHING was detected.
Run from the repo root (venv active):  python src/p1_de_scraping/make_contact_sheets.py

Writes (open them, and use them in the slides):
  data/cache/zero_detections_night.jpg   random night images (19-20h) with 0 detections
  data/cache/zero_detections_day.jpg     random daytime images (10-15h) with 0 detections
If the night sheet shows traffic and the day sheet shows empty roads, the detector fails in the dark.
Needs only Pillow (installed with ultralytics).
"""

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

COLS, ROWS, TILE = 4, 3, (480, 270)
COUNTS = ["car_count", "motorcycle_count", "bus_count", "truck_count"]
OUT = Path("data/cache")
OUT.mkdir(parents=True, exist_ok=True)

man = pd.read_parquet("data/staging/image_manifest.parquet")
feat = pd.read_parquet("data/staging/image_features.parquet")
img = man.merge(feat[["image_name"] + COUNTS], on="image_name", how="inner")
img["vehicles"] = img[COUNTS].sum(axis=1)
img["hour"] = pd.to_datetime(img["captured_at"]).dt.hour


def _resolve_img_path(row) -> Path:
    p = Path(row.file_path)
    if p.exists():
        return p
    return Path("data/cctv_images") / str(row.camera_id) / str(row.image_name)


def sheet(rows: pd.DataFrame, title: str, path: Path) -> None:
    w, h = TILE
    canvas = Image.new("RGB", (COLS * w, ROWS * h), "white")
    for i, r in enumerate(rows.itertuples()):
        img_path = _resolve_img_path(r)
        try:
            tile = Image.open(img_path).convert("RGB").resize(TILE)
        except Exception as e:
            print("  could not open", img_path, e)
            tile = Image.new("RGB", TILE, "gray")
        d = ImageDraw.Draw(tile)
        label = f"cam {r.camera_id}  {pd.Timestamp(r.captured_at):%d %b %H:%M}  detected={int(r.vehicles)}"
        d.rectangle([0, 0, w, 18], fill="black")
        d.text((4, 3), label, fill="white")
        canvas.paste(tile, ((i % COLS) * w, (i // COLS) * h))
    canvas.save(path, quality=85)
    print(f"{title}: saved {path}")


n = COLS * ROWS
night = img[img["hour"].between(19, 20) & (img["vehicles"] == 0)]
day = img[img["hour"].between(10, 15) & (img["vehicles"] == 0)]
print(f"zero-detection images: night(19-20h) {len(night)}, day(10-15h) {len(day)}")
sheet(night.sample(min(n, len(night)), random_state=7), "NIGHT", OUT / "zero_detections_night.jpg")
sheet(day.sample(min(n, len(day)), random_state=7), "DAY", OUT / "zero_detections_day.jpg")