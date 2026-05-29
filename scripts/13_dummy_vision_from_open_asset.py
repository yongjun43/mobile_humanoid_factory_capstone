from pathlib import Path
import csv
import numpy as np
from PIL import Image

PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
RGB_DIR = PROJECT_ROOT / "outputs" / "rgb"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = {
    "box_blue": {
        "lower": np.array([0, 40, 120]),
        "upper": np.array([90, 170, 255]),
    },
    "safety_zone_yellow": {
        "lower": np.array([160, 130, 0]),
        "upper": np.array([255, 255, 160]),
    },
    "worker_orange": {
        "lower": np.array([150, 50, 0]),
        "upper": np.array([255, 190, 130]),
    },
    "fallen_object_red": {
        "lower": np.array([110, 0, 0]),
        "upper": np.array([255, 120, 120]),
    },
}


def find_bbox(mask: np.ndarray, min_pixels=50):
    ys, xs = np.where(mask)

    if len(xs) < min_pixels:
        return None

    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def main():
    files = sorted(RGB_DIR.glob("open_asset_frame_*.png"))

    if not files:
        raise FileNotFoundError(f"No open_asset_frame_*.png found in {RGB_DIR}")

    out_csv = LOG_DIR / "open_asset_detection_log.csv"

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "class", "x1", "y1", "x2", "y2", "pixel_count"])

        for frame_idx, path in enumerate(files):
            img = Image.open(path).convert("RGB")
            arr = np.asarray(img)

            for cls_name, cfg in CLASSES.items():
                lower = cfg["lower"]
                upper = cfg["upper"]

                mask = np.all((arr >= lower) & (arr <= upper), axis=-1)
                bbox = find_bbox(mask)
                count = int(mask.sum())

                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                    writer.writerow([frame_idx, cls_name, x1, y1, x2, y2, count])

                    if frame_idx % 20 == 0:
                        print(f"[DETECT] frame={frame_idx:04d}, class={cls_name}, bbox={bbox}, pixels={count}")

    print(f"[DONE] Detection log saved: {out_csv}")


if __name__ == "__main__":
    main()
