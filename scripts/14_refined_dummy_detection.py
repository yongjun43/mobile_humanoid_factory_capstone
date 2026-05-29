from pathlib import Path
import csv
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
RGB_DIR = PROJECT_ROOT / "outputs" / "rgb"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
VIS_DIR = PROJECT_ROOT / "outputs" / "detection_vis"

LOG_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

# 보수적으로 좁힌 색상 범위
CLASSES = {
    "box_blue": {
        "lower": np.array([0, 45, 130]),
        "upper": np.array([80, 150, 255]),
        "max_area_ratio": 0.20,
        "min_pixels": 80,
    },
    "safety_zone_yellow": {
        "lower": np.array([180, 160, 0]),
        "upper": np.array([255, 255, 120]),
        "max_area_ratio": 0.25,
        "min_pixels": 100,
    },
    "worker_orange": {
        "lower": np.array([180, 70, 0]),
        "upper": np.array([255, 160, 90]),
        "max_area_ratio": 0.12,
        "min_pixels": 80,
    },
    "fallen_object_red": {
        "lower": np.array([150, 0, 0]),
        "upper": np.array([255, 90, 90]),
        "max_area_ratio": 0.08,
        "min_pixels": 60,
    },
}


def find_bbox(mask: np.ndarray, min_pixels: int):
    ys, xs = np.where(mask)

    if len(xs) < min_pixels:
        return None, 0

    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), int(len(xs))


def valid_bbox(bbox, pixel_count, img_w, img_h, max_area_ratio):
    if bbox is None:
        return False

    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1 + 1)
    bh = max(1, y2 - y1 + 1)

    bbox_area_ratio = (bw * bh) / float(img_w * img_h)
    pixel_ratio = pixel_count / float(img_w * img_h)

    # 화면 대부분을 덮는 검출 제거
    if bbox_area_ratio > max_area_ratio:
        return False

    # 실제 색상 pixel이 너무 넓게 퍼진 경우 제거
    if pixel_ratio > max_area_ratio:
        return False

    # 너무 길게 찢어진 bbox 제거
    aspect = bw / float(bh)
    if aspect > 8.0 or aspect < 0.05:
        return False

    return True


def main():
    files = sorted(RGB_DIR.glob("open_asset_frame_*.png"))

    if not files:
        raise FileNotFoundError(f"No open_asset_frame_*.png found in {RGB_DIR}")

    out_csv = LOG_DIR / "refined_detection_log.csv"

    total_dets = 0

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame",
            "class",
            "x1",
            "y1",
            "x2",
            "y2",
            "pixel_count",
            "bbox_area_ratio",
        ])

        for frame_idx, path in enumerate(files):
            img = Image.open(path).convert("RGB")
            arr = np.asarray(img)
            h, w = arr.shape[:2]

            draw_img = img.copy()
            draw = ImageDraw.Draw(draw_img)

            frame_dets = 0

            for cls_name, cfg in CLASSES.items():
                lower = cfg["lower"]
                upper = cfg["upper"]

                mask = np.all((arr >= lower) & (arr <= upper), axis=-1)
                bbox, count = find_bbox(mask, cfg["min_pixels"])

                if not valid_bbox(bbox, count, w, h, cfg["max_area_ratio"]):
                    continue

                x1, y1, x2, y2 = bbox
                bbox_area_ratio = ((x2 - x1 + 1) * (y2 - y1 + 1)) / float(w * h)

                writer.writerow([
                    frame_idx,
                    cls_name,
                    x1,
                    y1,
                    x2,
                    y2,
                    count,
                    round(bbox_area_ratio, 6),
                ])

                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
                draw.text((x1, max(0, y1 - 15)), cls_name, fill=(255, 0, 0))

                frame_dets += 1
                total_dets += 1

            if frame_dets > 0:
                out_img = VIS_DIR / path.name.replace("open_asset_frame", "det_vis")
                draw_img.save(out_img)

            if frame_idx % 20 == 0:
                print(f"[FRAME] {frame_idx:04d}, detections={frame_dets}")

    print(f"[DONE] refined detection log: {out_csv}")
    print(f"[DONE] total detections: {total_dets}")
    print(f"[DONE] visualization dir: {VIS_DIR}")


if __name__ == "__main__":
    main()
