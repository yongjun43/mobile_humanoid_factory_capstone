import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO
from PIL import Image, ImageDraw

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

CLASS_NAMES = [
    "box",
    "rack",
    "pallet",
    "forklift",
    "barrel",
]

FRAME_DIR = ROOT / "outputs" / "live_yolo" / "frames"
JSON_DIR = ROOT / "outputs" / "live_yolo" / "json"
OVERLAY_DIR = ROOT / "outputs" / "live_yolo" / "overlay"

for d in [FRAME_DIR, JSON_DIR, OVERLAY_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def infer_one(model, image_path: Path, out_json: Path, out_image: Path, conf: float):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    results = model.predict(
        source=str(image_path),
        conf=conf,
        verbose=False,
        save=False,
    )

    detections = []

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_id = int(box.cls.item())
            score = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"id_{cls_id}"

            det = {
                "class": cls_name,
                "confidence": round(score, 4),
                "bbox_xyxy": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2),
                ],
                "bbox_xywh_norm": [
                    round(((x1 + x2) / 2.0) / w, 6),
                    round(((y1 + y2) / 2.0) / h, 6),
                    round((x2 - x1) / w, 6),
                    round((y2 - y1) / h, 6),
                ],
            }
            detections.append(det)

            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
            draw.text((x1, max(0, y1 - 16)), f"{cls_name} {score:.2f}", fill=(255, 0, 0))

    out = {
        "image": str(image_path),
        "num_detections": len(detections),
        "detections": detections,
    }

    out_json.write_text(json.dumps(out, indent=2))
    img.save(out_image)

    return detections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--conf", type=float, default=0.01)
    parser.add_argument("--poll", type=float, default=0.2)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model)

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if args.reset:
        for p in JSON_DIR.glob("detections_*.json"):
            p.unlink()
        for p in OVERLAY_DIR.glob("overlay_*.png"):
            p.unlink()

    print("[INFO] loading YOLO model:", model_path)
    model = YOLO(str(model_path))
    print("[DONE] YOLO model loaded")
    print("[INFO] watching:", FRAME_DIR)
    print("[INFO] Ctrl+C to stop")

    processed = set()

    try:
        while True:
            frames = sorted(FRAME_DIR.glob("frame_*.png"))

            for frame_path in frames:
                stem = frame_path.stem.replace("frame_", "")
                out_json = JSON_DIR / f"detections_{stem}.json"
                out_img = OVERLAY_DIR / f"overlay_{stem}.png"

                if frame_path in processed:
                    continue

                if out_json.exists() and out_img.exists():
                    processed.add(frame_path)
                    continue

                try:
                    detections = infer_one(model, frame_path, out_json, out_img, args.conf)
                    det_text = ", ".join([f"{d['class']}({d['confidence']})" for d in detections]) or "none"
                    print(f"[YOLO SERVER] {frame_path.name}: {det_text}")
                    processed.add(frame_path)
                except Exception as e:
                    print(f"[WARN] failed {frame_path}: {e}")

            time.sleep(args.poll)

    except KeyboardInterrupt:
        print("[INFO] YOLO server stopped")


if __name__ == "__main__":
    main()
