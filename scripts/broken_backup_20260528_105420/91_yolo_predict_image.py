import argparse
import json
from pathlib import Path

from ultralytics import YOLO
from PIL import Image, ImageDraw


def get_class_name(model, cls_id: int):
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return names.get(cls_id, f"id_{cls_id}")
    if isinstance(names, list) and cls_id < len(names):
        return names[cls_id]
    return f"id_{cls_id}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-image", required=True)
    parser.add_argument("--conf", type=float, default=0.01)
    args = parser.parse_args()

    model = YOLO(args.model)

    results = model.predict(
        source=args.image,
        conf=args.conf,
        verbose=False,
        save=False,
    )

    img = Image.open(args.image).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    detections = []

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_name = get_class_name(model, cls_id)

            detections.append({
                "class": cls_name,
                "confidence": round(conf, 4),
                "bbox_xyxy": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2)
                ],
                "bbox_xywh_norm": [
                    round(((x1 + x2) / 2) / w, 6),
                    round(((y1 + y2) / 2) / h, 6),
                    round((x2 - x1) / w, 6),
                    round((y2 - y1) / h, 6),
                ],
            })

            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
            draw.text(
                (x1, max(0, y1 - 18)),
                f"{cls_name} {conf:.2f}",
                fill=(255, 0, 0)
            )

    out = {
        "image": args.image,
        "num_detections": len(detections),
        "detections": detections,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_image).parent.mkdir(parents=True, exist_ok=True)

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    img.save(args.out_image)


if __name__ == "__main__":
    main()
