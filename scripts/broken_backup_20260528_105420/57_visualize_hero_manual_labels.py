from pathlib import Path
from PIL import Image, ImageDraw
import random

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

DATA = ROOT / "datasets" / "yolo_hero_manual"
OUT = ROOT / "outputs" / "hero_manual_label_vis"
OUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "ai_worker",
    "robot_arm",
    "forklift",
    "target_part",
    "box",
]


def draw_one(img_path, lbl_path, out_path):
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    if lbl_path.exists():
        for line in lbl_path.read_text().splitlines():
            if not line.strip():
                continue

            cls_id, xc, yc, bw, bh = line.split()[:5]
            cls_id = int(cls_id)
            xc, yc, bw, bh = map(float, [xc, yc, bw, bh])

            x1 = (xc - bw / 2) * w
            y1 = (yc - bh / 2) * h
            x2 = (xc + bw / 2) * w
            y2 = (yc + bh / 2) * h

            label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)

            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
            draw.text((x1, max(0, y1 - 18)), label, fill=(255, 0, 0))

    img.save(out_path)


def main():
    image_files = sorted((DATA / "images" / "train").glob("*.png"))
    image_files += sorted((DATA / "images" / "val").glob("*.png"))

    if not image_files:
        raise FileNotFoundError("No dataset images found")

    for img_path in image_files[:30]:
        split = img_path.parent.name
        lbl_path = DATA / "labels" / split / f"{img_path.stem}.txt"
        out_path = OUT / f"{split}_{img_path.name}"
        draw_one(img_path, lbl_path, out_path)
        print("[SAVE]", out_path)


if __name__ == "__main__":
    main()
