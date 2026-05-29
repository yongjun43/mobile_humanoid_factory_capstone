from pathlib import Path
from PIL import Image, ImageDraw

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

            parts = line.split()
            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])

            x1 = (xc - bw / 2) * w
            y1 = (yc - bh / 2) * h
            x2 = (xc + bw / 2) * w
            y2 = (yc + bh / 2) * h

            label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)

            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
            draw.text((x1, max(0, y1 - 18)), label, fill=(255, 0, 0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main():
    image_files = []
    image_files += sorted((DATA / "images" / "train").glob("*.png"))
    image_files += sorted((DATA / "images" / "val").glob("*.png"))

    if not image_files:
        raise FileNotFoundError(
            "No dataset images found. Run scripts/56_make_hero_manual_yolo_dataset.py first."
        )

    saved = 0

    for img_path in image_files:
        split = img_path.parent.name
        lbl_path = DATA / "labels" / split / f"{img_path.stem}.txt"
        out_path = OUT / f"{split}_{img_path.name}"

        draw_one(img_path, lbl_path, out_path)
        print("[SAVE]", out_path)
        saved += 1

    print("[DONE] saved:", saved)
    print("[DONE] output:", OUT)


if __name__ == "__main__":
    main()
