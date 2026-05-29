from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
DATA = ROOT / "datasets" / "yolo_robotis_warehouse"
OUT = ROOT / "outputs" / "yolo_label_vis"
OUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "box",
    "rack",
    "pallet",
    "forklift",
    "barrel",
]

def visualize_split(split):
    img_dir = DATA / "images" / split
    lbl_dir = DATA / "labels" / split

    saved = 0

    for img_path in sorted(img_dir.glob("*.png")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"

        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size

        if lbl_path.exists():
            for line in lbl_path.read_text().splitlines():
                if not line.strip():
                    continue

                parts = line.split()
                if len(parts) != 5:
                    continue

                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])

                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                x2 = (xc + bw / 2.0) * w
                y2 = (yc + bh / 2.0) * h

                name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)

                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
                draw.text((x1, max(0, y1 - 15)), name, fill=(255, 0, 0))

        out_path = OUT / f"{split}_{img_path.name}"
        img.save(out_path)
        saved += 1

    print(f"[DONE] {split}: saved={saved}")

def main():
    visualize_split("train")
    visualize_split("val")
    print("[DONE] output:", OUT)

if __name__ == "__main__":
    main()
