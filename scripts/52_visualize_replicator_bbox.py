from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
DATA = ROOT / "datasets" / "robotis_replicator"
OUT = ROOT / "outputs" / "replicator_bbox_vis"
OUT.mkdir(parents=True, exist_ok=True)

IGNORE_CLASSES = {
    "warehouse",
    "floor",
    "wall",
    "bracket",
    "pillar",
    "floor_decal",
    "sign",
}

def load_json(path: Path):
    if not path.exists():
        return {}
    return json.loads(path.read_text())

def parse_bbox_row(row):
    names = row.dtype.names

    sid = int(row["semanticId"])
    x1 = float(row["x_min"])
    y1 = float(row["y_min"])
    x2 = float(row["x_max"])
    y2 = float(row["y_max"])
    occ = float(row["occlusionRatio"])

    return sid, x1, y1, x2, y2, occ

def clean_class_name(raw):
    if raw is None:
        return None

    s = str(raw).lower()

    # "box,warehouse" 같은 경우 앞쪽 class 우선
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        return None

    # warehouse는 context label이라 뒤로 보냄
    for p in parts:
        if p != "warehouse":
            return p

    return parts[0]

def label_name_from_map(label_map, semantic_id):
    sid = str(int(semantic_id))
    if sid not in label_map:
        return f"id_{semantic_id}"

    v = label_map[sid]
    if isinstance(v, dict):
        return clean_class_name(v.get("class", v.get("label", sid)))
    return clean_class_name(v)

def valid_box(x1, y1, x2, y2, w, h, occ, name):
    if x2 <= x1 or y2 <= y1:
        return False

    bw = x2 - x1
    bh = y2 - y1
    area_ratio = (bw * bh) / float(w * h)

    # 전체 warehouse bbox 제거
    if area_ratio > 0.70:
        return False

    # 너무 작은 bbox 제거
    if bw < 5 or bh < 5:
        return False

    # 거의 가려진 bbox 제거
    if occ > 0.95:
        return False

    if name in IGNORE_CLASSES:
        return False

    return True

def main():
    rgb_files = sorted(DATA.glob("rgb_*.png"))
    if not rgb_files:
        raise FileNotFoundError("No rgb files found")

    saved = 0

    for rgb_path in rgb_files:
        idx = rgb_path.stem.split("_")[-1]
        bbox_path = DATA / f"bounding_box_2d_tight_{idx}.npy"
        label_path = DATA / f"bounding_box_2d_tight_labels_{idx}.json"

        if not bbox_path.exists():
            continue

        img = Image.open(rgb_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size

        label_map = load_json(label_path)
        boxes = np.load(bbox_path, allow_pickle=True)

        box_count = 0

        for row in boxes:
            sid, x1, y1, x2, y2, occ = parse_bbox_row(row)
            name = label_name_from_map(label_map, sid)

            if not valid_box(x1, y1, x2, y2, w, h, occ, name):
                continue

            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
            draw.text((x1, max(0, y1 - 16)), f"{name} occ={occ:.2f}", fill=(255, 0, 0))
            box_count += 1

        out = OUT / f"bbox_vis_{idx}.png"
        img.save(out)
        print(f"[SAVE] {out} boxes={box_count}")
        saved += 1

    print(f"[DONE] saved={saved}, out={OUT}")

if __name__ == "__main__":
    main()
