from pathlib import Path
import json
import random
import shutil
import numpy as np
from PIL import Image

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
SRC = ROOT / "datasets" / "robotis_replicator"
DST = ROOT / "datasets" / "yolo_robotis_warehouse"

CLASS_NAMES = [
    "box",
    "rack",
    "pallet",
    "forklift",
    "barrel",
]

CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

IGNORE_CLASSES = {
    "warehouse",
    "floor",
    "wall",
    "bracket",
    "pillar",
    "floor_decal",
    "sign",
}

def load_json(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text())

def clean_class_name(raw):
    if raw is None:
        return None

    s = str(raw).lower()

    # asset label typo 대응
    s = s.replace("barel", "barrel")

    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        return None

    for p in parts:
        if p != "warehouse":
            return p

    return parts[0]

def label_name_from_map(label_map, semantic_id):
    sid = str(int(semantic_id))
    if sid not in label_map:
        return None

    v = label_map[sid]
    if isinstance(v, dict):
        return clean_class_name(v.get("class", v.get("label", sid)))
    return clean_class_name(v)

def valid_box(x1, y1, x2, y2, w, h, occ, cls_name):
    if cls_name is None:
        return False

    if cls_name in IGNORE_CLASSES:
        return False

    if cls_name not in CLASS_TO_ID:
        return False

    if x2 <= x1 or y2 <= y1:
        return False

    bw = x2 - x1
    bh = y2 - y1
    area_ratio = (bw * bh) / float(w * h)

    if area_ratio > 0.70:
        return False

    if bw < 5 or bh < 5:
        return False

    if occ > 0.95:
        return False

    return True

def reset_dirs():
    if DST.exists():
        shutil.rmtree(DST)

    for split in ["train", "val"]:
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)

def main():
    reset_dirs()

    rgb_files = sorted(SRC.glob("rgb_*.png"))
    random.seed(42)
    random.shuffle(rgb_files)

    split_idx = max(1, int(len(rgb_files) * 0.8))
    split_map = {
        "train": rgb_files[:split_idx],
        "val": rgb_files[split_idx:],
    }

    stats = {
        "images": 0,
        "boxes": 0,
        "skipped": 0,
        "class_counts": {name: 0 for name in CLASS_NAMES},
    }

    for split, files in split_map.items():
        for rgb_path in files:
            idx = rgb_path.stem.split("_")[-1]
            bbox_path = SRC / f"bounding_box_2d_tight_{idx}.npy"
            label_path = SRC / f"bounding_box_2d_tight_labels_{idx}.json"

            if not bbox_path.exists():
                continue

            img = Image.open(rgb_path).convert("RGB")
            w, h = img.size

            dst_img = DST / "images" / split / f"{rgb_path.stem}.png"
            dst_lbl = DST / "labels" / split / f"{rgb_path.stem}.txt"

            shutil.copy2(rgb_path, dst_img)

            label_map = load_json(label_path)
            boxes = np.load(bbox_path, allow_pickle=True)

            lines = []

            for row in boxes:
                sid = int(row["semanticId"])
                x1 = float(row["x_min"])
                y1 = float(row["y_min"])
                x2 = float(row["x_max"])
                y2 = float(row["y_max"])
                occ = float(row["occlusionRatio"])

                cls_name = label_name_from_map(label_map, sid)

                if not valid_box(x1, y1, x2, y2, w, h, occ, cls_name):
                    stats["skipped"] += 1
                    continue

                cls_id = CLASS_TO_ID[cls_name]

                x1 = max(0.0, min(w - 1.0, x1))
                x2 = max(0.0, min(w - 1.0, x2))
                y1 = max(0.0, min(h - 1.0, y1))
                y2 = max(0.0, min(h - 1.0, y2))

                xc = ((x1 + x2) / 2.0) / w
                yc = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                if bw <= 0 or bh <= 0:
                    stats["skipped"] += 1
                    continue

                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                stats["boxes"] += 1
                stats["class_counts"][cls_name] += 1

            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
            stats["images"] += 1

    yaml_path = ROOT / "configs" / "yolo" / "robotis_warehouse.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    names_block = "\n".join([f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)])
    yaml_path.write_text(
        f"path: {DST}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"names:\n{names_block}\n"
    )

    (DST / "conversion_stats.json").write_text(json.dumps(stats, indent=2))

    print("[DONE] YOLO dataset:", DST)
    print("[DONE] YAML:", yaml_path)
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
