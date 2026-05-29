from pathlib import Path
import random
import shutil
import json
from PIL import Image

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

SRC_DIR = ROOT / "outputs" / "viewport_hero"
DST = ROOT / "datasets" / "yolo_hero_manual"
YAML_PATH = ROOT / "configs" / "yolo" / "hero_manual.yaml"

CLASS_NAMES = [
    "ai_worker",
    "robot_arm",
    "forklift",
    "target_part",
    "box",
]

CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def norm_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, int(x1)))
    x2 = max(0, min(w - 1, int(x2)))
    y1 = max(0, min(h - 1, int(y1)))
    y2 = max(0, min(h - 1, int(y2)))

    bw = x2 - x1
    bh = y2 - y1

    if bw <= 2 or bh <= 2:
        return None

    xc = (x1 + x2) / 2.0 / w
    yc = (y1 + y2) / 2.0 / h
    nw = bw / w
    nh = bh / h

    return xc, yc, nw, nh


def add_box(lines, cls_name, xyxy, w, h):
    box = norm_box(*xyxy, w, h)
    if box is None:
        return

    cls_id = CLASS_TO_ID[cls_name]
    xc, yc, bw, bh = box
    lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")


def labels_for_image(stem, w, h):
    """
    Viewport Hero Scene 기반 수동 smoke label.
    목적: 최종 시연용 YOLO fine-tuning smoke dataset.
    주의: 정밀 라벨이 아니라 demo detection 확보용.
    """
    lines = []

    if stem.startswith("hero"):
        add_box(lines, "ai_worker",   (70, 150, 245, 640), w, h)
        add_box(lines, "robot_arm",   (700, 55, 930, 540), w, h)
        add_box(lines, "forklift",    (990, 95, 1279, 665), w, h)
        add_box(lines, "target_part", (505, 360, 790, 500), w, h)
        add_box(lines, "box",         (145, 315, 330, 510), w, h)
        add_box(lines, "box",         (520, 285, 675, 455), w, h)

    elif stem.startswith("wide"):
        add_box(lines, "ai_worker",   (275, 290, 455, 600), w, h)
        add_box(lines, "robot_arm",   (705, 100, 910, 455), w, h)
        add_box(lines, "forklift",    (985, 95, 1279, 610), w, h)
        add_box(lines, "target_part", (595, 380, 825, 500), w, h)
        add_box(lines, "box",         (70, 325, 300, 515), w, h)
        add_box(lines, "box",         (500, 285, 655, 445), w, h)

    elif stem.startswith("left_robot"):
        add_box(lines, "ai_worker",   (325, 45, 565, 650), w, h)
        add_box(lines, "robot_arm",   (990, 0, 1279, 440), w, h)
        add_box(lines, "target_part", (780, 390, 1110, 535), w, h)
        add_box(lines, "box",         (145, 290, 370, 515), w, h)
        add_box(lines, "box",         (600, 270, 775, 430), w, h)

    elif stem.startswith("robot_arm"):
        add_box(lines, "robot_arm",   (430, 70, 870, 610), w, h)
        add_box(lines, "forklift",    (945, 105, 1279, 665), w, h)
        add_box(lines, "target_part", (420, 380, 775, 535), w, h)
        add_box(lines, "box",         (105, 300, 355, 520), w, h)

    elif stem.startswith("overhead"):
        add_box(lines, "ai_worker",   (315, 350, 455, 580), w, h)
        add_box(lines, "robot_arm",   (625, 160, 910, 455), w, h)
        add_box(lines, "forklift",    (900, 245, 1279, 680), w, h)
        add_box(lines, "target_part", (505, 380, 800, 520), w, h)

    else:
        # unknown prefix fallback: wide 기준
        add_box(lines, "ai_worker",   (275, 290, 455, 600), w, h)
        add_box(lines, "robot_arm",   (705, 100, 910, 455), w, h)
        add_box(lines, "forklift",    (985, 95, 1279, 610), w, h)
        add_box(lines, "target_part", (595, 380, 825, 500), w, h)
        add_box(lines, "box",         (70, 325, 300, 515), w, h)

    return lines


def reset_dst():
    if DST.exists():
        shutil.rmtree(DST)

    for split in ["train", "val"]:
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)

    YAML_PATH.parent.mkdir(parents=True, exist_ok=True)


def main():
    reset_dst()

    images = sorted(SRC_DIR.glob("*.png"))

    if not images:
        raise FileNotFoundError(f"No images found in {SRC_DIR}")

    random.seed(42)
    random.shuffle(images)

    split_idx = max(1, int(len(images) * 0.8))
    split_files = {
        "train": images[:split_idx],
        "val": images[split_idx:],
    }

    stats = {
        "source_dir": str(SRC_DIR),
        "dataset_dir": str(DST),
        "images": 0,
        "boxes": 0,
        "class_counts": {name: 0 for name in CLASS_NAMES},
        "splits": {"train": 0, "val": 0},
    }

    for split, files in split_files.items():
        for img_path in files:
            img = Image.open(img_path).convert("RGB")
            w, h = img.size

            lines = labels_for_image(img_path.stem, w, h)

            dst_img = DST / "images" / split / img_path.name
            dst_lbl = DST / "labels" / split / f"{img_path.stem}.txt"

            shutil.copy2(img_path, dst_img)
            dst_lbl.write_text("\n".join(lines) + "\n")

            stats["images"] += 1
            stats["boxes"] += len(lines)
            stats["splits"][split] += 1

            for line in lines:
                cls_id = int(line.split()[0])
                stats["class_counts"][CLASS_NAMES[cls_id]] += 1

    names_block = "\n".join([f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)])

    YAML_PATH.write_text(
        f"path: {DST}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"names:\n{names_block}\n"
    )

    (DST / "manual_label_stats.json").write_text(json.dumps(stats, indent=2))

    print("[DONE] dataset:", DST)
    print("[DONE] yaml:", YAML_PATH)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
