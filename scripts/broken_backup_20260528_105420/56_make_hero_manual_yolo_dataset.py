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
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))

    bw = x2 - x1
    bh = y2 - y1

    if bw <= 1 or bh <= 1:
        return None

    xc = (x1 + x2) / 2 / w
    yc = (y1 + y2) / 2 / h
    nw = bw / w
    nh = bh / h

    return xc, yc, nw, nh


def add(lines, cls_name, xyxy, w, h):
    out = norm_box(*xyxy, w, h)
    if out is None:
        return

    cls_id = CLASS_TO_ID[cls_name]
    xc, yc, bw, bh = out
    lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")


def labels_for_image(stem, w, h):
    """
    viewport_hero 프리셋별 대략 bbox.
    목적: Hero Scene YOLO smoke demo.
    정확 라벨링용이 아니라 빠른 fine-tuning용.
    """
    lines = []

    if stem.startswith("hero"):
        add(lines, "ai_worker",   (80, 160, 235, 610), w, h)
        add(lines, "robot_arm",   (700, 80, 930, 520), w, h)
        add(lines, "forklift",    (990, 110, 1279, 640), w, h)
        add(lines, "target_part", (500, 375, 780, 485), w, h)
        add(lines, "box",         (150, 330, 320, 500), w, h)
        add(lines, "box",         (520, 300, 660, 445), w, h)

    elif stem.startswith("wide"):
        add(lines, "ai_worker",   (290, 305, 440, 585), w, h)
        add(lines, "robot_arm",   (710, 120, 900, 445), w, h)
        add(lines, "forklift",    (1010, 120, 1279, 585), w, h)
        add(lines, "target_part", (610, 395, 805, 485), w, h)
        add(lines, "box",         (90, 340, 285, 505), w, h)
        add(lines, "box",         (510, 300, 640, 435), w, h)

    elif stem.startswith("left_robot"):
        add(lines, "ai_worker",   (325, 65, 555, 635), w, h)
        add(lines, "robot_arm",   (1000, 0, 1279, 410), w, h)
        add(lines, "target_part", (790, 405, 1090, 525), w, h)
        add(lines, "box",         (155, 300, 355, 500), w, h)
        add(lines, "box",         (610, 280, 760, 420), w, h)

    elif stem.startswith("robot_arm"):
        add(lines, "robot_arm",   (430, 80, 850, 590), w, h)
        add(lines, "forklift",    (950, 110, 1279, 650), w, h)
        add(lines, "target_part", (430, 390, 760, 515), w, h)
        add(lines, "box",         (120, 310, 340, 510), w, h)

    elif stem.startswith("overhead"):
        add(lines, "ai_worker",   (320, 360, 440, 560), w, h)
        add(lines, "robot_arm",   (640, 180, 890, 440), w, h)
        add(lines, "forklift",    (920, 260, 1279, 650), w, h)
        add(lines, "target_part", (520, 390, 780, 500), w, h)

    else:
        # 알 수 없는 파일명은 wide 기준으로 fallback
        add(lines, "ai_worker",   (290, 305, 440, 585), w, h)
        add(lines, "robot_arm",   (710, 120, 900, 445), w, h)
        add(lines, "forklift",    (1010, 120, 1279, 585), w, h)
        add(lines, "target_part", (610, 395, 805, 485), w, h)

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
        raise FileNotFoundError(f"No images found: {SRC_DIR}")

    random.seed(42)
    random.shuffle(images)

    split_idx = max(1, int(len(images) * 0.8))
    split_map = {
        "train": images[:split_idx],
        "val": images[split_idx:],
    }

    stats = {
        "images": 0,
        "boxes": 0,
        "class_counts": {name: 0 for name in CLASS_NAMES},
    }

    for split, files in split_map.items():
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
