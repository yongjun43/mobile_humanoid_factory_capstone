from pathlib import Path
import json

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

PRED_LABEL_DIRS = [
    ROOT / "outputs" / "yolo_predict" / "robotis_for_vla" / "labels",
    ROOT / "runs" / "detect" / "outputs" / "yolo_predict" / "robotis_for_vla" / "labels",
]

FALLBACK_GT_LABEL_DIR = ROOT / "datasets" / "yolo_robotis_warehouse" / "labels" / "val"

OUT_DIR = ROOT / "outputs" / "vla" / "scene_states"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "box",
    "rack",
    "pallet",
    "forklift",
    "barrel",
]


def count_txt(label_dir: Path) -> int:
    if not label_dir.exists():
        return 0
    return len(list(label_dir.glob("*.txt")))


def resolve_label_dir():
    for d in PRED_LABEL_DIRS:
        if count_txt(d) > 0:
            return d, "yolo_prediction"

    if count_txt(FALLBACK_GT_LABEL_DIR) > 0:
        return FALLBACK_GT_LABEL_DIR, "ground_truth_fallback"

    checked = "\n".join([str(d) for d in PRED_LABEL_DIRS] + [str(FALLBACK_GT_LABEL_DIR)])
    raise FileNotFoundError(
        "No YOLO txt labels found.\n"
        f"Checked paths:\n{checked}\n"
        "Run YOLO predict with --save_txt --save_conf or check dataset labels."
    )


def direction_from_center(xc: float):
    if xc < 0.33:
        return "front_left"
    if xc > 0.66:
        return "front_right"
    return "front_center"


def priority_for_class(cls: str):
    if cls == "forklift":
        return "high"
    if cls in ["box", "pallet"]:
        return "target"
    if cls == "rack":
        return "context"
    if cls == "barrel":
        return "obstacle"
    return "low"


def select_nearest_target(detections):
    priority_order = ["box", "pallet", "barrel", "forklift", "rack"]

    for cls in priority_order:
        candidates = [d for d in detections if d["class"] == cls]
        if candidates:
            candidates.sort(
                key=lambda d: d["bbox_xywh_norm"][2] * d["bbox_xywh_norm"][3],
                reverse=True,
            )
            return candidates[0]

    return None


def main():
    label_dir, source_type = resolve_label_dir()
    label_files = sorted(label_dir.glob("*.txt"))

    for p in OUT_DIR.glob("scene_state_*.json"):
        p.unlink()

    for frame_idx, path in enumerate(label_files):
        detections = []

        for line in path.read_text().splitlines():
            if not line.strip():
                continue

            parts = line.split()
            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
            conf = float(parts[5]) if len(parts) >= 6 else None

            cls = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"id_{cls_id}"

            detections.append({
                "class": cls,
                "confidence": conf,
                "bbox_xywh_norm": [xc, yc, w, h],
                "relative_direction": direction_from_center(xc),
                "priority": priority_for_class(cls),
                "area_norm": round(w * h, 6),
            })

        nearest = select_nearest_target(detections)

        scene = {
            "has_box": any(d["class"] == "box" for d in detections),
            "has_rack": any(d["class"] == "rack" for d in detections),
            "has_pallet": any(d["class"] == "pallet" for d in detections),
            "has_forklift": any(d["class"] == "forklift" for d in detections),
            "has_barrel": any(d["class"] == "barrel" for d in detections),
            "nearest_target": nearest["class"] if nearest else None,
            "nearest_direction": nearest["relative_direction"] if nearest else None,
        }

        state = {
            "frame": frame_idx,
            "source_type": source_type,
            "source_label_file": str(path),
            "instruction": "Patrol the warehouse. Detect objects and decide whether to inspect, avoid, or continue patrol.",
            "robot": {
                "embodiment": "ROBOTIS_AI_Worker",
                "mode": "patrol",
                "pose": None,
                "joint_positions": None
            },
            "scene": scene,
            "detections": detections,
        }

        out = OUT_DIR / f"scene_state_{frame_idx:05d}.json"
        out.write_text(json.dumps(state, indent=2))

    print(f"[DONE] label source: {source_type}")
    print(f"[DONE] label dir: {label_dir}")
    print(f"[DONE] scene states saved: {OUT_DIR}")
    print(f"[DONE] count: {len(label_files)}")


if __name__ == "__main__":
    main()
