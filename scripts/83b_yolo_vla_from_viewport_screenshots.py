from pathlib import Path
import argparse
import subprocess
import json
from PIL import Image, ImageDraw

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

YOLO_PY = ROOT / ".venv_yolo" / "bin" / "python"
YOLO_HELPER = ROOT / "scripts" / "vla" / "91_yolo_predict_image.py"

DEFAULT_MODEL = (
    ROOT
    / "runs"
    / "detect"
    / "outputs"
    / "yolo_runs"
    / "robotis_warehouse_smoke"
    / "weights"
    / "best.pt"
)


def choose_action(detections):
    classes = [d.get("class") for d in detections]

    if "forklift" in classes:
        return {
            "action_type": "slow_down_and_avoid_forklift",
            "reason": "Forklift detected. Slow down and keep safe distance.",
            "base_cmd": {"linear_x": 0.03, "angular_z": 0.25},
            "head_cmd": {"yaw": 0.1, "pitch": 0.0},
            "arm_cmd": {"right_arm_pose": "neutral"}
        }

    if "barrel" in classes:
        return {
            "action_type": "avoid_barrel",
            "reason": "Barrel detected. Treat it as obstacle and avoid.",
            "base_cmd": {"linear_x": 0.04, "angular_z": 0.20},
            "head_cmd": {"yaw": 0.1, "pitch": 0.0},
            "arm_cmd": {"right_arm_pose": "neutral"}
        }

    if "box" in classes:
        return {
            "action_type": "inspect_box",
            "reason": "Box detected. Approach slowly and perform inspection pose.",
            "base_cmd": {"linear_x": 0.06, "angular_z": 0.0},
            "head_cmd": {"yaw": 0.0, "pitch": 0.1},
            "arm_cmd": {"right_arm_pose": "inspection"}
        }

    if "pallet" in classes:
        return {
            "action_type": "approach_pallet_area",
            "reason": "Pallet detected. Continue approach for logistics inspection.",
            "base_cmd": {"linear_x": 0.10, "angular_z": 0.0},
            "head_cmd": {"yaw": 0.0, "pitch": 0.05},
            "arm_cmd": {"right_arm_pose": "neutral"}
        }

    if "rack" in classes:
        return {
            "action_type": "navigate_near_rack",
            "reason": "Rack detected. Continue navigation near storage area.",
            "base_cmd": {"linear_x": 0.08, "angular_z": 0.0},
            "head_cmd": {"yaw": 0.0, "pitch": 0.05},
            "arm_cmd": {"right_arm_pose": "neutral"}
        }

    return {
        "action_type": "continue_patrol",
        "reason": "No target object detected.",
        "base_cmd": {"linear_x": 0.15, "angular_z": 0.0},
        "head_cmd": {"yaw": 0.0, "pitch": 0.0},
        "arm_cmd": {"right_arm_pose": "neutral"}
    }


def draw_hud(image_path, yolo_overlay_path, output_path, detections, action):
    if yolo_overlay_path.exists():
        img = Image.open(yolo_overlay_path).convert("RGB")
    else:
        img = Image.open(image_path).convert("RGB")

    draw = ImageDraw.Draw(img)

    det_text = ", ".join([
        f"{d.get('class')}({d.get('confidence')})"
        for d in detections[:8]
    ]) or "none"

    lines = [
        "YOLO + VLA-style Demo",
        f"Detections: {det_text}",
        f"Action: {action['action_type']}",
        f"Reason: {action['reason']}",
        f"BaseCmd: vx={action['base_cmd']['linear_x']}, wz={action['base_cmd']['angular_z']}",
        f"ArmCmd: {action['arm_cmd']['right_arm_pose']}",
    ]

    x, y = 20, 20
    line_h = 30
    box_w = 920
    box_h = line_h * len(lines) + 22

    draw.rectangle([x - 10, y - 10, x + box_w, y + box_h], fill=(0, 0, 0))

    for i, line in enumerate(lines):
        draw.text((x, y + i * line_h), line, fill=(255, 255, 255))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def run_yolo(model, image_path, out_json, out_overlay, conf):
    cmd = [
        str(YOLO_PY),
        str(YOLO_HELPER),
        "--model", str(model),
        "--image", str(image_path),
        "--out-json", str(out_json),
        "--out-image", str(out_overlay),
        "--conf", str(conf),
    ]
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/viewport_hero")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out", default="outputs/viewport_yolo_vla")
    parser.add_argument("--conf", type=float, default=0.01)
    args = parser.parse_args()

    input_dir = ROOT / args.input
    model = Path(args.model)

    if not model.is_absolute():
        model = ROOT / model

    out_dir = ROOT / args.out
    json_dir = out_dir / "json"
    overlay_dir = out_dir / "overlay"
    hud_dir = out_dir / "hud"

    for d in [json_dir, overlay_dir, hud_dir]:
        d.mkdir(parents=True, exist_ok=True)

    if not YOLO_PY.exists():
        raise FileNotFoundError(f"YOLO python not found: {YOLO_PY}")

    if not YOLO_HELPER.exists():
        raise FileNotFoundError(f"YOLO helper not found: {YOLO_HELPER}")

    if not model.exists():
        raise FileNotFoundError(f"YOLO model not found: {model}")

    images = sorted(input_dir.glob("*.png"))

    if not images:
        raise FileNotFoundError(f"No png images found: {input_dir}")

    summary = []

    for i, img_path in enumerate(images):
        out_json = json_dir / f"detections_{i:04d}.json"
        out_overlay = overlay_dir / f"overlay_{i:04d}.png"
        out_hud = hud_dir / f"hud_{i:04d}.png"

        run_yolo(model, img_path, out_json, out_overlay, args.conf)

        data = json.loads(out_json.read_text())
        detections = data.get("detections", [])
        action = choose_action(detections)

        draw_hud(img_path, out_overlay, out_hud, detections, action)

        row = {
            "frame": i,
            "image": str(img_path),
            "num_detections": len(detections),
            "detections": detections,
            "action": action,
        }
        summary.append(row)

        print(
            f"[FRAME {i:04d}] "
            f"detections={len(detections)} "
            f"action={action['action_type']}"
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("[DONE] output:", out_dir)
    print("[DONE] hud:", hud_dir)
    print("[DONE] summary:", out_dir / "summary.json")


if __name__ == "__main__":
    main()
