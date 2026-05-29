from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path.home() / "mobile_humanoid_factory_capstone"


# 화면별 공정 라인 ROI.
# 노란 벽/지게차/소화기 오탐을 피하기 위해 중앙 테이블 영역만 검사.
ROI_BY_PREFIX = {
    "wide":       (430, 320, 900, 560),
    "hero":       (430, 320, 900, 560),
    "left_robot": (680, 330, 1160, 570),
    "robot_arm":  (360, 310, 850, 570),
    "overhead":   (420, 330, 860, 560),
}


def get_roi_for_image_name(stem, w, h):
    for prefix, roi in ROI_BY_PREFIX.items():
        if stem.startswith(prefix):
            x1, y1, x2, y2 = roi
            return (
                max(0, min(w - 1, x1)),
                max(0, min(h - 1, y1)),
                max(0, min(w - 1, x2)),
                max(0, min(h - 1, y2)),
            )

    # fallback: 중앙 공정 테이블 영역
    return int(w * 0.32), int(h * 0.42), int(w * 0.72), int(h * 0.78)


def find_fire_spark_bbox(img, stem):
    """
    ROI 기반 fire/spark detector.
    전체 화면을 보지 않고, 공정 라인/테이블 근처만 검사한다.
    """
    rgb = img.convert("RGB")
    arr = np.asarray(rgb).astype(np.uint8)
    h, w = arr.shape[:2]

    rx1, ry1, rx2, ry2 = get_roi_for_image_name(stem, w, h)
    roi = arr[ry1:ry2, rx1:rx2]

    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)

    # 빨강/주황 fire/spark만 강하게 선택.
    # 노란 로봇암/노란 벽은 제외하기 위해 g가 너무 높은 픽셀은 제거.
    mask_red = (r > 180) & (g < 120) & (b < 110)
    mask_orange = (r > 200) & (g >= 60) & (g < 150) & (b < 90)

    mask = mask_red | mask_orange

    ys, xs = np.where(mask)

    if len(xs) < 30:
        return None

    # 전체 bbox가 아니라 중앙값 주변 compact bbox로 제한
    x1 = int(xs.min()) + rx1
    x2 = int(xs.max()) + rx1
    y1 = int(ys.min()) + ry1
    y2 = int(ys.max()) + ry1

    bw = x2 - x1
    bh = y2 - y1
    area = bw * bh

    # 너무 큰 bbox는 오탐으로 간주
    if area > 45000:
        return None

    # 너무 작은 빨간 부품/버튼은 fire가 아니라 target part일 가능성 큼
    if area < 150:
        return None

    return {
        "class": "fire_spark",
        "confidence": 0.95,
        "bbox_xyxy": [x1, y1, x2, y2],
        "bbox_xywh_norm": [
            round(((x1 + x2) / 2) / w, 6),
            round(((y1 + y2) / 2) / h, 6),
            round((x2 - x1) / w, 6),
            round((y2 - y1) / h, 6),
        ],
        "area": int(area),
        "roi_xyxy": [rx1, ry1, rx2, ry2],
    }


def choose_safety_action(detections):
    if any(d["class"] == "fire_spark" for d in detections):
        return {
            "action_type": "safety_fire_response",
            "reason": "Fire/spark detected near process line.",
            "base_cmd": {"linear_x": 0.0, "angular_z": 0.0},
            "head_cmd": {"yaw": 0.0, "pitch": 0.15},
            "arm_cmd": {"right_arm_pose": "extinguisher_ready"},
            "safety_cmd": {
                "stop_process": True,
                "alert_operator": True,
                "activate_extinguisher": True,
                "keep_safe_distance": True
            },
            "planned_steps": [
                "Stop robot and process line",
                "Alert operator",
                "Aim extinguisher",
                "Suppress fire/spark",
                "Monitor hazard state"
            ]
        }

    return {
        "action_type": "continue_safety_patrol",
        "reason": "No fire/spark detected.",
        "base_cmd": {"linear_x": 0.12, "angular_z": 0.0},
        "head_cmd": {"yaw": 0.0, "pitch": 0.0},
        "arm_cmd": {"right_arm_pose": "neutral"},
        "safety_cmd": {
            "stop_process": False,
            "alert_operator": False,
            "activate_extinguisher": False,
            "keep_safe_distance": False
        },
        "planned_steps": [
            "Continue patrol",
            "Scan process line",
            "Monitor safety area"
        ]
    }


def draw_hud(img, detections, action, out_path):
    draw = ImageDraw.Draw(img)
    w, h = img.size

    # ROI 표시: 얇은 파란색 박스
    if detections:
        roi = detections[0].get("roi_xyxy")
        if roi:
            draw.rectangle(roi, outline=(0, 180, 255), width=2)

    # Detection bbox
    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        label = f"{det['class']} {det['confidence']:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=4)
        draw.text((x1, max(0, y1 - 22)), label, fill=(255, 0, 0))

    # 작은 HUD: 우측 상단
    panel_w = 460
    panel_h = 205
    x = w - panel_w - 20
    y = 20

    draw.rectangle([x, y, x + panel_w, y + panel_h], fill=(0, 0, 0))

    det_text = ", ".join([d["class"] for d in detections]) or "none"
    lines = [
        "Industrial Safety VLA",
        f"Vision: {det_text}",
        f"Action: {action['action_type']}",
        f"Stop: {action['safety_cmd']['stop_process']}",
        f"Alert: {action['safety_cmd']['alert_operator']}",
        f"Extinguisher: {action['safety_cmd']['activate_extinguisher']}",
    ]

    for i, line in enumerate(lines):
        draw.text((x + 14, y + 14 + i * 28), line, fill=(255, 255, 255))

    # 하단 planned steps: 작게
    step_x = 20
    step_y = h - 150
    step_w = 520
    step_h = 130
    draw.rectangle([step_x, step_y, step_x + step_w, step_y + step_h], fill=(0, 0, 0))

    steps = action.get("planned_steps", [])
    for i, step in enumerate(steps[:5]):
        draw.text((step_x + 14, step_y + 12 + i * 23), f"{i+1}. {step}", fill=(220, 255, 220))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/viewport_safety")
    parser.add_argument("--out", default="outputs/safety_hazard_vla")
    args = parser.parse_args()

    input_dir = ROOT / args.input
    out_dir = ROOT / args.out

    json_dir = out_dir / "json"
    hud_dir = out_dir / "hud"

    json_dir.mkdir(parents=True, exist_ok=True)
    hud_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(input_dir.glob("*.png"))

    if not images:
        raise FileNotFoundError(f"No png images found: {input_dir}")

    summary = []

    for i, img_path in enumerate(images):
        img = Image.open(img_path).convert("RGB")

        detections = []
        fire = find_fire_spark_bbox(img, img_path.stem)
        if fire is not None:
            detections.append(fire)

        action = choose_safety_action(detections)

        out_hud = hud_dir / f"safety_hud_{i:04d}.png"
        draw_hud(img, detections, action, out_hud)

        row = {
            "frame": i,
            "image": str(img_path),
            "num_detections": len(detections),
            "detections": detections,
            "action": action,
        }

        summary.append(row)

        out_json = json_dir / f"safety_action_{i:04d}.json"
        out_json.write_text(json.dumps(row, indent=2))

        print(
            f"[FRAME {i:04d}] "
            f"detections={len(detections)} "
            f"action={action['action_type']}"
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("[DONE] output:", out_dir)
    print("[DONE] summary:", out_dir / "summary.json")


if __name__ == "__main__":
    main()
