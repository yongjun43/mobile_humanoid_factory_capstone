import math
import os
import json
import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--interactive", action="store_true")
parser.add_argument("--max-frames", type=int, default=900)
parser.add_argument("--infer-every", type=int, default=15)
parser.add_argument("--conf", type=float, default=0.01)
args = parser.parse_args()

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

import omni.usd
import omni.ui as ui
from pxr import UsdGeom, Gf, UsdLux, Semantics

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.sensors.camera import Camera
from isaacsim.core.utils.rotations import euler_angles_to_quat


ROOT = Path.home() / "mobile_humanoid_factory_capstone"
REALISTIC_ASSET_JSON = ROOT / "assets" / "realistic_assets.json"
ROBOTIS_ASSET_JSON = ROOT / "assets" / "robotis_ai_worker_assets.json"

YOLO_PY = ROOT / ".venv_yolo" / "bin" / "python"
YOLO_HELPER = ROOT / "scripts" / "vla" / "91_yolo_predict_image.py"
YOLO_MODEL = ROOT / "runs" / "detect" / "outputs" / "yolo_runs" / "robotis_warehouse_smoke" / "weights" / "best.pt"

LIVE_DIR = ROOT / "outputs" / "live_yolo"
FRAME_DIR = LIVE_DIR / "frames"
OVERLAY_DIR = LIVE_DIR / "overlay"
JSON_DIR = LIVE_DIR / "json"

for d in [FRAME_DIR, OVERLAY_DIR, JSON_DIR]:
    d.mkdir(parents=True, exist_ok=True)

OUT_STAGE = ROOT / "outputs" / "robotis_yolo_vla_live_demo_stage.usda"


def load_json(path: Path):
    if not path.exists():
        print(f"[WARN] json not found: {path}")
        return {}
    return json.loads(path.read_text())


def set_pose(stage, prim_path: str, x: float, y: float, z: float, yaw_rad: float):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        UsdGeom.Xform.Define(stage, prim_path)
        prim = stage.GetPrimAtPath(prim_path)

    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(x, y, z))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(yaw_rad)))


def add_semantic(stage, prim_path: str, label: str):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return

    try:
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)
    except Exception as e:
        print(f"[WARN] semantic failed: {prim_path} -> {label}, {e}")


def add_lights(stage):
    UsdGeom.Xform.Define(stage, "/World/Lights")

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/DomeLight")
    dome.CreateIntensityAttr(250.0)

    rect = UsdLux.RectLight.Define(stage, "/World/Lights/RectLight_Main")
    rect.CreateIntensityAttr(700.0)
    rect.CreateWidthAttr(7.0)
    rect.CreateHeightAttr(4.0)
    UsdGeom.XformCommonAPI(rect).SetTranslate(Gf.Vec3d(0.0, 0.0, 5.5))


def add_target_objects(world, stage):
    objects = [
        {
            "path": "/World/TargetBox",
            "name": "target_box",
            "position": [1.2, -0.35, 0.25],
            "scale": [0.35, 0.35, 0.35],
            "color": [0.0, 0.35, 0.90],
            "label": "box",
        },
        {
            "path": "/World/FallenObject",
            "name": "fallen_object",
            "position": [2.0, 0.15, 0.10],
            "scale": [0.50, 0.28, 0.18],
            "color": [0.75, 0.05, 0.05],
            "label": "fallen_object",
        },
        {
            "path": "/World/SafetyZone",
            "name": "safety_zone",
            "position": [2.8, 0.0, 0.025],
            "scale": [1.3, 1.3, 0.04],
            "color": [0.95, 0.82, 0.05],
            "label": "safety_zone",
        },
        {
            "path": "/World/WorkerDummy",
            "name": "worker_dummy",
            "position": [3.4, 0.7, 0.9],
            "scale": [0.35, 0.25, 1.75],
            "color": [0.95, 0.50, 0.08],
            "label": "worker",
        },
    ]

    for obj in objects:
        world.scene.add(
            FixedCuboid(
                prim_path=obj["path"],
                name=obj["name"],
                position=np.array(obj["position"]),
                scale=np.array(obj["scale"]),
                color=np.array(obj["color"]),
            )
        )
        add_semantic(stage, obj["path"], obj["label"])


def add_detection_markers(world, stage):
    marker_specs = {
        "box": {
            "path": "/World/DetectionMarkers/DetectedBoxMarker",
            "position": [1.2, -0.35, 0.85],
            "color": [0.0, 1.0, 0.0],
        },
        "pallet": {
            "path": "/World/DetectionMarkers/DetectedPalletMarker",
            "position": [0.0, 1.5, 1.0],
            "color": [0.0, 0.7, 1.0],
        },
        "rack": {
            "path": "/World/DetectionMarkers/DetectedRackMarker",
            "position": [0.0, 1.8, 2.2],
            "color": [1.0, 0.8, 0.0],
        },
        "barrel": {
            "path": "/World/DetectionMarkers/DetectedBarrelMarker",
            "position": [1.8, 0.7, 0.9],
            "color": [1.0, 0.0, 0.0],
        },
    }

    UsdGeom.Xform.Define(stage, "/World/DetectionMarkers")

    markers = {}
    for cls, spec in marker_specs.items():
        marker = world.scene.add(
            FixedCuboid(
                prim_path=spec["path"],
                name=f"marker_{cls}",
                position=np.array(spec["position"]),
                scale=np.array([0.18, 0.18, 0.18]),
                color=np.array(spec["color"]),
            )
        )
        # 처음에는 바닥 아래로 숨김
        set_pose(stage, spec["path"], spec["position"][0], spec["position"][1], -5.0, 0.0)
        markers[cls] = spec

    return markers


def update_markers(stage, markers, detected_classes):
    for cls, spec in markers.items():
        pos = spec["position"]
        if cls in detected_classes:
            # 보이면 위쪽에 표시
            set_pose(stage, spec["path"], pos[0], pos[1], pos[2], 0.0)
        else:
            # 안 보이면 숨김
            set_pose(stage, spec["path"], pos[0], pos[1], -5.0, 0.0)


def first_person_over_shoulder_camera_pose(x, y, yaw):
    back_offset = 0.45
    lateral_offset = -0.12
    height = 1.68

    cam_x = x - back_offset * math.cos(yaw) - lateral_offset * math.sin(yaw)
    cam_y = y - back_offset * math.sin(yaw) + lateral_offset * math.cos(yaw)
    cam_z = height

    cam_rot = euler_angles_to_quat(
        np.array([math.radians(64), 0.0, yaw - math.pi / 2])
    )

    return np.array([cam_x, cam_y, cam_z]), cam_rot


def save_rgb(rgb, path: Path):
    if rgb is None:
        return False

    arr = np.asarray(rgb)
    if arr.ndim != 3:
        return False

    if arr.shape[-1] == 4:
        arr = arr[:, :, :3]

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return True


def direction_from_center(xc):
    if xc < 0.33:
        return "front_left"
    if xc > 0.66:
        return "front_right"
    return "front_center"


def build_scene_state(detections):
    normalized = []
    for d in detections:
        xywh = d.get("bbox_xywh_norm", [0.5, 0.5, 0.0, 0.0])
        normalized.append({
            "class": d["class"],
            "confidence": d.get("confidence"),
            "bbox_xywh_norm": xywh,
            "relative_direction": direction_from_center(xywh[0]),
            "area_norm": round(xywh[2] * xywh[3], 6),
        })

    def has(cls):
        return any(d["class"] == cls for d in normalized)

    nearest = None
    for cls in ["box", "pallet", "barrel", "forklift", "rack"]:
        candidates = [d for d in normalized if d["class"] == cls]
        if candidates:
            candidates.sort(key=lambda x: x["area_norm"], reverse=True)
            nearest = candidates[0]
            break

    return {
        "has_box": has("box"),
        "has_rack": has("rack"),
        "has_pallet": has("pallet"),
        "has_forklift": has("forklift"),
        "has_barrel": has("barrel"),
        "nearest_target": nearest["class"] if nearest else None,
        "nearest_direction": nearest["relative_direction"] if nearest else None,
        "detections": normalized,
    }


def angular_from_direction(direction):
    if direction == "front_left":
        return 0.25
    if direction == "front_right":
        return -0.25
    return 0.0


def vla_style_action(scene):
    if scene["has_forklift"]:
        direction = scene["nearest_direction"] or "front_center"
        return {
            "action_type": "slow_down_and_avoid_forklift",
            "linear_x": 0.03,
            "angular_z": -angular_from_direction(direction),
            "head_yaw": angular_from_direction(direction),
            "head_pitch": 0.05,
            "arm_pose": "neutral",
            "reason": "Forklift detected. Slow down and avoid obstacle area.",
        }

    if scene["has_box"]:
        direction = scene["nearest_direction"] or "front_center"
        return {
            "action_type": "inspect_box",
            "linear_x": 0.06,
            "angular_z": angular_from_direction(direction),
            "head_yaw": angular_from_direction(direction),
            "head_pitch": 0.10,
            "arm_pose": "inspection",
            "reason": "Box detected. Approach slowly and perform inspection pose.",
        }

    if scene["has_pallet"]:
        return {
            "action_type": "approach_pallet_area",
            "linear_x": 0.10,
            "angular_z": 0.0,
            "head_yaw": 0.0,
            "head_pitch": 0.05,
            "arm_pose": "neutral",
            "reason": "Pallet detected. Continue approach for logistics inspection.",
        }

    if scene["has_barrel"]:
        direction = scene["nearest_direction"] or "front_center"
        return {
            "action_type": "avoid_barrel",
            "linear_x": 0.05,
            "angular_z": -angular_from_direction(direction),
            "head_yaw": angular_from_direction(direction),
            "head_pitch": 0.0,
            "arm_pose": "neutral",
            "reason": "Barrel detected. Treat as obstacle and avoid.",
        }

    return {
        "action_type": "continue_patrol",
        "linear_x": 0.18,
        "angular_z": 0.0,
        "head_yaw": 0.0,
        "head_pitch": 0.0,
        "arm_pose": "neutral",
        "reason": "No target object detecteddef run_yolo(frame_path: Path, frame_id: int):
    """
    YOLO를 subprocess로 매번 실행하지 않는다.
    별도 Terminal에서 scripts/vla/92_yolo_file_server.py가 실행 중이라고 가정하고,
    해당 서버가 생성하는 detections_XXXXX.json / overlay_XXXXX.png를 기다린다.
    """
    out_json = JSON_DIR / f"detections_{frame_id:05d}.json"
    out_img = OVERLAY_DIR / f"overlay_{frame_id:05d}.png"

    # 이전 결과가 남아 있으면 삭제해서 현재 frame 기준 결과만 받는다.
    if out_json.exists():
        out_json.unlink()
    if out_img.exists():
        out_img.unlink()

    # YOLO server가 파일을 감지하고 처리할 시간을 기다림
    wait_sec = 0.0
    timeout_sec = 8.0

    while wait_sec < timeout_sec:
        if out_json.exists():
            try:
                data = json.loads(out_json.read_text())
                return data.get("detections", []), out_img if out_img.exists() else None
            except Exception as e:
                print(f"[WARN] failed to read YOLO json: {e}")
                return [], None

        time.sleep(0.1)
        wait_sec += 0.1

    print(f"[WARN] YOLO server timeout for frame={frame_id}. Is 92_yolo_file_server.py running?")
    return [], None

), out_img


def set_viewport_camera(camera_path: str):
    try:
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        viewport.camera_path = camera_path
        print(f"[INFO] viewport camera set: {camera_path}")
    except Exception as e:
        print(f"[WARN] viewport camera set failed: {e}")


def main():
    if not YOLO_PY.exists():
        raise FileNotFoundError(f"YOLO python not found: {YOLO_PY}")
    if not YOLO_MODEL.exists():
        raise FileNotFoundError(f"YOLO model not found: {YOLO_MODEL}")
    if not YOLO_HELPER.exists():
        raise FileNotFoundError(f"YOLO helper not found: {YOLO_HELPER}")

    realistic = load_json(REALISTIC_ASSET_JSON)
    robotis = load_json(ROBOTIS_ASSET_JSON)

    env_url = realistic.get("environment")
    robot_usd = robotis.get("selected_usd")

    print("[INFO] env_url:", env_url)
    print("[INFO] robot_usd:", robot_usd)
    print("[INFO] yolo_model:", YOLO_MODEL)

    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()

    UsdGeom.Xform.Define(stage, "/World")
    add_lights(stage)

    if env_url:
        add_reference_to_stage(env_url, "/World/Warehouse")
        add_semantic(stage, "/World/Warehouse", "warehouse")
    else:
        world.scene.add_default_ground_plane()

    if robot_usd and Path(robot_usd).exists():
        add_reference_to_stage(robot_usd, "/World/RobotisAIWorker")
        add_semantic(stage, "/World/RobotisAIWorker", "ai_worker")
    else:
        world.scene.add(
            FixedCuboid(
                prim_path="/World/RobotisAIWorker",
                name="fallback_robot",
                position=np.array([-2.5, -0.6, 0.5]),
                scale=np.array([0.6, 0.4, 1.0]),
                color=np.array([0.1, 0.1, 0.1]),
            )
        )

    add_target_objects(world, stage)
    markers = {}  # marker disabled for stable YOLO+VLA demo

    robot_root = "/World/RobotisAIWorker"
    x, y, yaw = -2.5, -0.6, 0.0
    set_pose(stage, robot_root, x, y, 0.0, yaw)

    camera_path = "/World/RobotisAIWorker/OverShoulderCamera"
    camera = Camera(
        prim_path=camera_path,
        name="over_shoulder_camera",
        position=np.array([0.0, 0.0, 1.6]),
        frequency=30,
        resolution=(1280, 720),
    )
    world.scene.add(camera)

    world.reset()
    camera.initialize()

    # Isaac Sim 내부 HUD
    hud_window = ui.Window("YOLO + VLA Live Demo", width=520, height=220)
    with hud_window.frame:
        with ui.VStack():
            det_label = ui.Label("Detections: initializing...")
            action_label = ui.Label("Action: initializing...")
            reason_label = ui.Label("Reason: initializing...")

    for _ in range(100):
        cam_pos, cam_rot = first_person_over_shoulder_camera_pose(x, y, yaw)
        camera.set_world_pose(position=cam_pos, orientation=cam_rot)
        world.step(render=True)

    set_viewport_camera(camera_path)

    patrol = [
        (-2.5, -0.6, 0.0),
        (-1.2, -0.6, 0.0),
        (0.0, -0.6, 0.0),
        (1.2, -0.4, math.radians(8)),
        (2.2, -0.1, math.radians(18)),
        (2.8, 0.4, math.radians(35)),
    ]

    poses = []
    for i in range(len(patrol) - 1):
        x0, y0, yaw0 = patrol[i]
        x1, y1, yaw1 = patrol[i + 1]
        for s in range(90):
            t = s / 90.0
            poses.append((
                x0 * (1 - t) + x1 * t,
                y0 * (1 - t) + y1 * t,
                yaw0 * (1 - t) + yaw1 * t,
            ))

    print("[INFO] live YOLO + VLA demo started")
    print("[INFO] Viewport camera: /World/RobotisAIWorker/OverShoulderCamera")
    print("[INFO] Ctrl+C to stop")

    frame_id = 0
    latest_action = vla_style_action(build_scene_state([]))

    try:
        while True:
            for x, y, yaw in poses:
                # 최근 VLA action을 로봇 yaw에 약하게 반영
                yaw = yaw + latest_action["angular_z"] * 0.15

                set_pose(stage, robot_root, x, y, 0.0, yaw)

                cam_pos, cam_rot = first_person_over_shoulder_camera_pose(x, y, yaw + latest_action["head_yaw"])
                camera.set_world_pose(position=cam_pos, orientation=cam_rot)

                world.step(render=True)

                if frame_id % args.infer_every == 0:
                    rgb = camera.get_rgb()
                    frame_path = FRAME_DIR / f"frame_{frame_id:05d}.png"

                    if save_rgb(rgb, frame_path):
                        detections, overlay_path = run_yolo(frame_path, frame_id)

                        scene = build_scene_state(detections)
                        latest_action = vla_style_action(scene)

                        detected_classes = sorted(set(d["class"] for d in detections))
                        # marker update는 Xform op warning이 반복되어 현재 데모에서는 비활성화.
                        # YOLO 결과는 HUD와 overlay image로 확인한다.
                        # update_markers(stage, markers, detected_classes)

                        det_text = ", ".join([
                            f"{d['class']}({d.get('confidence')})"
                            for d in detections[:8]
                        ]) or "none"

                        det_label.text = f"Detections: {det_text}"
                        action_label.text = f"Action: {latest_action['action_type']}"
                        reason_label.text = f"Reason: {latest_action['reason']}"

                        print(f"[YOLO] frame={frame_id} detections={det_text}")
                        print(f"[VLA]  action={latest_action['action_type']} reason={latest_action['reason']}")

                frame_id += 1

                if not args.interactive and frame_id >= args.max_frames:
                    stage.Export(str(OUT_STAGE))
                    print("[DONE] stage exported:", OUT_STAGE)
                    simulation_app.close()
                    return

    except KeyboardInterrupt:
        print("[INFO] stopping demo")
        stage.Export(str(OUT_STAGE))
        print("[DONE] stage exported:", OUT_STAGE)

    simulation_app.close()


if __name__ == "__main__":
    main()
