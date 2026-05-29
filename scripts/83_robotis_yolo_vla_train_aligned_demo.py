import math
import json
import time
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--interactive", action="store_true")
parser.add_argument("--max-frames", type=int, default=600)
parser.add_argument("--infer-every", type=int, default=20)
parser.add_argument("--wait-timeout", type=float, default=8.0)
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

LIVE_DIR = ROOT / "outputs" / "live_yolo"
FRAME_DIR = LIVE_DIR / "frames"
JSON_DIR = LIVE_DIR / "json"
OVERLAY_DIR = LIVE_DIR / "overlay"

for d in [FRAME_DIR, JSON_DIR, OVERLAY_DIR]:
    d.mkdir(parents=True, exist_ok=True)

OUT_STAGE = ROOT / "outputs" / "robotis_yolo_vla_train_aligned_stage.usda"


def load_json(path: Path):
    if not path.exists():
        print(f"[WARN] json not found: {path}")
        return {}
    return json.loads(path.read_text())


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


def set_pose(stage, prim_path: str, x: float, y: float, z: float, yaw_rad: float):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        UsdGeom.Xform.Define(stage, prim_path)
        prim = stage.GetPrimAtPath(prim_path)

    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(x, y, z))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(yaw_rad)))


def add_lights(stage):
    UsdGeom.Xform.Define(stage, "/World/Lights")

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/DomeLight")
    dome.CreateIntensityAttr(250.0)

    rect = UsdLux.RectLight.Define(stage, "/World/Lights/RectLight_Main")
    rect.CreateIntensityAttr(700.0)
    rect.CreateWidthAttr(7.0)
    rect.CreateHeightAttr(4.0)
    UsdGeom.XformCommonAPI(rect).SetTranslate(Gf.Vec3d(0.0, 0.0, 5.5))


def add_demo_objects(world, stage):
    # YOLO가 box/rack/pallet/barrel 중심으로 학습되어 있으므로,
    # 데모 객체는 box/barrel을 카메라 정면 쪽에 둔다.
    objects = [
        {
            "path": "/World/DemoBox",
            "name": "demo_box",
            "position": [0.8, -0.25, 0.25],
            "scale": [0.40, 0.40, 0.40],
            "color": [0.0, 0.35, 0.90],
            "label": "box",
        },
        {
            "path": "/World/DemoBarrel",
            "name": "demo_barrel",
            "position": [1.7, 0.35, 0.45],
            "scale": [0.35, 0.35, 0.90],
            "color": [0.85, 0.08, 0.05],
            "label": "barrel",
        },
        {
            "path": "/World/DemoPallet",
            "name": "demo_pallet",
            "position": [0.0, 0.85, 0.12],
            "scale": [0.75, 0.55, 0.18],
            "color": [0.50, 0.30, 0.12],
            "label": "pallet",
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


def set_viewport_camera(camera_path: str):
    try:
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        viewport.camera_path = camera_path
        print(f"[INFO] viewport camera set: {camera_path}")
    except Exception as e:
        print(f"[WARN] viewport camera set failed: {e}")


def wait_yolo_result(frame_id: int, timeout: float):
    json_path = JSON_DIR / f"detections_{frame_id:05d}.json"

    # 현재 frame 결과만 받기 위해 기존 파일 제거
    if json_path.exists():
        json_path.unlink()

    waited = 0.0
    while waited < timeout:
        if json_path.exists():
            try:
                data = json.loads(json_path.read_text())
                return data.get("detections", [])
            except Exception as e:
                print(f"[WARN] read json failed: {e}")
                return []

        time.sleep(0.1)
        waited += 0.1

    print(f"[WARN] YOLO result timeout: frame={frame_id}")
    return []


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


def vla_action(scene):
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
        "reason": "No target object detected.",
    }


def main():
    realistic = load_json(REALISTIC_ASSET_JSON)
    robotis = load_json(ROBOTIS_ASSET_JSON)

    env_url = realistic.get("environment")
    robot_usd = robotis.get("selected_usd")

    print("[INFO] env_url:", env_url)
    print("[INFO] robot_usd:", robot_usd)

    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()

    UsdGeom.Xform.Define(stage, "/World")

    # Load final prebuilt stage as a reference so we don't reconstruct scene here.
    FINAL_STAGE = ROOT / "outputs" / "factory_hero_scene_robotis_ai_worker.usda"
    try:
        add_reference_to_stage(str(FINAL_STAGE), "/World/FinalHeroScene")
        print(f"[INFO] Referenced final stage: {FINAL_STAGE}")
    except Exception as e:
        print(f"[WARN] referencing final stage failed: {e}")

    # Prefer using an internal camera inside the final stage if present,
    # otherwise add a new shoulder camera under /World/Sensors/ShoulderCamera.
    possible_camera_paths = [
        "/World/FinalHeroScene/ShoulderCamera",
        "/World/FinalHeroScene/PerceptionCamera",
        "/World/FinalHeroScene/HeadCamera",
        "/World/FinalHeroScene/Cameras/ShoulderCamera",
    ]

    camera_path = None
    for pth in possible_camera_paths:
        if stage.GetPrimAtPath(pth):
            camera_path = pth
            print(f"[INFO] using camera found in final stage: {camera_path}")
            break

    if camera_path is None:
        camera_path = "/World/Sensors/ShoulderCamera"
        camera = Camera(
            prim_path=camera_path,
            name="shoulder_camera",
            position=np.array([-1.0, -2.0, 1.6]),
            frequency=30,
            resolution=(1024, 768),
        )
        world.scene.add(camera)
        cam_rot = euler_angles_to_quat(np.array([math.radians(65), 0.0, math.radians(25)]))
        world.reset()
        camera.initialize()
        for _ in range(100):
            camera.set_world_pose(position=np.array([-1.0, -2.0, 1.6]), orientation=cam_rot)
            world.step(render=True)
    else:
        # Wrap existing prim with Camera helper so we can call get_rgb()
        camera = Camera(prim_path=camera_path, name="final_camera", frequency=30, resolution=(1024, 768))
        world.scene.add(camera)
        world.reset()
        camera.initialize()
        for _ in range(10):
            world.step(render=True)

    set_viewport_camera(camera_path)

    # ensure cam_rot exists for the loop below
    try:
        cam_rot
    except NameError:
        cam_rot = euler_angles_to_quat(np.array([math.radians(65), 0.0, 0.0]))

    hud_window = ui.Window("YOLO + VLA Isaac Sim Demo", width=620, height=240)
    with hud_window.frame:
        with ui.VStack():
            det_label = ui.Label("Detections: initializing...")
            scene_label = ui.Label("Scene: initializing...")
            action_label = ui.Label("Action: initializing...")
            reason_label = ui.Label("Reason: initializing...")

    print("[INFO] YOLO+VLA train-aligned demo started")
    print("[INFO] Run YOLO server in another terminal first:")
    print("python scripts/vla/92_yolo_file_server.py --model runs/detect/outputs/yolo_runs/robotis_warehouse_smoke/weights/best.pt --conf 0.001 --poll 0.2 --reset")

    frame_id = 0

    try:
        while True:
            # 작은 카메라 흔들림을 줘서 데모가 정지화면처럼 보이지 않게 한다.
            t = frame_id * 0.01
            cam_pos = np.array([
                -2.2 + 0.05 * math.sin(t),
                -2.2,
                1.7 + 0.03 * math.sin(t * 0.5),
            ])
            camera.set_world_pose(position=cam_pos, orientation=cam_rot)

            world.step(render=True)

            if frame_id % args.infer_every == 0:
                rgb = camera.get_rgb()
                frame_path = FRAME_DIR / f"frame_{frame_id:05d}.png"

                if save_rgb(rgb, frame_path):
                    detections = wait_yolo_result(frame_id, args.wait_timeout)
                    scene = build_scene_state(detections)
                    action = vla_action(scene)

                    det_text = ", ".join([
                        f"{d['class']}({d.get('confidence')})"
                        for d in detections[:10]
                    ]) or "none"

                    det_label.text = f"Detections: {det_text}"
                    scene_label.text = f"Nearest: {scene['nearest_target']} / Direction: {scene['nearest_direction']}"
                    action_label.text = f"Action: {action['action_type']}"
                    reason_label.text = f"Reason: {action['reason']}"

                    print(f"[YOLO] frame={frame_id} detections={det_text}")
                    print(f"[VLA]  action={action['action_type']} reason={action['reason']}")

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
