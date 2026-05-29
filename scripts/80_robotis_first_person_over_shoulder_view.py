import math
import json
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--interactive", action="store_true", help="Keep Isaac Sim GUI running until Ctrl+C")
parser.add_argument("--save-frames", action="store_true", help="Save RGB frames")
parser.add_argument("--max-frames", type=int, default=600)
args = parser.parse_args()

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

import omni.usd
from pxr import UsdGeom, Gf, UsdLux, Semantics

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.sensors.camera import Camera
from isaacsim.core.utils.rotations import euler_angles_to_quat


ROOT = Path.home() / "mobile_humanoid_factory_capstone"
REALISTIC_ASSET_JSON = ROOT / "assets" / "realistic_assets.json"
ROBOTIS_ASSET_JSON = ROOT / "assets" / "robotis_ai_worker_assets.json"

OUT_RGB = ROOT / "outputs" / "rgb_robotis_over_shoulder"
OUT_RGB.mkdir(parents=True, exist_ok=True)

OUT_STAGE = ROOT / "outputs" / "robotis_over_shoulder_view_stage.usda"


def load_json(path: Path):
    if not path.exists():
        print(f"[WARN] json not found: {path}")
        return {}
    with open(path, "r") as f:
        return json.load(f)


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
    rect.CreateIntensityAttr(650.0)
    rect.CreateWidthAttr(7.0)
    rect.CreateHeightAttr(4.0)
    UsdGeom.XformCommonAPI(rect).SetTranslate(Gf.Vec3d(0.0, 0.0, 5.5))


def add_target_objects(world, stage):
    # 카메라 앞쪽에서 확인할 수 있는 검사 대상 객체들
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
        print(f"[INFO] active viewport camera set to: {camera_path}")
    except Exception as e:
        print(f"[WARN] viewport camera set failed: {e}")


def first_person_over_shoulder_camera_pose(x, y, yaw):
    """
    로봇 1인칭 느낌을 유지하되, 로봇 상체/어깨/팔 일부가 살짝 보이도록
    카메라를 head보다 약간 뒤/위에 둔다.
    """
    # 기존 완전 1인칭이면 robot이 안 보이므로, 뒤쪽으로 살짝 뺀다.
    back_offset = 0.42
    lateral_offset = -0.10
    height = 1.68

    cam_x = x - back_offset * math.cos(yaw) - lateral_offset * math.sin(yaw)
    cam_y = y - back_offset * math.sin(yaw) + lateral_offset * math.cos(yaw)
    cam_z = height

    # 기존 head camera보다 아래를 조금 더 보게 한다.
    pitch_down = math.radians(64)
    cam_rot = euler_angles_to_quat(
        np.array([pitch_down, 0.0, yaw - math.pi / 2])
    )

    return np.array([cam_x, cam_y, cam_z]), cam_rot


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
    add_lights(stage)

    if env_url:
        print("[INFO] loading warehouse:", env_url)
        add_reference_to_stage(env_url, "/World/Warehouse")
        add_semantic(stage, "/World/Warehouse", "warehouse")
    else:
        print("[WARN] warehouse missing. using ground plane.")
        world.scene.add_default_ground_plane()

    if robot_usd and Path(robot_usd).exists():
        print("[INFO] loading ROBOTIS AI Worker:", robot_usd)
        add_reference_to_stage(robot_usd, "/World/RobotisAIWorker")
        add_semantic(stage, "/World/RobotisAIWorker", "ai_worker")
    else:
        print("[WARN] robot usd missing. creating fallback body.")
        world.scene.add(
            FixedCuboid(
                prim_path="/World/RobotisAIWorker",
                name="fallback_robot",
                position=np.array([-2.5, -0.5, 0.5]),
                scale=np.array([0.6, 0.4, 1.0]),
                color=np.array([0.1, 0.1, 0.1]),
            )
        )

    add_target_objects(world, stage)

    # 초기 로봇 위치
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

    for _ in range(100):
        cam_pos, cam_rot = first_person_over_shoulder_camera_pose(x, y, yaw)
        camera.set_world_pose(position=cam_pos, orientation=cam_rot)
        world.step(render=True)

    set_viewport_camera(camera_path)

    # 순찰 경로. 너무 멀리 가지 않게 중앙 통로 중심.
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

    print("[INFO] starting over-shoulder first-person patrol")
    print("[INFO] GUI에서 카메라 뷰가 안 보이면 Viewport 카메라를 /World/RobotisAIWorker/OverShoulderCamera 로 선택하세요.")

    frame_id = 0

    try:
        while True:
            for x, y, yaw in poses:
                set_pose(stage, robot_root, x, y, 0.0, yaw)

                cam_pos, cam_rot = first_person_over_shoulder_camera_pose(x, y, yaw)
                camera.set_world_pose(position=cam_pos, orientation=cam_rot)

                world.step(render=True)

                if args.save_frames and frame_id < args.max_frames and frame_id % 3 == 0:
                    rgb = camera.get_rgb()
                    out = OUT_RGB / f"over_shoulder_{frame_id:05d}.png"
                    if save_rgb(rgb, out):
                        print("[SAVE]", out)

                frame_id += 1

                if not args.interactive and frame_id >= args.max_frames:
                    stage.Export(str(OUT_STAGE))
                    print("[DONE] stage exported:", OUT_STAGE)
                    print("[DONE] RGB dir:", OUT_RGB)
                    simulation_app.close()
                    return

            if not args.interactive and frame_id >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("[INFO] Ctrl+C received. exporting stage...")
        stage.Export(str(OUT_STAGE))
        print("[DONE] stage exported:", OUT_STAGE)

    simulation_app.close()


if __name__ == "__main__":
    main()
