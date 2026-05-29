import math
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

import omni.usd
from pxr import UsdGeom, Gf, UsdLux

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.sensors.camera import Camera
from isaacsim.core.utils.rotations import euler_angles_to_quat

try:
    from isaacsim.core.prims import Articulation
except Exception:
    try:
        from isaacsim.core.api.articulations import Articulation
    except Exception:
        from omni.isaac.core.articulations import Articulation


PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
ASSET_JSON = PROJECT_ROOT / "assets" / "robotis_ai_worker_assets.json"
REALISTIC_ASSET_JSON = PROJECT_ROOT / "assets" / "realistic_assets.json"

RGB_DIR = PROJECT_ROOT / "outputs" / "rgb_joint_control"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
STAGE_OUT = PROJECT_ROOT / "outputs" / "robotis_joint_control_patrol_stage.usda"

RGB_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# 42번 스크립트 결과를 보고 필요 시 수정
ARTICULATION_PATH_CANDIDATES = [
    "/World/RobotisAIWorker/ffw_bg2_follower",
    "/World/RobotisAIWorker/Model/ffw_bg2_follower",
    "/World/RobotisAIWorker",
]


def load_json(path):
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def add_lighting(stage):
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/DomeLight")
    dome.CreateIntensityAttr(250.0)

    rect = UsdLux.RectLight.Define(stage, "/World/Lights/RectLight_Main")
    rect.CreateIntensityAttr(500.0)
    rect.CreateWidthAttr(6.0)
    rect.CreateHeightAttr(4.0)
    UsdGeom.XformCommonAPI(rect).SetTranslate(Gf.Vec3d(0.0, 0.0, 5.0))


def set_xform_pose(stage, prim_path, x, y, z, yaw):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        UsdGeom.Xform.Define(stage, prim_path)
        prim = stage.GetPrimAtPath(prim_path)

    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(x, y, z))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(yaw)))


def save_rgb(rgb, path):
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


def pick_indices(dof_names, keywords):
    idxs = []
    for i, name in enumerate(dof_names):
        s = name.lower()
        if any(k in s for k in keywords):
            idxs.append(i)
    return idxs


def find_robot_articulation(world):
    for path in ARTICULATION_PATH_CANDIDATES:
        try:
            robot = Articulation(path)
            robot.initialize()
            dof_names = list(robot.dof_names)
            if len(dof_names) > 0:
                print("[SUCCESS] articulation path:", path)
                print("[INFO] dof_count:", len(dof_names))
                print("[INFO] dof_names:", dof_names)
                return robot, path, dof_names
        except Exception as e:
            print("[FAIL] articulation path:", path, e)

    print("[WARN] No usable articulation found. Joint control will be skipped.")
    return None, None, []


def main():
    assets = load_json(ASSET_JSON)
    realistic = load_json(REALISTIC_ASSET_JSON)

    robot_usd = assets.get("selected_usd")
    env_url = realistic.get("environment")

    print("[INFO] robot_usd:", robot_usd)
    print("[INFO] env_url:", env_url)

    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()

    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Lights")
    add_lighting(stage)

    if env_url:
        add_reference_to_stage(env_url, "/World/Warehouse")
    else:
        world.scene.add_default_ground_plane()

    add_reference_to_stage(robot_usd, "/World/RobotisAIWorker")
    set_xform_pose(stage, "/World/RobotisAIWorker", -3.5, -0.5, 0.0, 0.0)

    camera = Camera(
        prim_path="/World/HeadCamera",
        name="head_camera",
        position=np.array([-3.0, -0.5, 1.6]),
        frequency=20,
        resolution=(1280, 720),
    )
    world.scene.add(camera)

    world.reset()
    camera.initialize()

    for _ in range(100):
        world.step(render=True)

    robot, articulation_path, dof_names = find_robot_articulation(world)

    head_idxs = pick_indices(dof_names, ["head", "neck"])
    right_arm_idxs = pick_indices(dof_names, ["arm_r", "right", "r_arm", "shoulder_r", "elbow_r", "wrist_r"])
    left_arm_idxs = pick_indices(dof_names, ["arm_l", "left", "l_arm", "shoulder_l", "elbow_l", "wrist_l"])

    print("[INFO] head_idxs:", head_idxs)
    print("[INFO] right_arm_idxs:", right_arm_idxs)
    print("[INFO] left_arm_idxs:", left_arm_idxs)

    path = [
        (-3.5, -0.5, 0.0),
        (-2.0, -0.5, 0.0),
        (0.0, -0.5, 0.0),
        (2.0, -0.5, 0.0),
        (3.0, 0.4, math.radians(60)),
        (1.0, 1.2, math.radians(160)),
        (-1.5, 1.0, math.radians(200)),
    ]

    poses = []
    for i in range(len(path) - 1):
        x0, y0, yaw0 = path[i]
        x1, y1, yaw1 = path[i + 1]
        for s in range(80):
            t = s / 80.0
            poses.append((
                x0 * (1 - t) + x1 * t,
                y0 * (1 - t) + y1 * t,
                yaw0 * (1 - t) + yaw1 * t,
            ))

    log_path = LOG_DIR / "robotis_joint_control_log.csv"

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "robot_x", "robot_y", "robot_yaw", "head_cmd", "arm_cmd"])

        saved = 0

        for step, (x, y, yaw) in enumerate(poses):
            set_xform_pose(stage, "/World/RobotisAIWorker", x, y, 0.0, yaw)

            head_cmd = 0.35 * math.sin(step * 0.04)
            arm_cmd = 0.45 if 120 < step < 220 else 0.0

            if robot is not None:
                try:
                    q = np.array(robot.get_joint_positions(), dtype=np.float32)

                    for idx in head_idxs[:2]:
                        q[idx] = head_cmd

                    # 오른팔 일부를 inspection pose로 이동
                    for k, idx in enumerate(right_arm_idxs[:4]):
                        q[idx] = arm_cmd * (1.0 if k % 2 == 0 else -0.6)

                    robot.set_joint_positions(q)
                except Exception as e:
                    if step % 50 == 0:
                        print("[WARN] joint control failed:", e)

            cam_forward = 0.85
            cam_height = 1.65
            cam_pos = np.array([
                x + cam_forward * math.cos(yaw),
                y + cam_forward * math.sin(yaw),
                cam_height,
            ])
            cam_rot = euler_angles_to_quat(np.array([math.radians(68), 0.0, yaw - math.pi / 2]))
            camera.set_world_pose(position=cam_pos, orientation=cam_rot)

            world.step(render=True)

            if step % 3 == 0:
                rgb = camera.get_rgb()
                out = RGB_DIR / f"joint_control_frame_{saved:05d}.png"
                if save_rgb(rgb, out):
                    writer.writerow([saved, x, y, yaw, head_cmd, arm_cmd])
                    print("[SAVE]", out)
                    saved += 1

    stage.Export(str(STAGE_OUT))

    print("[DONE] joint control patrol finished")
    print("[DONE] frames:", RGB_DIR)
    print("[DONE] log:", log_path)
    print("[DONE] stage:", STAGE_OUT)

    simulation_app.close()


if __name__ == "__main__":
    main()
