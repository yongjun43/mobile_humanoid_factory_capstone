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

try:
    from pxr import Semantics
    HAS_SEMANTICS = True
except Exception:
    HAS_SEMANTICS = False

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.sensors.camera import Camera
from isaacsim.core.utils.rotations import euler_angles_to_quat


PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
ASSET_JSON = PROJECT_ROOT / "assets" / "robotis_ai_worker_assets.json"

RGB_DIR = PROJECT_ROOT / "outputs" / "rgb_robotis_tracking"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
STAGE_OUT = PROJECT_ROOT / "outputs" / "robotis_ai_worker_factory_stage.usda"

RGB_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def load_robotis_asset():
    if not ASSET_JSON.exists():
        return None
    with open(ASSET_JSON, "r") as f:
        data = json.load(f)
    return data.get("selected_usd")


def set_semantic_label(stage, prim_path: str, label: str):
    if not HAS_SEMANTICS:
        return

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return

    try:
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)
    except Exception as e:
        print(f"[WARN] semantic failed: {prim_path}={label}, {e}")


def set_xform_pose(stage, prim_path: str, x: float, y: float, z: float, yaw_rad: float):
    prim = stage.GetPrimAtPath(prim_path)

    if not prim or not prim.IsValid():
        UsdGeom.Xform.Define(stage, prim_path)
        prim = stage.GetPrimAtPath(prim_path)

    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(x, y, z))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(yaw_rad)))


def look_at_quat(eye, target, up=np.array([0.0, 0.0, 1.0])):
    """
    USD/Isaac camera convention:
    - camera looks along local -Z
    - local +Y is up
    Returns quaternion in [w, x, y, z].
    """
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    forward = target - eye
    forward = forward / (np.linalg.norm(forward) + 1e-9)

    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right = right / (np.linalg.norm(right) + 1e-9)

    true_up = np.cross(right, forward)
    true_up = true_up / (np.linalg.norm(true_up) + 1e-9)

    # columns are local X, local Y, local Z in world coordinates
    R = np.eye(3)
    R[:, 0] = right
    R[:, 1] = true_up
    R[:, 2] = -forward

    trace = np.trace(R)

    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    return np.array([qw, qx, qy, qz], dtype=np.float64)


def add_lights(stage):
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(700.0)

    distant = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
    distant.CreateIntensityAttr(1200.0)
    distant.CreateAngleAttr(0.5)

    api = UsdGeom.XformCommonAPI(distant.GetPrim())
    api.SetRotate(Gf.Vec3f(-45.0, 0.0, 35.0))


def add_factory_world(world: World, stage):
    world.scene.add_default_ground_plane()

    world.scene.add(
        FixedCuboid(
            prim_path="/World/Factory/Floor",
            name="factory_floor",
            position=np.array([0.0, 0.0, -0.025]),
            scale=np.array([12.0, 8.0, 0.05]),
            color=np.array([0.82, 0.82, 0.78]),
        )
    )
    set_semantic_label(stage, "/World/Factory/Floor", "floor")

    wall_specs = [
        ("wall_north", [0.0, 4.0, 1.0], [12.0, 0.08, 2.0]),
        ("wall_south", [0.0, -4.0, 1.0], [12.0, 0.08, 2.0]),
        ("wall_east", [6.0, 0.0, 1.0], [0.08, 8.0, 2.0]),
        ("wall_west", [-6.0, 0.0, 1.0], [0.08, 8.0, 2.0]),
    ]

    for name, pos, scale in wall_specs:
        path = f"/World/Factory/{name}"
        world.scene.add(
            FixedCuboid(
                prim_path=path,
                name=name,
                position=np.array(pos),
                scale=np.array(scale),
                color=np.array([0.55, 0.55, 0.55]),
            )
        )
        set_semantic_label(stage, path, "wall")

    rack_positions = [
        (-3.5, 1.8), (-2.2, 1.8), (-0.9, 1.8), (0.4, 1.8), (1.7, 1.8), (3.0, 1.8),
        (-3.5, -1.8), (-2.2, -1.8), (-0.9, -1.8), (0.4, -1.8), (1.7, -1.8), (3.0, -1.8),
    ]

    for i, (x, y) in enumerate(rack_positions):
        path = f"/World/Factory/Rack_{i:02d}"
        world.scene.add(
            FixedCuboid(
                prim_path=path,
                name=f"rack_{i:02d}",
                position=np.array([x, y, 0.75]),
                scale=np.array([0.8, 0.35, 1.5]),
                color=np.array([0.22, 0.28, 0.36]),
            )
        )
        set_semantic_label(stage, path, "rack")

    objects = [
        ("Box_00", [-4.0, 0.2, 0.20], [0.35, 0.35, 0.35], [0.0, 0.35, 0.90], "box"),
        ("Box_01", [-2.8, -0.2, 0.20], [0.35, 0.35, 0.35], [0.0, 0.35, 0.90], "box"),
        ("Conveyor", [0.0, 3.0, 0.35], [5.0, 0.5, 0.35], [0.08, 0.08, 0.08], "conveyor"),
        ("SafetyZone", [3.5, 0.0, 0.015], [1.2, 1.2, 0.03], [0.95, 0.85, 0.05], "safety_zone"),
        ("WorkerDummy", [3.2, 0.6, 0.85], [0.35, 0.25, 1.7], [0.95, 0.45, 0.1], "worker"),
        ("FallenObject", [0.8, -0.25, 0.08], [0.45, 0.25, 0.15], [0.75, 0.05, 0.05], "fallen_object"),
    ]

    for name, pos, scale, color, label in objects:
        path = f"/World/Factory/{name}"
        world.scene.add(
            FixedCuboid(
                prim_path=path,
                name=name.lower(),
                position=np.array(pos),
                scale=np.array(scale),
                color=np.array(color),
            )
        )
        set_semantic_label(stage, path, label)


class RobotisAIWorkerSim:
    def __init__(self, world: World, stage, robot_usd: str | None):
        self.world = world
        self.stage = stage
        self.root_path = "/World/RobotisAIWorker"
        self.pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        UsdGeom.Xform.Define(stage, self.root_path)

        if robot_usd and Path(robot_usd).exists():
            print(f"[INFO] Referencing ROBOTIS AI Worker USD: {robot_usd}")
            add_reference_to_stage(robot_usd, f"{self.root_path}/Model")
            set_semantic_label(stage, f"{self.root_path}/Model", "robotis_ai_worker")
            self.using_real_asset = True
        else:
            print("[WARN] ROBOTIS AI Worker USD not found. using visual fallback blocks.")
            self.using_real_asset = False
            self._add_visual_fallback()

        # 모델이 너무 작거나 카메라 위치가 불명확할 수 있으므로 head camera marker만 공통 추가
        self.world.scene.add(
            FixedCuboid(
                prim_path=f"{self.root_path}/HeadCameraMarker",
                name="robotis_head_camera_marker",
                position=np.array([0.35, 0.0, 1.45]),
                scale=np.array([0.08, 0.08, 0.06]),
                color=np.array([0.0, 0.65, 1.0]),
            )
        )
        set_semantic_label(stage, f"{self.root_path}/HeadCameraMarker", "camera")

        self.world.scene.add(
            FixedCuboid(
                prim_path=f"{self.root_path}/DebugRedMarker",
                name="robotis_debug_red_marker",
                position=np.array([0.0, 0.0, 2.2]),
                scale=np.array([0.25, 0.25, 0.25]),
                color=np.array([1.0, 0.0, 0.0]),
            )
        )
        set_semantic_label(stage, f"{self.root_path}/DebugRedMarker", "debug_marker")

    def _add_visual_fallback(self):
        parts = [
            ("Base", [0.0, 0.0, 0.25], [0.65, 0.48, 0.22], [0.05, 0.12, 0.22], "mobile_base"),
            ("Torso", [0.0, 0.0, 0.85], [0.32, 0.25, 0.65], [0.18, 0.18, 0.20], "torso"),
            ("Head", [0.0, 0.0, 1.42], [0.24, 0.20, 0.20], [0.02, 0.02, 0.02], "head"),
            ("LeftArm", [0.0, 0.42, 0.95], [0.10, 0.13, 0.50], [0.10, 0.10, 0.12], "arm"),
            ("RightArm", [0.0, -0.42, 0.95], [0.10, 0.13, 0.50], [0.10, 0.10, 0.12], "arm"),
        ]

        for name, pos, scale, color, label in parts:
            path = f"{self.root_path}/{name}"
            self.world.scene.add(
                FixedCuboid(
                    prim_path=path,
                    name=f"robotis_{name.lower()}",
                    position=np.array(pos),
                    scale=np.array(scale),
                    color=np.array(color),
                )
            )
            set_semantic_label(self.stage, path, label)

    def set_pose(self, x, y, yaw):
        self.pose[:] = [x, y, yaw]
        set_xform_pose(self.stage, self.root_path, x, y, 0.0, yaw)

    def get_camera_pose(self):
        x, y, yaw = self.pose

        cam_forward = 0.75
        cam_height = 1.55

        cam_x = x + cam_forward * math.cos(yaw)
        cam_y = y + cam_forward * math.sin(yaw)
        cam_z = cam_height

        cam_pos = np.array([cam_x, cam_y, cam_z])
        cam_rot = euler_angles_to_quat(np.array([math.radians(70), 0.0, yaw - math.pi / 2]))

        return cam_pos, cam_rot


def interpolate_path(points, steps_per_segment=80):
    poses = []

    for i in range(len(points) - 1):
        x0, y0, yaw0 = points[i]
        x1, y1, yaw1 = points[i + 1]

        for s in range(steps_per_segment):
            t = s / steps_per_segment
            x = x0 * (1 - t) + x1 * t
            y = y0 * (1 - t) + y1 * t
            yaw = yaw0 * (1 - t) + yaw1 * t
            poses.append((x, y, yaw))

    return poses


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


def main():
    # Clean old frames to avoid ffmpeg mixing stale images.
    for old in RGB_DIR.glob("robotis_ai_worker_frame_*.png"):
        old.unlink()

    robot_usd = load_robotis_asset()
    print(f"[INFO] selected ROBOTIS AI Worker USD: {robot_usd}")

    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()

    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Factory")

    add_lights(stage)
    add_factory_world(world, stage)

    robot = RobotisAIWorkerSim(world, stage, robot_usd)

    camera = Camera(
        prim_path="/World/TrackingCamera",
        name="tracking_camera",
        position=np.array([-2.8, -2.8, 2.2]),
        frequency=20,
        resolution=(1280, 720),
    )
    world.scene.add(camera)
    set_semantic_label(stage, "/World/RobotisAIWorker/HeadCamera", "rgb_camera")

    world.reset()
    camera.initialize()

    patrol_path = [
        (-4.5, -0.4, 0.0),
        (-2.0, -0.4, 0.0),
        (0.0, -0.4, 0.0),
        (2.0, -0.4, 0.0),
        (3.5, -0.2, math.radians(45)),
        (3.5, 1.2, math.radians(90)),
        (1.5, 1.2, math.radians(180)),
        (-1.5, 1.2, math.radians(180)),
        (-4.0, 0.5, math.radians(210)),
    ]

    poses = interpolate_path(patrol_path, steps_per_segment=60)
    log_path = LOG_DIR / "robotis_ai_worker_camera_pose.csv"

    print("[INFO] warm-up rendering")
    for _ in range(80):
        world.step(render=True)

    print("[INFO] start ROBOTIS AI Worker patrol simulation")

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "robot_x", "robot_y", "robot_yaw_rad", "cam_x", "cam_y", "cam_z"])

        saved = 0

        for idx, (x, y, yaw) in enumerate(poses):
            robot.set_pose(x, y, yaw)

            # Tracking third-person camera.
            # Keep the robot and debug marker in view.
            target = np.array([x, y, 1.1])
            cam_pos = np.array([x - 2.8, y - 2.8, 2.2])
            cam_rot = look_at_quat(cam_pos, target)
            camera.set_world_pose(position=cam_pos, orientation=cam_rot)

            world.step(render=True)

            if idx % 3 == 0:
                rgb = camera.get_rgb()
                out_path = RGB_DIR / f"robotis_ai_worker_frame_{saved:05d}.png"

                if save_rgb(rgb, out_path):
                    writer.writerow([saved, x, y, yaw, cam_pos[0], cam_pos[1], cam_pos[2]])
                    print(f"[SAVE] {out_path}")
                    saved += 1
                else:
                    print(f"[WARN] RGB not ready at step={idx}")

    print("[INFO] exporting stage")
    stage.Export(str(STAGE_OUT))

    print("[DONE] ROBOTIS AI Worker simulation finished")
    print(f"[DONE] RGB frames: {RGB_DIR}")
    print(f"[DONE] Pose log: {log_path}")
    print(f"[DONE] Stage: {STAGE_OUT}")

    simulation_app.close()


if __name__ == "__main__":
    main()
