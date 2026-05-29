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
from pxr import UsdGeom, Gf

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
ASSET_JSON = PROJECT_ROOT / "assets" / "resolved_assets.json"

RGB_DIR = PROJECT_ROOT / "outputs" / "rgb"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
STAGE_OUT = PROJECT_ROOT / "outputs" / "open_asset_mobile_humanoid_stage.usda"

RGB_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def load_resolved_assets():
    if not ASSET_JSON.exists():
        print(f"[WARN] resolved asset file not found: {ASSET_JSON}")
        return {"robot": None, "environment": None, "manipulator": None}

    with open(ASSET_JSON, "r") as f:
        return json.load(f)


def set_semantic_label(stage, prim_path: str, label: str):
    if not HAS_SEMANTICS:
        print(f"[WARN] Semantics module unavailable. skip label: {prim_path}={label}")
        return

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        print(f"[WARN] invalid prim for semantics: {prim_path}")
        return

    try:
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)
        print(f"[SEMANTIC] {prim_path} -> {label}")
    except Exception as e:
        print(f"[WARN] semantic label failed: {prim_path}, {label}, {e}")


def set_xform_pose(stage, prim_path: str, x: float, y: float, z: float, yaw_rad: float):
    prim = stage.GetPrimAtPath(prim_path)

    if not prim or not prim.IsValid():
        UsdGeom.Xform.Define(stage, prim_path)
        prim = stage.GetPrimAtPath(prim_path)

    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(x, y, z))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(yaw_rad)))


def add_fallback_factory(world: World, stage):
    print("[INFO] Creating fallback smart factory objects")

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


def add_factory_objects(world: World, stage):
    print("[INFO] Adding custom factory process objects")

    objects = [
        {
            "path": "/World/Factory/Box_00",
            "name": "box_00",
            "position": [-4.0, 0.2, 0.20],
            "scale": [0.35, 0.35, 0.35],
            "color": [0.0, 0.35, 0.90],
            "label": "box",
        },
        {
            "path": "/World/Factory/Box_01",
            "name": "box_01",
            "position": [-2.8, -0.2, 0.20],
            "scale": [0.35, 0.35, 0.35],
            "color": [0.0, 0.35, 0.90],
            "label": "box",
        },
        {
            "path": "/World/Factory/Conveyor",
            "name": "conveyor",
            "position": [0.0, 3.0, 0.35],
            "scale": [5.0, 0.5, 0.35],
            "color": [0.08, 0.08, 0.08],
            "label": "conveyor",
        },
        {
            "path": "/World/Factory/SafetyZone",
            "name": "safety_zone",
            "position": [3.5, 0.0, 0.015],
            "scale": [1.2, 1.2, 0.03],
            "color": [0.95, 0.85, 0.05],
            "label": "safety_zone",
        },
        {
            "path": "/World/Factory/WorkerDummy",
            "name": "worker_dummy",
            "position": [3.2, 0.6, 0.85],
            "scale": [0.35, 0.25, 1.7],
            "color": [0.95, 0.45, 0.1],
            "label": "worker",
        },
        {
            "path": "/World/Factory/FallenObject",
            "name": "fallen_object",
            "position": [0.8, -0.25, 0.08],
            "scale": [0.45, 0.25, 0.15],
            "color": [0.75, 0.05, 0.05],
            "label": "fallen_object",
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
        set_semantic_label(stage, obj["path"], obj["label"])


class MobileHumanoidOverlay:
    def __init__(self, world: World, stage, robot_url=None):
        self.world = world
        self.stage = stage
        self.root_path = "/World/Robot"
        self.pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        UsdGeom.Xform.Define(stage, self.root_path)

        if robot_url:
            print(f"[INFO] Adding robot reference: {robot_url}")
            try:
                add_reference_to_stage(robot_url, f"{self.root_path}/BaseAsset")
                set_semantic_label(stage, f"{self.root_path}/BaseAsset", "mobile_robot")
                self.has_robot_asset = True
            except Exception as e:
                print(f"[WARN] robot reference failed. fallback visual base will be used. {e}")
                self.has_robot_asset = False
        else:
            print("[WARN] robot_url is None. fallback visual base will be used.")
            self.has_robot_asset = False

        self._add_overlay_parts()

    def _add_overlay_parts(self):
        parts = [
            ("fallback_base", [0.0, 0.0, 0.20], [0.50, 0.38, 0.18], [0.05, 0.12, 0.22], "mobile_base"),
            ("torso", [0.0, 0.0, 0.78], [0.30, 0.24, 0.55], [0.18, 0.18, 0.20], "torso"),
            ("head", [0.0, 0.0, 1.28], [0.23, 0.18, 0.18], [0.02, 0.02, 0.02], "head"),
            ("left_arm", [0.0, 0.35, 0.90], [0.09, 0.12, 0.42], [0.10, 0.10, 0.12], "arm"),
            ("right_arm", [0.0, -0.35, 0.90], [0.09, 0.12, 0.42], [0.10, 0.10, 0.12], "arm"),
            ("camera_block", [0.30, 0.0, 1.32], [0.08, 0.08, 0.06], [0.0, 0.65, 1.0], "camera"),
        ]

        for name, pos, scale, color, label in parts:
            path = f"{self.root_path}/{name}"

            self.world.scene.add(
                FixedCuboid(
                    prim_path=path,
                    name=f"robot_{name}",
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

        cam_forward = 0.65
        cam_height = 1.45

        cam_x = x + cam_forward * math.cos(yaw)
        cam_y = y + cam_forward * math.sin(yaw)
        cam_z = cam_height

        cam_pos = np.array([cam_x, cam_y, cam_z])

        cam_rot = euler_angles_to_quat(
            np.array([math.radians(70), 0.0, yaw - math.pi / 2])
        )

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
    resolved = load_resolved_assets()
    robot_url = resolved.get("robot")
    env_url = resolved.get("environment")

    print("[INFO] Creating World")
    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()

    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Factory")

    if env_url:
        print(f"[INFO] Adding environment reference: {env_url}")
        try:
            add_reference_to_stage(env_url, "/World/Factory/OpenEnvironment")
        except Exception as e:
            print(f"[WARN] environment reference failed: {e}")
            add_fallback_factory(world, stage)
    else:
        print("[WARN] environment asset not resolved. fallback factory will be used.")
        add_fallback_factory(world, stage)

    add_factory_objects(world, stage)

    print("[INFO] Creating mobile humanoid overlay robot")
    robot = MobileHumanoidOverlay(world, stage, robot_url=robot_url)

    print("[INFO] Creating head camera")
    camera = Camera(
        prim_path="/World/Robot/HeadCamera",
        name="head_camera",
        position=np.array([0.0, 0.0, 1.45]),
        frequency=20,
        resolution=(1280, 720),
    )
    world.scene.add(camera)
    set_semantic_label(stage, "/World/Robot/HeadCamera", "rgb_camera")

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

    log_path = LOG_DIR / "open_asset_camera_pose.csv"

    print("[INFO] Warm-up rendering")
    for _ in range(80):
        world.step(render=True)

    print("[INFO] Starting open asset simulation loop")

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "robot_x", "robot_y", "robot_yaw_rad", "cam_x", "cam_y", "cam_z"])

        saved = 0

        for idx, (x, y, yaw) in enumerate(poses):
            robot.set_pose(x, y, yaw)

            cam_pos, cam_rot = robot.get_camera_pose()
            camera.set_world_pose(position=cam_pos, orientation=cam_rot)

            world.step(render=True)

            if idx % 3 == 0:
                rgb = camera.get_rgb()
                out_path = RGB_DIR / f"open_asset_frame_{saved:05d}.png"

                ok = save_rgb(rgb, out_path)

                if ok:
                    writer.writerow([saved, x, y, yaw, cam_pos[0], cam_pos[1], cam_pos[2]])
                    print(f"[SAVE] {out_path}")
                    saved += 1
                else:
                    print(f"[WARN] RGB frame not ready at step={idx}")

    print("[INFO] Exporting USD stage")
    stage.Export(str(STAGE_OUT))

    print("[DONE] Open asset simulation finished")
    print(f"[DONE] RGB frames: {RGB_DIR}")
    print(f"[DONE] Pose log: {log_path}")
    print(f"[DONE] Stage file: {STAGE_OUT}")

    simulation_app.close()


if __name__ == "__main__":
    main()
