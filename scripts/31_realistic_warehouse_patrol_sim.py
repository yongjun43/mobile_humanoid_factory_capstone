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
from pxr import Usd, UsdGeom, Gf, UsdLux, UsdShade, Sdf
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

REALISTIC_ASSET_JSON = PROJECT_ROOT / "assets" / "realistic_assets.json"
ROBOTIS_ASSET_JSON = PROJECT_ROOT / "assets" / "robotis_ai_worker_assets.json"

RGB_DIR = PROJECT_ROOT / "outputs" / "rgb_realistic"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
STAGE_OUT = PROJECT_ROOT / "outputs" / "realistic_warehouse_ai_worker_stage.usda"

RGB_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)

def create_simple_material(stage, mat_path, color):
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, mat_path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind_material_to_subtree(stage, root_path, mat):
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        print(f"[WARN] invalid material root: {root_path}")
        return

    count = 0
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Mesh):
            UsdShade.MaterialBindingAPI(prim).Bind(mat)
            count += 1

    print(f"[INFO] fallback material bound to {count} meshes under {root_path}")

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
        print(f"[WARN] semantic label failed: {prim_path} -> {label}, {e}")


def set_xform_pose(stage, prim_path: str, x: float, y: float, z: float, yaw_rad: float):
    prim = stage.GetPrimAtPath(prim_path)

    if not prim or not prim.IsValid():
        UsdGeom.Xform.Define(stage, prim_path)
        prim = stage.GetPrimAtPath(prim_path)

    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(x, y, z))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(yaw_rad)))


def add_realistic_lighting(stage):
    # Warehouse asset 자체에 조명이 있을 수 있지만, 카메라 영상 밝기 확보용으로 추가 조명 구성.
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/DomeLight")
    dome.CreateIntensityAttr(250.0)
    dome.CreateExposureAttr(0.0)

    rect_specs = [
        ("/World/Lights/RectLight_A", (0.0, 0.0, 5.5), 450.0, (7.0, 4.0)),
        ("/World/Lights/RectLight_B", (-3.5, 1.8, 5.0), 300.0, (4.0, 2.0)),
        ("/World/Lights/RectLight_C", (3.5, -1.8, 5.0), 300.0, (4.0, 2.0)),
    ]

    for path, pos, intensity, size in rect_specs:
        light = UsdLux.RectLight.Define(stage, path)
        light.CreateIntensityAttr(intensity)
        light.CreateWidthAttr(size[0])
        light.CreateHeightAttr(size[1])
        UsdGeom.XformCommonAPI(light).SetTranslate(Gf.Vec3d(*pos))


def add_enhanced_fallback_factory(world: World, stage):
    print("[INFO] Using enhanced fallback factory. Warehouse reference was unavailable.")

    world.scene.add_default_ground_plane()

    # 바닥
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Factory/Floor",
            name="factory_floor",
            position=np.array([0.0, 0.0, -0.025]),
            scale=np.array([14.0, 9.0, 0.05]),
            color=np.array([0.78, 0.78, 0.74]),
        )
    )
    set_semantic_label(stage, "/World/Factory/Floor", "floor")

    # 벽: 붉은 벽돌 느낌
    wall_specs = [
        ("Wall_North", [0.0, 4.5, 1.4], [14.0, 0.12, 2.8]),
        ("Wall_South", [0.0, -4.5, 1.4], [14.0, 0.12, 2.8]),
        ("Wall_East", [7.0, 0.0, 1.4], [0.12, 9.0, 2.8]),
        ("Wall_West", [-7.0, 0.0, 1.4], [0.12, 9.0, 2.8]),
    ]

    for name, pos, scale in wall_specs:
        path = f"/World/Factory/{name}"
        world.scene.add(
            FixedCuboid(
                prim_path=path,
                name=name.lower(),
                position=np.array(pos),
                scale=np.array(scale),
                color=np.array([0.50, 0.18, 0.12]),
            )
        )
        set_semantic_label(stage, path, "brick_wall")

    # 철골 프레임
    for i, x in enumerate(np.linspace(-6.0, 6.0, 7)):
        path = f"/World/Factory/SteelColumn_{i:02d}"
        world.scene.add(
            FixedCuboid(
                prim_path=path,
                name=f"steel_column_{i:02d}",
                position=np.array([x, 4.35, 2.0]),
                scale=np.array([0.10, 0.12, 4.0]),
                color=np.array([0.18, 0.18, 0.18]),
            )
        )
        set_semantic_label(stage, path, "steel_column")

    # 랙
    rack_positions = [
        (-4.5, 1.8), (-3.0, 1.8), (-1.5, 1.8), (0.0, 1.8), (1.5, 1.8), (3.0, 1.8), (4.5, 1.8),
        (-4.5, -1.8), (-3.0, -1.8), (-1.5, -1.8), (0.0, -1.8), (1.5, -1.8), (3.0, -1.8), (4.5, -1.8),
    ]

    for i, (x, y) in enumerate(rack_positions):
        rack_path = f"/World/Factory/Rack_{i:02d}"
        world.scene.add(
            FixedCuboid(
                prim_path=rack_path,
                name=f"rack_{i:02d}",
                position=np.array([x, y, 0.95]),
                scale=np.array([0.95, 0.38, 1.9]),
                color=np.array([0.18, 0.24, 0.32]),
            )
        )
        set_semantic_label(stage, rack_path, "rack")

        # 랙 위 파란 박스
        for j in range(3):
            box_path = f"/World/Factory/Rack_{i:02d}_BlueBox_{j:02d}"
            world.scene.add(
                FixedCuboid(
                    prim_path=box_path,
                    name=f"rack_{i:02d}_blue_box_{j:02d}",
                    position=np.array([x - 0.25 + 0.25 * j, y, 0.55 + 0.35 * j]),
                    scale=np.array([0.22, 0.30, 0.22]),
                    color=np.array([0.0, 0.25, 0.85]),
                )
            )
            set_semantic_label(stage, box_path, "blue_box")

    # 컨베이어
    conveyor_path = "/World/Factory/Conveyor"
    world.scene.add(
        FixedCuboid(
            prim_path=conveyor_path,
            name="conveyor",
            position=np.array([0.0, 3.1, 0.42]),
            scale=np.array([6.0, 0.55, 0.42]),
            color=np.array([0.06, 0.06, 0.06]),
        )
    )
    set_semantic_label(stage, conveyor_path, "conveyor")

    # 안전 구역 바닥 마킹
    safety_path = "/World/Factory/SafetyZone"
    world.scene.add(
        FixedCuboid(
            prim_path=safety_path,
            name="safety_zone",
            position=np.array([3.7, 0.0, 0.015]),
            scale=np.array([1.4, 1.4, 0.03]),
            color=np.array([0.95, 0.80, 0.05]),
        )
    )
    set_semantic_label(stage, safety_path, "safety_zone")

    # 라바콘을 원뿔 대신 얇은 박스로 대체
    cone_positions = [(2.8, -0.8), (4.4, -0.8), (2.8, 0.8), (4.4, 0.8)]
    for i, (x, y) in enumerate(cone_positions):
        cone_path = f"/World/Factory/SafetyCone_{i:02d}"
        world.scene.add(
            FixedCuboid(
                prim_path=cone_path,
                name=f"safety_cone_{i:02d}",
                position=np.array([x, y, 0.18]),
                scale=np.array([0.18, 0.18, 0.36]),
                color=np.array([1.0, 0.32, 0.0]),
            )
        )
        set_semantic_label(stage, cone_path, "safety_cone")

    # 작업자 dummy
    worker_path = "/World/Factory/WorkerDummy"
    world.scene.add(
        FixedCuboid(
            prim_path=worker_path,
            name="worker_dummy",
            position=np.array([3.2, 0.6, 0.90]),
            scale=np.array([0.36, 0.25, 1.8]),
            color=np.array([0.95, 0.55, 0.05]),
        )
    )
    set_semantic_label(stage, worker_path, "worker")

    # 낙하물
    fallen_path = "/World/Factory/FallenObject"
    world.scene.add(
        FixedCuboid(
            prim_path=fallen_path,
            name="fallen_object",
            position=np.array([0.8, -0.25, 0.08]),
            scale=np.array([0.48, 0.28, 0.15]),
            color=np.array([0.75, 0.05, 0.05]),
        )
    )
    set_semantic_label(stage, fallen_path, "fallen_object")


def add_warehouse_reference_or_fallback(world: World, stage, env_url: str | None):
    UsdGeom.Xform.Define(stage, "/World/Factory")

    if env_url:
        print(f"[INFO] Referencing realistic warehouse: {env_url}")
        try:
            add_reference_to_stage(env_url, "/World/Factory/Warehouse")
            # 위치/스케일이 맞지 않으면 여기서 조정
            set_xform_pose(stage, "/World/Factory/Warehouse", 0.0, 0.0, 0.0, 0.0)
            set_semantic_label(stage, "/World/Factory/Warehouse", "warehouse")
            return True
        except Exception as e:
            print(f"[WARN] Warehouse reference failed: {e}")

    add_enhanced_fallback_factory(world, stage)
    return False


class RobotisAIWorkerVisual:
    def __init__(self, world: World, stage, robot_usd: str | None):
        self.world = world
        self.stage = stage
        self.root_path = "/World/RobotisAIWorker"
        self.pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        UsdGeom.Xform.Define(stage, self.root_path)

        if robot_usd and Path(robot_usd).exists():
            print(f"[INFO] Referencing ROBOTIS AI Worker USD: {robot_usd}")
            try:
                add_reference_to_stage(robot_usd, f"{self.root_path}/Model")
                set_semantic_label(stage, f"{self.root_path}/Model", "robotis_ai_worker")
                self.using_real_asset = True
            except Exception as e:
                print(f"[WARN] ROBOTIS USD reference failed: {e}")
                self.using_real_asset = False
                self._add_fallback_robot()
        else:
            print("[WARN] ROBOTIS USD not available. using fallback AI Worker-like robot.")
            self.using_real_asset = False
            self._add_fallback_robot()

        # Head camera marker
        marker_path = f"{self.root_path}/HeadCameraMarker"
        world.scene.add(
            FixedCuboid(
                prim_path=marker_path,
                name="head_camera_marker",
                position=np.array([0.35, 0.0, 1.55]),
                scale=np.array([0.08, 0.08, 0.06]),
                color=np.array([0.0, 0.65, 1.0]),
            )
        )
        set_semantic_label(stage, marker_path, "camera")

    def _add_fallback_robot(self):
        parts = [
            ("Base", [0.0, 0.0, 0.25], [0.70, 0.50, 0.24], [0.04, 0.10, 0.20], "mobile_base"),
            ("Torso", [0.0, 0.0, 0.92], [0.34, 0.28, 0.70], [0.18, 0.18, 0.20], "torso"),
            ("Head", [0.0, 0.0, 1.55], [0.26, 0.22, 0.22], [0.02, 0.02, 0.02], "head"),
            ("LeftArm", [0.0, 0.45, 1.02], [0.10, 0.13, 0.55], [0.10, 0.10, 0.12], "arm"),
            ("RightArm", [0.0, -0.45, 1.02], [0.10, 0.13, 0.55], [0.10, 0.10, 0.12], "arm"),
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

        cam_forward = 0.85
        cam_height = 1.65

        cam_x = x + cam_forward * math.cos(yaw)
        cam_y = y + cam_forward * math.sin(yaw)
        cam_z = cam_height

        cam_pos = np.array([cam_x, cam_y, cam_z])
        cam_rot = euler_angles_to_quat(np.array([math.radians(68), 0.0, yaw - math.pi / 2]))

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
    realistic_assets = load_json(REALISTIC_ASSET_JSON)
    robotis_assets = load_json(ROBOTIS_ASSET_JSON)

    env_url = realistic_assets.get("environment")
    robot_usd = robotis_assets.get("selected_usd")

    print(f"[INFO] env_url: {env_url}")
    print(f"[INFO] robot_usd: {robot_usd}")

    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()

    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Lights")

    add_realistic_lighting(stage)

    env_loaded = add_warehouse_reference_or_fallback(world, stage, env_url)

    # Warehouse가 로드되어도 캡스톤용 객체는 추가 배치한다.
    # 단, 기존 warehouse와 겹칠 수 있으므로 중앙 통로 위주로 낮은 객체만 추가.
    if env_loaded:
        print("[INFO] Warehouse loaded. adding minimal custom safety objects.")
        custom_objs = [
            ("SafetyZone", [3.5, 0.0, 0.03], [1.3, 1.3, 0.03], [0.95, 0.80, 0.05], "safety_zone"),
            ("FallenObject", [0.8, -0.25, 0.08], [0.45, 0.25, 0.15], [0.75, 0.05, 0.05], "fallen_object"),
        ]

        for name, pos, scale, color, label in custom_objs:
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

    robot = RobotisAIWorkerVisual(world, stage, robot_usd)

    camera = Camera(
        prim_path=camera_path,
        name="cinematic_camera",
        position=np.array([-3.20, -2.35, 1.55]),
        orientation=euler_angles_to_quat(np.array([math.radians(68), 0.0, math.radians(-42)])),
        frequency=30,
        resolution=(1792, 768),
    )
    world.scene.add(camera)
    set_semantic_label(stage, "/World/RobotisAIWorker/HeadCamera", "rgb_camera")

    world.reset()
    camera.initialize()

    # Warehouse에서는 너무 외곽으로 나가면 asset 구조와 충돌 가능성이 있어 중앙 통로 경로로 보수적 설정.
    patrol_path = [
        (-3.5, -0.4, 0.0),
        (-1.5, -0.4, 0.0),
        (0.5, -0.4, 0.0),
        (2.5, -0.4, 0.0),
        (3.5, 0.3, math.radians(60)),
        (2.0, 1.2, math.radians(150)),
        (0.0, 1.2, math.radians(180)),
        (-2.5, 0.8, math.radians(210)),
    ]

    poses = interpolate_path(patrol_path, steps_per_segment=70)
    log_path = LOG_DIR / "realistic_warehouse_camera_pose.csv"

    print("[INFO] Warm-up rendering")
    for _ in range(100):
        world.step(render=True)

    print("[INFO] Start realistic warehouse patrol")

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
                out_path = RGB_DIR / f"realistic_warehouse_frame_{saved:05d}.png"

                if save_rgb(rgb, out_path):
                    writer.writerow([saved, x, y, yaw, cam_pos[0], cam_pos[1], cam_pos[2]])
                    print(f"[SAVE] {out_path}")
                    saved += 1
                else:
                    print(f"[WARN] RGB not ready at step={idx}")

    print("[INFO] Exporting USD stage")
    stage.Export(str(STAGE_OUT))

    print("[DONE] Realistic warehouse patrol finished")
    print(f"[DONE] RGB frames: {RGB_DIR}")
    print(f"[DONE] Pose log: {log_path}")
    print(f"[DONE] Stage file: {STAGE_OUT}")

    simulation_app.close()


if __name__ == "__main__":
    main()
