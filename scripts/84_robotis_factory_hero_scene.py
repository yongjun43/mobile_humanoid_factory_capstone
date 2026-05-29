import math
import json
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--interactive", action="store_true")
parser.add_argument("--save-frame", action="store_true")
parser.add_argument("--frames", type=int, default=180)
args = parser.parse_args()

simulation_app = SimulationApp({
    "headless": False,
    "width": 1792,
    "height": 768,
})

import omni.usd
from pxr import UsdGeom, UsdLux, UsdShade, Sdf, Gf, Semantics

from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.sensors.camera import Camera
from isaacsim.core.utils.rotations import euler_angles_to_quat


ROOT = Path.home() / "mobile_humanoid_factory_capstone"
REALISTIC_ASSET_JSON = ROOT / "assets" / "realistic_assets.json"
ROBOTIS_ASSET_JSON = ROOT / "assets" / "robotis_ai_worker_assets.json"

OUT_DIR = ROOT / "outputs" / "hero_scene"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_STAGE = ROOT / "outputs" / "factory_hero_scene_robotis_ai_worker.usda"
OUT_FRAME = OUT_DIR / "factory_hero_scene_preview.png"


def load_json(path: Path):
    if not path.exists():
        print(f"[WARN] json not found: {path}")
        return {}
    return json.loads(path.read_text())


def make_mat(stage, path, color, roughness=0.35, metallic=0.0):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind_mat(prim, mat):
    UsdShade.MaterialBindingAPI(prim).Bind(mat)


def add_cube(stage, path, pos, scale, mat=None, rot=(0, 0, 0)):
    prim = UsdGeom.Cube.Define(stage, path)
    prim.CreateSizeAttr(1.0)
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*pos))
    api.SetScale(Gf.Vec3f(*scale))
    api.SetRotate(Gf.Vec3f(*rot))
    if mat:
        bind_mat(prim.GetPrim(), mat)
    return prim.GetPrim()


def add_sphere(stage, path, pos, radius, mat=None):
    prim = UsdGeom.Sphere.Define(stage, path)
    prim.CreateRadiusAttr(float(radius))
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(*pos))
    if mat:
        bind_mat(prim.GetPrim(), mat)
    return prim.GetPrim()


def add_cylinder(stage, path, pos, radius, height, mat=None, rot=(0, 0, 0)):
    prim = UsdGeom.Cylinder.Define(stage, path)
    prim.CreateRadiusAttr(float(radius))
    prim.CreateHeightAttr(float(height))
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*pos))
    api.SetRotate(Gf.Vec3f(*rot))
    if mat:
        bind_mat(prim.GetPrim(), mat)
    return prim.GetPrim()


def set_pose(stage, prim_path, pos, rot=(0, 0, 0), scale=None):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        print(f"[WARN] invalid prim for pose: {prim_path}")
        return

    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*pos))
    api.SetRotate(Gf.Vec3f(*rot))
    if scale is not None:
        api.SetScale(Gf.Vec3f(*scale))


def add_semantic(stage, prim_path, label):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return
    try:
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)
    except Exception as e:
        print(f"[WARN] semantic failed: {prim_path} -> {label}: {e}")


def ensure_hierarchy(stage):
    for path in [
        "/World",
        "/World/Environment",
        "/World/Environment/BackgroundMachines",
        "/World/Robots",
        "/World/Process_Line",
        "/World/Props",
        "/World/Sensors",
        "/World/Cameras",
        "/World/Annotations",
        "/World/Lights",
        "/World/Materials",
    ]:
        UsdGeom.Xform.Define(stage, path)


def add_lights(stage):
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/DomeLight")
    dome.CreateIntensityAttr(220.0)

    for i, x in enumerate([-3.5, -1.2, 1.2, 3.5]):
        rect = UsdLux.RectLight.Define(stage, f"/World/Lights/PanelLight_{i}")
        rect.CreateIntensityAttr(500.0)
        rect.CreateWidthAttr(2.7)
        rect.CreateHeightAttr(0.7)
        UsdGeom.XformCommonAPI(rect).SetTranslate(Gf.Vec3d(x, -1.0, 5.0))


def build_floor_lines(stage, yellow):
    for i, y in enumerate([-1.8, 1.4]):
        add_cube(
            stage,
            f"/World/Props/SafetyLine_{i}",
            pos=(0.0, y, 0.012),
            scale=(7.0, 0.018, 0.006),
            mat=yellow,
        )

    add_cube(
        stage,
        "/World/Props/SafetyLine_Diagonal",
        pos=(2.6, -0.2, 0.014),
        scale=(3.5, 0.016, 0.006),
        rot=(0, 0, 20),
        mat=yellow,
    )


def build_background_machines(stage, white, dark, tower):
    for i, x in enumerate([-4.0, -2.4, -0.8, 0.8, 2.4, 4.0]):
        add_cube(
            stage,
            f"/World/Environment/BackgroundMachines/Machine_{i}",
            pos=(x, 2.2, 0.65),
            scale=(0.65, 0.35, 0.65),
            mat=white,
        )
        add_cube(
            stage,
            f"/World/Environment/BackgroundMachines/Machine_{i}_Panel",
            pos=(x + 0.18, 1.84, 0.83),
            scale=(0.16, 0.012, 0.10),
            mat=dark,
        )
        add_cube(
            stage,
            f"/World/Environment/BackgroundMachines/Machine_{i}_Tower",
            pos=(x + 0.35, 2.2, 1.45),
            scale=(0.045, 0.045, 0.20),
            mat=tower,
        )


def build_ai_worker_table(stage, black, metal, white, red):
    add_cube(stage, "/World/Process_Line/AIWorkerTable/Top", pos=(-1.9, -0.55, 0.72), scale=(0.85, 0.55, 0.06), mat=black)
    add_cube(stage, "/World/Process_Line/AIWorkerTable/Pad", pos=(-1.9, -0.55, 0.80), scale=(0.55, 0.34, 0.035), mat=black)

    for idx, (dx, dy) in enumerate([(-0.72, -0.43), (0.72, -0.43), (-0.72, 0.43), (0.72, 0.43)]):
        add_cube(
            stage,
            f"/World/Process_Line/AIWorkerTable/Leg_{idx}",
            pos=(-1.9 + dx, -0.55 + dy, 0.36),
            scale=(0.045, 0.045, 0.36),
            mat=metal,
        )

    add_cube(stage, "/World/Process_Line/AIWorkerTable/FrontWhiteBlock", pos=(-0.75, -0.50, 0.62), scale=(0.80, 0.12, 0.35), mat=white)
    add_cube(stage, "/World/Process_Line/AIWorkerTable/SmallRedPart", pos=(-0.95, -0.64, 0.86), scale=(0.07, 0.05, 0.025), mat=red)


def build_conveyor_and_parts(stage, white, black, red, blue):
    add_cube(stage, "/World/Process_Line/Conveyor/Body", pos=(-0.15, -0.55, 0.78), scale=(1.25, 0.22, 0.08), mat=white)
    add_cube(stage, "/World/Process_Line/Conveyor/Belt", pos=(-0.15, -0.55, 0.86), scale=(1.10, 0.18, 0.018), mat=black)

    add_cube(stage, "/World/Process_Line/Conveyor/TargetPartBlue", pos=(-0.35, -0.55, 0.91), scale=(0.12, 0.08, 0.025), mat=blue)
    add_cube(stage, "/World/Process_Line/Conveyor/TargetPartRed", pos=(0.10, -0.55, 0.91), scale=(0.10, 0.06, 0.025), mat=red)

    add_semantic(stage, "/World/Process_Line/Conveyor/TargetPartBlue", "target_part")
    add_semantic(stage, "/World/Process_Line/Conveyor/TargetPartRed", "target_part")


def build_robot_arm_cell(stage, yellow, metal, white, dark, glass):
    add_cube(stage, "/World/Process_Line/RobotArmCell/BaseCabinet", pos=(1.65, -0.25, 0.42), scale=(0.95, 0.72, 0.42), mat=white)
    add_cube(stage, "/World/Process_Line/RobotArmCell/BlackPanel", pos=(1.65, -0.86, 0.58), scale=(0.62, 0.035, 0.32), mat=dark)

    x0, x1 = 0.75, 2.65
    y0, y1 = -1.05, 0.45
    z0, z1 = 0.88, 2.25

    for i, (x, y) in enumerate([(x0, y0), (x0, y1), (x1, y0), (x1, y1)]):
        add_cube(stage, f"/World/Process_Line/RobotArmCell/Post_{i}", pos=(x, y, (z0 + z1) / 2), scale=(0.035, 0.035, (z1 - z0) / 2), mat=metal)

    for zi, z in enumerate([z0, z1]):
        level = "Bottom" if zi == 0 else "Top"
        add_cube(stage, f"/World/Process_Line/RobotArmCell/BeamX_Front_{level}", pos=((x0+x1)/2, y0, z), scale=((x1-x0)/2, 0.025, 0.025), mat=metal)
        add_cube(stage, f"/World/Process_Line/RobotArmCell/BeamX_Back_{level}", pos=((x0+x1)/2, y1, z), scale=((x1-x0)/2, 0.025, 0.025), mat=metal)
        add_cube(stage, f"/World/Process_Line/RobotArmCell/BeamY_Left_{level}", pos=(x0, (y0+y1)/2, z), scale=(0.025, (y1-y0)/2, 0.025), mat=metal)
        add_cube(stage, f"/World/Process_Line/RobotArmCell/BeamY_Right_{level}", pos=(x1, (y0+y1)/2, z), scale=(0.025, (y1-y0)/2, 0.025), mat=metal)

    add_cube(stage, "/World/Process_Line/RobotArmCell/GlassPanelBack", pos=(1.70, y1 + 0.005, 1.55), scale=(0.85, 0.01, 0.55), mat=glass)
    add_cube(stage, "/World/Process_Line/RobotArmCell/GlassPanelRight", pos=(x1 + 0.005, -0.30, 1.55), scale=(0.01, 0.65, 0.55), mat=glass)

    # 노란 산업용 로봇암 proxy
    add_cylinder(stage, "/World/Robots/RobotArmProxy/Base", pos=(1.55, -0.30, 0.92), radius=0.22, height=0.30, mat=yellow)
    add_sphere(stage, "/World/Robots/RobotArmProxy/Shoulder", pos=(1.55, -0.30, 1.15), radius=0.22, mat=yellow)
    add_cube(stage, "/World/Robots/RobotArmProxy/UpperArm", pos=(1.72, -0.30, 1.48), scale=(0.18, 0.18, 0.55), rot=(0, 22, 0), mat=yellow)
    add_sphere(stage, "/World/Robots/RobotArmProxy/Elbow", pos=(1.88, -0.30, 1.83), radius=0.20, mat=yellow)
    add_cube(stage, "/World/Robots/RobotArmProxy/ForeArm", pos=(1.64, -0.30, 1.95), scale=(0.16, 0.16, 0.50), rot=(0, -54, 0), mat=yellow)
    add_sphere(stage, "/World/Robots/RobotArmProxy/Wrist", pos=(1.32, -0.30, 2.07), radius=0.14, mat=yellow)
    add_cube(stage, "/World/Robots/RobotArmProxy/Tool", pos=(1.18, -0.30, 1.88), scale=(0.09, 0.16, 0.25), rot=(0, -15, 0), mat=dark)

    add_semantic(stage, "/World/Robots/RobotArmProxy", "robot_arm")


def set_viewport_camera(camera_path):
    try:
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        viewport.camera_path = camera_path
        print(f"[INFO] viewport camera set to {camera_path}")
    except Exception as e:
        print(f"[WARN] viewport camera set failed: {e}")


def save_rgb(camera, path):
    rgb = camera.get_rgb()
    if rgb is None:
        print("[WARN] camera rgb is None")
        return

    arr = np.asarray(rgb)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    print("[SAVE]", path)


def main():
    realistic = load_json(REALISTIC_ASSET_JSON)
    robotis = load_json(ROBOTIS_ASSET_JSON)

    env_url = realistic.get("environment")
    robot_usd = robotis.get("selected_usd")

    print("[INFO] env_url:", env_url)
    print("[INFO] robot_usd:", robot_usd)

    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()

    ensure_hierarchy(stage)

    white = make_mat(stage, "/World/Materials/CleanWhite", (0.82, 0.82, 0.78), roughness=0.28)
    black = make_mat(stage, "/World/Materials/SoftBlack", (0.02, 0.02, 0.02), roughness=0.35)
    dark = make_mat(stage, "/World/Materials/DarkPanel", (0.01, 0.012, 0.015), roughness=0.22)
    metal = make_mat(stage, "/World/Materials/AluminumFrame", (0.65, 0.65, 0.62), roughness=0.18, metallic=0.3)
    yellow = make_mat(stage, "/World/Materials/RobotArmYellow", (0.95, 0.82, 0.02), roughness=0.25)
    glass = make_mat(stage, "/World/Materials/DimGlass", (0.45, 0.55, 0.58), roughness=0.05)
    red = make_mat(stage, "/World/Materials/RedPart", (0.9, 0.05, 0.04), roughness=0.3)
    blue = make_mat(stage, "/World/Materials/BluePart", (0.02, 0.20, 0.95), roughness=0.3)
    tower = make_mat(stage, "/World/Materials/TowerLamp", (0.1, 0.9, 0.2), roughness=0.2)

    add_lights(stage)

    if env_url:
        add_reference_to_stage(env_url, "/World/Environment/Warehouse")
        add_semantic(stage, "/World/Environment/Warehouse", "warehouse")
    else:
        world.scene.add_default_ground_plane()

    build_floor_lines(stage, yellow)
    build_background_machines(stage, white, dark, tower)
    build_ai_worker_table(stage, black, metal, white, red)
    build_conveyor_and_parts(stage, white, black, red, blue)
    build_robot_arm_cell(stage, yellow, metal, white, dark, glass)

    if robot_usd and Path(robot_usd).exists():
        add_reference_to_stage(robot_usd, "/World/Robots/AI_Worker")
        set_pose(
            stage,
            "/World/Robots/AI_Worker",
            pos=(-1.95, -0.55, 0.86),
            rot=(0, 0, -8),
            scale=(0.45, 0.45, 0.45),
        )
        add_semantic(stage, "/World/Robots/AI_Worker", "ai_worker")
    else:
        print("[WARN] ROBOTIS USD missing")

    camera_path = "/World/Cameras/CinematicCamera"
    camera = Camera(
        prim_path=camera_path,
        name="cinematic_camera",
        position=np.array([-3.20, -2.35, 1.55]),
        orientation=euler_angles_to_quat(np.array([math.radians(68), 0.0, math.radians(-42)])),
        frequency=30,
        resolution=(1792, 768),
    )
    world.scene.add(camera)

    world.reset()
    camera.initialize()

    for _ in range(args.frames):
        world.step(render=True)

    set_viewport_camera(camera_path)

    if args.save_frame:
        save_rgb(camera, OUT_FRAME)

    stage.Export(str(OUT_STAGE))
    print("[DONE] stage exported:", OUT_STAGE)

    if args.interactive:
        print("[INFO] interactive mode. Press Ctrl+C in terminal to exit.")
        try:
            while True:
                world.step(render=True)
        except KeyboardInterrupt:
            print("[INFO] stopping")

    simulation_app.close()


if __name__ == "__main__":
    main()
