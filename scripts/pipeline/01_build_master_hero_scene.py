from pathlib import Path
import json

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": True,
})

from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, UsdLux, Semantics

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
REGISTRY = ROOT / "configs" / "scene" / "asset_registry.json"


def ensure_xform(stage, path: str):
    if not stage.GetPrimAtPath(path).IsValid():
        UsdGeom.Xform.Define(stage, path)


def add_reference(stage, asset_path: str, prim_path: str):
    ensure_xform(stage, str(Path(prim_path).parent).replace("\\", "/"))
    prim = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
    prim.GetReferences().AddReference(asset_path)
    return prim


def _set_existing_vec3_attr(prim, attr_name: str, value):
    attr = prim.GetAttribute(attr_name)
    if not attr or not attr.IsValid():
        return False

    type_name = attr.GetTypeName()

    if type_name == Sdf.ValueTypeNames.Double3:
        attr.Set(Gf.Vec3d(*value))
        return True

    if type_name == Sdf.ValueTypeNames.Float3:
        attr.Set(Gf.Vec3f(*value))
        return True

    return False


def set_pose(stage, prim_path: str, position, rotation, scale):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        print("[WARN] invalid prim for pose:", prim_path)
        return False

    api = UsdGeom.XformCommonAPI(prim)

    # Translate는 보통 double로 안전하게 처리
    try:
        api.SetTranslate(Gf.Vec3d(*position))
    except Exception as e:
        if not _set_existing_vec3_attr(prim, "xformOp:translate", position):
            print(f"[WARN] translate failed for {prim_path}: {e}")
            return False

    # Rotate는 XformCommonAPI 기본 시그니처가 Vec3f.
    # 단, 일부 referenced USD는 rotateXYZ attr이 Double3로 이미 존재할 수 있으므로 fallback 처리.
    try:
        api.SetRotate(Gf.Vec3f(*rotation))
    except Exception as e:
        if not _set_existing_vec3_attr(prim, "xformOp:rotateXYZ", rotation):
            print(f"[WARN] rotate failed for {prim_path}: {e}")
            return False

    # Scale도 기본은 Vec3f. 기존 attr 타입이 다르면 fallback.
    try:
        api.SetScale(Gf.Vec3f(*scale))
    except Exception as e:
        if not _set_existing_vec3_attr(prim, "xformOp:scale", scale):
            print(f"[WARN] scale failed for {prim_path}: {e}")
            return False

    return True


def add_semantic(stage, prim_path: str, label: str):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        print("[WARN] invalid prim for semantic:", prim_path)
        return

    try:
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)
        print(f"[SEMANTIC] {prim_path} -> {label}")
    except Exception as e:
        print(f"[WARN] semantic failed {prim_path}: {e}")


def create_material(stage, path, color, roughness=0.35, metallic=0.0, opacity=1.0, emissive=None):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")

    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))

    if emissive is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))

    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind_material(prim, mat):
    if prim and prim.IsValid():
        UsdShade.MaterialBindingAPI(prim).Bind(mat)


def add_sphere(stage, path, position, radius, mat=None):
    prim = UsdGeom.Sphere.Define(stage, path)
    prim.CreateRadiusAttr(float(radius))
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(*position))
    if mat:
        bind_material(prim.GetPrim(), mat)
    return prim.GetPrim()


def add_cone(stage, path, position, radius, height, mat=None, rotation=(0, 0, 0)):
    prim = UsdGeom.Cone.Define(stage, path)
    prim.CreateRadiusAttr(float(radius))
    prim.CreateHeightAttr(float(height))
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*position))
    api.SetRotate(Gf.Vec3f(*rotation))
    if mat:
        bind_material(prim.GetPrim(), mat)
    return prim.GetPrim()


def add_cube(stage, path, position, scale, mat=None, rotation=(0, 0, 0)):
    prim = UsdGeom.Cube.Define(stage, path)
    prim.CreateSizeAttr(1.0)
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*position))
    api.SetScale(Gf.Vec3f(*scale))
    api.SetRotate(Gf.Vec3f(*rotation))
    if mat:
        bind_material(prim.GetPrim(), mat)
    return prim.GetPrim()


def first_existing_environment(reg):
    for env in reg.get("environment_candidates", []):
        path = env.get("path", "")
        if path and Path(path).exists():
            return env
    return None


def reference_spec(stage, name, spec):
    path = spec.get("path", "")
    prim_path = spec.get("prim_path", "")

    if not path or not prim_path:
        print(f"[SKIP] {name}: empty path or prim_path")
        return False

    if not Path(path).exists():
        print(f"[SKIP] {name}: file not found: {path}")
        return False

    print(f"[REFERENCE] {name}: {path} -> {prim_path}")

    add_reference(stage, path, prim_path)

    set_pose(
        stage,
        prim_path,
        spec.get("position", [0, 0, 0]),
        spec.get("rotation", [0, 0, 0]),
        spec.get("scale", [1, 1, 1]),
    )

    if spec.get("semantic"):
        add_semantic(stage, prim_path, spec["semantic"])

    return True


def add_fire_spark_and_safety_response(stage, reg):
    ensure_xform(stage, "/World/Hazards")
    ensure_xform(stage, "/World/Hazards/FireSpark")
    ensure_xform(stage, "/World/Safety")
    ensure_xform(stage, "/World/Safety/SuppressionSpray")
    ensure_xform(stage, "/World/Materials")

    fire_red = create_material(
        stage,
        "/World/Materials/FireRed",
        (1.0, 0.04, 0.01),
        roughness=0.20,
        emissive=(1.0, 0.04, 0.01),
    )
    fire_orange = create_material(
        stage,
        "/World/Materials/FireOrange",
        (1.0, 0.28, 0.02),
        roughness=0.20,
        emissive=(1.0, 0.20, 0.02),
    )
    spark_yellow = create_material(
        stage,
        "/World/Materials/SparkYellow",
        (1.0, 0.75, 0.05),
        roughness=0.15,
        emissive=(1.0, 0.45, 0.05),
    )
    spray_white = create_material(
        stage,
        "/World/Materials/SprayWhite",
        (0.85, 0.95, 1.0),
        roughness=0.12,
        opacity=0.45,
    )

    x, y, z = reg.get("hazard", {}).get("fire_spark_position", [0.03, -0.55, 1.03])

    add_sphere(stage, "/World/Hazards/FireSpark/FireCore", (x, y, z), 0.075, fire_red)
    add_sphere(stage, "/World/Hazards/FireSpark/FireOrangeGlow", (x + 0.06, y + 0.02, z + 0.05), 0.060, fire_orange)
    add_cone(stage, "/World/Hazards/FireSpark/FlameCone01", (x - 0.03, y, z + 0.12), 0.060, 0.20, fire_orange)
    add_cone(stage, "/World/Hazards/FireSpark/FlameCone02", (x + 0.04, y + 0.03, z + 0.13), 0.050, 0.18, fire_red, rotation=(0, 0, 20))

    spark_offsets = [
        (-0.05, -0.06, 0.20),
        (0.08, 0.02, 0.23),
        (0.12, -0.04, 0.18),
        (-0.10, 0.05, 0.17),
        (0.02, 0.09, 0.21),
    ]

    for i, (dx, dy, dz) in enumerate(spark_offsets):
        add_sphere(
            stage,
            f"/World/Hazards/FireSpark/Spark_{i:02d}",
            (x + dx, y + dy, z + dz),
            0.018,
            spark_yellow,
        )

    # visual suppression response cue
    add_cube(
        stage,
        "/World/Safety/SuppressionSpray/SprayBeam",
        (-0.40, -0.82, 0.95),
        (0.42, 0.025, 0.035),
        spray_white,
        rotation=(0, 0, 17),
    )
    add_sphere(
        stage,
        "/World/Safety/SuppressionSpray/SprayCloud",
        (-0.03, -0.58, 1.02),
        0.13,
        spray_white,
    )

    add_semantic(stage, "/World/Hazards/FireSpark", "fire_spark")
    add_semantic(stage, "/World/Safety/SuppressionSpray", "suppression_spray")


def add_lights(stage):
    ensure_xform(stage, "/World/Lights")

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/DomeLight")
    dome.CreateIntensityAttr(180.0)

    for i, x in enumerate([-4, -2, 0, 2, 4]):
        rect = UsdLux.RectLight.Define(stage, f"/World/Lights/CeilingPanel_{i}")
        rect.CreateIntensityAttr(500.0)
        rect.CreateWidthAttr(2.4)
        rect.CreateHeightAttr(0.55)
        UsdGeom.XformCommonAPI(rect).SetTranslate(Gf.Vec3d(x, -0.8, 5.0))


def add_cinematic_camera(stage):
    ensure_xform(stage, "/World/Cameras")

    camera = UsdGeom.Camera.Define(stage, "/World/Cameras/CinematicCamera")
    api = UsdGeom.XformCommonAPI(camera)

    # fallback camera. 실제 캡처는 88d에서 free camera preset으로 다시 설정 가능.
    api.SetTranslate(Gf.Vec3d(-3.8, -3.0, 1.8))
    api.SetRotate(Gf.Vec3f(65, 0, -38))
    camera.CreateFocalLengthAttr(24.0)
    camera.CreateHorizontalApertureAttr(20.955)

    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))


def main():
    if not REGISTRY.exists():
        raise FileNotFoundError(f"Registry not found: {REGISTRY}")

    reg = json.loads(REGISTRY.read_text())

    out_rel = reg.get("output", {}).get("master_stage", "outputs/master_safety_factory_scene.usda")
    out_path = ROOT / out_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    for path in [
        "/World",
        "/World/Environment",
        "/World/Robots",
        "/World/Process_Line",
        "/World/Props",
        "/World/Safety",
        "/World/Hazards",
        "/World/Cameras",
        "/World/Lights",
        "/World/Materials",
    ]:
        ensure_xform(stage, path)

    env = first_existing_environment(reg)
    if env is None:
        raise FileNotFoundError("No valid environment candidate found in asset_registry.json")

    print(f"[ENV] selected: {env.get('name')} {env.get('path')}")
    add_reference(stage, env["path"], "/World/Environment/Warehouse")

    applied_robots = []
    for name, spec in reg.get("robots", {}).items():
        if not spec.get("enabled", True):
            print(f"[SKIP ROBOT] {name}: disabled")
            continue
        if reference_spec(stage, name, spec):
            applied_robots.append(name)

    applied_assets = []
    for name, spec in reg.get("simready_assets", {}).items():
        if reference_spec(stage, name, spec):
            applied_assets.append(name)

    add_fire_spark_and_safety_response(stage, reg)
    add_lights(stage)
    add_cinematic_camera(stage)

    stage.Export(str(out_path))

    print("[DONE] master stage:", out_path)
    print("[DONE] applied robots:", applied_robots)
    print("[DONE] applied real assets:", applied_assets)

    if not applied_assets:
        raise RuntimeError("No real assets were applied. Check simready_assets paths.")

    simulation_app.close()


if __name__ == "__main__":
    main()
