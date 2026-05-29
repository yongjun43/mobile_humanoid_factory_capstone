from pathlib import Path
import argparse

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": True,
})

from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Semantics

ROOT = Path.home() / "mobile_humanoid_factory_capstone"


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


def bind_mat(prim, mat):
    if prim and prim.IsValid():
        UsdShade.MaterialBindingAPI(prim).Bind(mat)


def add_cube(stage, path, pos, scale, mat=None, rot=(0, 0, 0)):
    prim = UsdGeom.Cube.Define(stage, path)
    prim.CreateSizeAttr(1.0)
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*pos))
    api.SetScale(Gf.Vec3f(*scale))
    api.SetRotate(Gf.Vec3f(*rot))
    bind_mat(prim.GetPrim(), mat)
    return prim.GetPrim()


def add_sphere(stage, path, pos, radius, mat=None):
    prim = UsdGeom.Sphere.Define(stage, path)
    prim.CreateRadiusAttr(float(radius))
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(*pos))
    bind_mat(prim.GetPrim(), mat)
    return prim.GetPrim()


def add_cylinder(stage, path, pos, radius, height, mat=None, rot=(0, 0, 0)):
    prim = UsdGeom.Cylinder.Define(stage, path)
    prim.CreateRadiusAttr(float(radius))
    prim.CreateHeightAttr(float(height))
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*pos))
    api.SetRotate(Gf.Vec3f(*rot))
    bind_mat(prim.GetPrim(), mat)
    return prim.GetPrim()


def add_cone(stage, path, pos, radius, height, mat=None, rot=(0, 0, 0)):
    prim = UsdGeom.Cone.Define(stage, path)
    prim.CreateRadiusAttr(float(radius))
    prim.CreateHeightAttr(float(height))
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*pos))
    api.SetRotate(Gf.Vec3f(*rot))
    bind_mat(prim.GetPrim(), mat)
    return prim.GetPrim()


def add_semantic(stage, prim_path, label):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        print("[WARN] invalid semantic target:", prim_path)
        return

    try:
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)
        print("[SEMANTIC]", prim_path, "->", label)
    except Exception as e:
        print("[WARN] semantic failed:", prim_path, e)


def ensure_root(stage, path):
    if not stage.GetPrimAtPath(path).IsValid():
        UsdGeom.Xform.Define(stage, path)


def build_fire_hazard(stage, mats):
    ensure_root(stage, "/World/Hazards")
    ensure_root(stage, "/World/Hazards/FireSpark")

    # 위치: 중앙 공정 테이블 위. 현재 wide/hero 카메라에서 잘 보이는 위치.
    # 빨강/주황 계열. 노란 로봇암과 구분하기 위해 G 값을 낮춤.
    base_x, base_y, base_z = 0.03, -0.55, 1.03

    add_sphere(stage, "/World/Hazards/FireSpark/FireCore", (base_x, base_y, base_z), 0.075, mats["fire_red"])
    add_sphere(stage, "/World/Hazards/FireSpark/FireOrangeGlow", (base_x + 0.06, base_y + 0.02, base_z + 0.05), 0.060, mats["fire_orange"])
    add_cone(stage, "/World/Hazards/FireSpark/FlameCone01", (base_x - 0.03, base_y, base_z + 0.11), 0.060, 0.20, mats["fire_orange"], rot=(0, 0, 0))
    add_cone(stage, "/World/Hazards/FireSpark/FlameCone02", (base_x + 0.04, base_y + 0.03, base_z + 0.13), 0.050, 0.18, mats["fire_red"], rot=(0, 0, 20))

    # Spark particles proxy
    spark_points = [
        (-0.05, -0.06, 0.20),
        (0.08, 0.02, 0.23),
        (0.12, -0.04, 0.18),
        (-0.10, 0.05, 0.17),
        (0.02, 0.09, 0.21),
    ]

    for i, (dx, dy, dz) in enumerate(spark_points):
        add_sphere(
            stage,
            f"/World/Hazards/FireSpark/Spark_{i:02d}",
            (base_x + dx, base_y + dy, base_z + dz),
            0.018,
            mats["spark_yellow"]
        )

    add_semantic(stage, "/World/Hazards/FireSpark", "fire_spark")


def build_extinguisher_and_response(stage, mats):
    ensure_root(stage, "/World/Safety")
    ensure_root(stage, "/World/Safety/Extinguisher")
    ensure_root(stage, "/World/Safety/SuppressionSpray")
    ensure_root(stage, "/World/Safety/EStop")

    # 소화기 proxy: 좌측 로봇과 공정 라인 사이, 잘 보이게 배치
    add_cylinder(stage, "/World/Safety/Extinguisher/Body", (-0.82, -1.02, 0.63), 0.065, 0.42, mats["extinguisher_red"])
    add_cylinder(stage, "/World/Safety/Extinguisher/Nozzle", (-0.82, -1.02, 0.89), 0.020, 0.22, mats["dark"], rot=(90, 0, 0))
    add_cube(stage, "/World/Safety/Extinguisher/Handle", (-0.82, -1.02, 0.86), (0.075, 0.025, 0.025), mats["dark"])
    add_cube(stage, "/World/Safety/Extinguisher/Label", (-0.82, -1.085, 0.63), (0.050, 0.006, 0.090), mats["label_white"])

    # 분사 효과 proxy: 소화기에서 fire 방향으로 가는 흰 반투명 분사 흐름
    # 실제 물리 분사가 아니라 visual response cue
    add_cube(
        stage,
        "/World/Safety/SuppressionSpray/SprayBeam",
        (-0.40, -0.82, 0.95),
        (0.42, 0.025, 0.035),
        mats["spray_white"],
        rot=(0, 0, 17)
    )
    add_sphere(stage, "/World/Safety/SuppressionSpray/SprayCloud", (-0.03, -0.58, 1.02), 0.13, mats["spray_white"])

    # 비상정지 버튼 proxy
    add_cube(stage, "/World/Safety/EStop/ButtonBase", (-0.55, -0.92, 0.92), (0.075, 0.04, 0.02), mats["dark"])
    add_sphere(stage, "/World/Safety/EStop/ButtonRed", (-0.55, -0.92, 0.96), 0.045, mats["fire_red"])

    add_semantic(stage, "/World/Safety/Extinguisher", "extinguisher")
    add_semantic(stage, "/World/Safety/SuppressionSpray", "suppression_spray")
    add_semantic(stage, "/World/Safety/EStop", "emergency_stop")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="outputs/factory_hero_scene_robotis_ai_worker_clean.usda")
    parser.add_argument("--out", default="outputs/factory_hero_scene_safety_vla.usda")
    args = parser.parse_args()

    stage_path = ROOT / args.stage
    out_path = ROOT / args.out

    if not stage_path.exists():
        fallback = ROOT / "outputs" / "factory_hero_scene_robotis_ai_worker.usda"
        print("[WARN] stage not found:", stage_path)
        print("[WARN] fallback:", fallback)
        stage_path = fallback

    if not stage_path.exists():
        raise FileNotFoundError(stage_path)

    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"Failed to open stage: {stage_path}")

    ensure_root(stage, "/World/Materials")

    mats = {
        "fire_red": create_material(stage, "/World/Materials/FireRed", (1.0, 0.04, 0.01), 0.20, 0.0, 1.0, emissive=(1.0, 0.04, 0.01)),
        "fire_orange": create_material(stage, "/World/Materials/FireOrange", (1.0, 0.30, 0.02), 0.20, 0.0, 1.0, emissive=(1.0, 0.20, 0.02)),
        "spark_yellow": create_material(stage, "/World/Materials/SparkYellow", (1.0, 0.75, 0.05), 0.15, 0.0, 1.0, emissive=(1.0, 0.45, 0.05)),
        "extinguisher_red": create_material(stage, "/World/Materials/ExtinguisherRed", (0.9, 0.02, 0.02), 0.35, 0.0),
        "label_white": create_material(stage, "/World/Materials/LabelWhite", (0.95, 0.95, 0.90), 0.35, 0.0),
        "dark": create_material(stage, "/World/Materials/SafetyDark", (0.02, 0.02, 0.02), 0.35, 0.0),
        "spray_white": create_material(stage, "/World/Materials/SprayWhite", (0.85, 0.95, 1.0), 0.12, 0.0, 0.45),
    }

    build_fire_hazard(stage, mats)
    build_extinguisher_and_response(stage, mats)

    stage.Export(str(out_path))

    print("[DONE] input:", stage_path)
    print("[DONE] output:", out_path)

    simulation_app.close()


if __name__ == "__main__":
    main()
