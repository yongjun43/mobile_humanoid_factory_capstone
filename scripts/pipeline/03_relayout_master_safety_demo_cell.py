from pathlib import Path

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

from pxr import Usd, UsdGeom, Gf

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

SRC = ROOT / "outputs" / "master_safety_factory_scene.usda"
DST = ROOT / "outputs" / "master_safety_factory_scene_relayout.usda"


def get_or_add_xform_op(xformable, op_type, op_name, add_fn):
    """
    기존 imported USD asset의 xformOp 타입이 Vec3f/Vec3d로 섞여 있어서
    XformCommonAPI.SetRotate()를 쓰면 타입 충돌이 난다.

    해결:
    - 기존 xformOp:rotateXYZ는 건드리지 않음
    - xformOp:translate:demo / rotateXYZ:demo / scale:demo를 새로 추가
    - xformOpOrder를 demo op만 쓰도록 재지정
    """
    prim = xformable.GetPrim()
    attr = prim.GetAttribute(op_name)

    if attr and attr.IsValid():
        return UsdGeom.XformOp(attr)

    return add_fn()


def set_pose(stage, prim_path, pos, rot=(0, 0, 0), scale=(1, 1, 1)):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        print(f"[SKIP] missing: {prim_path}")
        return False

    xf = UsdGeom.Xformable(prim)

    # 새 suffixed op 사용. 기존 reference 내부 xformOp와 타입 충돌 방지.
    t_op = get_or_add_xform_op(
        xf,
        "translate",
        "xformOp:translate:demo",
        lambda: xf.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat, "demo")
    )

    r_op = get_or_add_xform_op(
        xf,
        "rotateXYZ",
        "xformOp:rotateXYZ:demo",
        lambda: xf.AddRotateXYZOp(UsdGeom.XformOp.PrecisionFloat, "demo")
    )

    s_op = get_or_add_xform_op(
        xf,
        "scale",
        "xformOp:scale:demo",
        lambda: xf.AddScaleOp(UsdGeom.XformOp.PrecisionFloat, "demo")
    )

    # float op이므로 Vec3f 사용
    t_op.Set(Gf.Vec3f(float(pos[0]), float(pos[1]), float(pos[2])))
    r_op.Set(Gf.Vec3f(float(rot[0]), float(rot[1]), float(rot[2])))
    s_op.Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))

    # demo op만 transform order로 사용
    xf.SetXformOpOrder([t_op, r_op, s_op])

    print(f"[MOVE] {prim_path} -> pos={pos}, rot={rot}, scale={scale}")
    return True


def main():
    if not SRC.exists():
        raise FileNotFoundError(SRC)

    stage = Usd.Stage.Open(str(SRC))
    if stage is None:
        raise RuntimeError(f"Failed to open stage: {SRC}")

    # 데모 셀 기준 배치
    # 목표: 카메라에서 AI Worker / Conveyor / Extinguisher / FireSpark / Spray가 한 화면에 보이게 구성

    set_pose(
        stage,
        "/World/Robots/AI_Worker",
        pos=(-1.40, -0.65, 0.86),
        rot=(0, 0, -12),
        scale=(0.45, 0.45, 0.45)
    )

    set_pose(
        stage,
        "/World/Process_Line/ConveyorReal",
        pos=(0.05, -0.55, 0.76),
        rot=(0, 0, 0),
        scale=(1.0, 1.0, 1.0)
    )

    set_pose(
        stage,
        "/World/Safety/ExtinguisherReal",
        pos=(-0.85, -1.10, 0.55),
        rot=(0, 0, 0),
        scale=(1.0, 1.0, 1.0)
    )

    set_pose(
        stage,
        "/World/Hazards/FireSpark",
        pos=(0.15, -0.55, 1.05),
        rot=(0, 0, 0),
        scale=(1.0, 1.0, 1.0)
    )

    set_pose(
        stage,
        "/World/Safety/SuppressionSpray",
        pos=(-0.28, -0.70, 0.98),
        rot=(0, 0, 18),
        scale=(1.0, 1.0, 1.0)
    )

    set_pose(
        stage,
        "/World/Props/Totes/ToteBoxReal_01",
        pos=(0.55, -0.82, 0.88),
        rot=(0, 0, 0),
        scale=(1.0, 1.0, 1.0)
    )

    stage.Export(str(DST))
    print(f"[DONE] saved: {DST}")

    simulation_app.close()


if __name__ == "__main__":
    main()
