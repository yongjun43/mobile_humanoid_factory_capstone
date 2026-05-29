from pathlib import Path
import argparse

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

from pxr import UsdGeom, Gf
import omni.usd
import omni.kit.app
import omni.kit.viewport.utility as vp_utils

ROOT = Path.home() / "mobile_humanoid_factory_capstone"


def look_at_matrix(eye, target):
    eye = Gf.Vec3d(*[float(v) for v in eye])
    target = Gf.Vec3d(*[float(v) for v in target])
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    view = Gf.Matrix4d().SetLookAt(eye, target, up)
    return view.GetInverse()


def create_camera(stage, path, eye, target, focal=24.0):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(float(focal))
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(15.2908)

    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(look_at_matrix(eye, target))

    print(f"[CAMERA] {path}")
    print(f"  eye    = {eye}")
    print(f"  target = {target}")
    print(f"  focal  = {focal}")
    return cam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="outputs/master_safety_factory_scene_relayout.usda")
    parser.add_argument("--out", default="outputs/viewport_master_safety_demo_fixed")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--view", default="main")
    args = parser.parse_args()

    stage_path = ROOT / args.stage
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    if not stage_path.exists():
        raise FileNotFoundError(stage_path)

    ctx = omni.usd.get_context()
    ctx.open_stage(str(stage_path))

    app = omni.kit.app.get_app()
    for _ in range(180):
        app.update()

    stage = ctx.get_stage()
    if stage is None:
        raise RuntimeError("Failed to get stage")

    # relayout 좌표 기준 target
    target = (-0.35, -0.70, 1.05)

    views = {
        # 발표 메인: 로봇 + 공정라인 + 소화기/위험요소가 한 화면에 들어오도록 설계
        "main": {
            "eye": (-3.0, -2.5, 1.85),
            "target": target,
            "focal": 24.0,
        },
        # 더 넓은 overview
        "overview": {
            "eye": (-3.8, -3.2, 2.25),
            "target": (-0.35, -0.70, 1.00),
            "focal": 20.0,
        },
        # 로봇 중심
        "robot": {
            "eye": (-2.4, -1.55, 1.65),
            "target": (-1.25, -0.65, 1.05),
            "focal": 32.0,
        },
        # 공정라인/위험요소 중심
        "hazard": {
            "eye": (-1.8, -1.85, 1.55),
            "target": (0.10, -0.58, 1.02),
            "focal": 30.0,
        },
    }

    if args.view not in views:
        raise ValueError(f"Unknown view: {args.view}. Choose from {list(views.keys())}")

    cfg = views[args.view]
    camera_path = f"/World/Cameras/DemoFixedCamera_{args.view}"
    create_camera(stage, camera_path, cfg["eye"], cfg["target"], cfg["focal"])

    viewport = vp_utils.get_active_viewport()
    viewport.camera_path = camera_path

    for _ in range(120):
        app.update()

    for i in range(args.frames):
        out_path = out_dir / f"{args.view}_{i:04d}.png"
        vp_utils.capture_viewport_to_file(viewport, str(out_path))

        for _ in range(20):
            app.update()

        print("[CAPTURE]", out_path)

    stage.GetRootLayer().Save()
    print("[DONE]", out_dir)

    simulation_app.close()


if __name__ == "__main__":
    main()
