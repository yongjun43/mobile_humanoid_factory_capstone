from pathlib import Path
import argparse

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

from pxr import UsdGeom
import omni.usd
import omni.kit.app
import omni.kit.viewport.utility as vp_utils


ROOT = Path.home() / "mobile_humanoid_factory_capstone"


def list_cameras(stage):
    cams = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera):
            cams.append(str(prim.GetPath()))
    return cams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", type=int, default=10)
    args = parser.parse_args()

    stage_path = ROOT / args.stage
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    if not stage_path.exists():
        raise FileNotFoundError(f"Stage file not found: {stage_path}")

    ctx = omni.usd.get_context()
    ctx.open_stage(str(stage_path))

    app = omni.kit.app.get_app()

    # Stage 로딩 대기
    for _ in range(240):
        app.update()

    stage = ctx.get_stage()
    if stage is None:
        raise RuntimeError("Failed to get USD stage")

    cam_prim = stage.GetPrimAtPath(args.camera)
    if not cam_prim or not cam_prim.IsValid() or not cam_prim.IsA(UsdGeom.Camera):
        print("[ERROR] Camera not found or invalid:", args.camera)
        print("[AVAILABLE CAMERAS]")
        for c in list_cameras(stage):
            print(c)
        raise RuntimeError(f"Invalid camera path: {args.camera}")

    viewport = vp_utils.get_active_viewport()
    viewport.camera_path = args.camera

    # 카메라 적용 대기
    for _ in range(120):
        app.update()

    print("[STAGE]", stage_path)
    print("[CAMERA]", args.camera)
    print("[OUT]", out_dir)

    for i in range(args.frames):
        out_path = out_dir / f"frame_{i:04d}.png"
        vp_utils.capture_viewport_to_file(viewport, str(out_path))

        for _ in range(20):
            app.update()

        print("[CAPTURE]", out_path)

    print("[DONE]", out_dir)

    simulation_app.close()


if __name__ == "__main__":
    main()
