from pathlib import Path
import argparse
import math

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

from pxr import Usd, UsdGeom, Gf
import omni.usd
import omni.kit.app
import omni.kit.viewport.utility as vp_utils


ROOT = Path.home() / "mobile_humanoid_factory_capstone"


def get_or_add_op(xf, attr_name, add_fn):
    prim = xf.GetPrim()
    attr = prim.GetAttribute(attr_name)
    if attr and attr.IsValid():
        return UsdGeom.XformOp(attr)
    return add_fn()


def set_robot_pose(stage, robot_path, pos, yaw_deg, scale=(1.0, 1.0, 1.0)):
    prim = stage.GetPrimAtPath(robot_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Robot root not found: {robot_path}")

    xf = UsdGeom.Xformable(prim)

    # 기존 precision 충돌 방지용 patrol 전용 xformOp 사용
    t_op = get_or_add_op(
        xf,
        "xformOp:translate:patrol",
        lambda: xf.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat, "patrol")
    )
    r_op = get_or_add_op(
        xf,
        "xformOp:rotateXYZ:patrol",
        lambda: xf.AddRotateXYZOp(UsdGeom.XformOp.PrecisionFloat, "patrol")
    )
    s_op = get_or_add_op(
        xf,
        "xformOp:scale:patrol",
        lambda: xf.AddScaleOp(UsdGeom.XformOp.PrecisionFloat, "patrol")
    )

    t_op.Set(Gf.Vec3f(float(pos[0]), float(pos[1]), float(pos[2])))
    r_op.Set(Gf.Vec3f(0.0, 0.0, float(yaw_deg)))
    s_op.Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))

    xf.SetXformOpOrder([t_op, r_op, s_op])


def look_at_matrix(eye, target):
    eye = Gf.Vec3d(float(eye[0]), float(eye[1]), float(eye[2]))
    target = Gf.Vec3d(float(target[0]), float(target[1]), float(target[2]))
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    view = Gf.Matrix4d().SetLookAt(eye, target, up)
    return view.GetInverse()


def create_or_update_camera(stage, camera_path, eye, target, focal=24.0):
    cam_prim = stage.GetPrimAtPath(camera_path)
    if not cam_prim or not cam_prim.IsValid():
        cam = UsdGeom.Camera.Define(stage, camera_path)
    else:
        cam = UsdGeom.Camera(cam_prim)

    cam.CreateFocalLengthAttr(float(focal))
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(15.2908)

    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(look_at_matrix(eye, target))


def lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def yaw_from_delta(a, b):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    return math.degrees(math.atan2(dy, dx))


def build_loop_waypoints(center_x, center_y, z):
    """
    공장 통로를 크게 한 바퀴 도는 기본 경로.
    화면에서 벽/랙에 너무 붙으면 아래 좌표만 조정하면 됨.
    """
    return [
        (center_x - 0.9, center_y - 0.2, z),
        (center_x + 0.9, center_y - 0.2, z),
        (center_x + 0.9, center_y + 0.9, z),
        (center_x - 0.9, center_y + 0.9, z),
        (center_x - 0.9, center_y - 0.2, z),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="outputs/master_safety_factory_scene_robot_visible.usda")
    parser.add_argument("--robot", default="/World/Robots/AI_Worker")
    parser.add_argument("--out", default="outputs/patrol_frames")
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--fps", type=int, default=10)

    # 현재 보이는 작업 공간 기준. 필요 시 여기만 조정.
    parser.add_argument("--center-x", type=float, default=-0.35)
    parser.add_argument("--center-y", type=float, default=-3.10)
    parser.add_argument("--robot-z", type=float, default=0.86)
    parser.add_argument("--robot-scale", type=float, default=0.45)

    parser.add_argument("--camera-mode", choices=["follow", "fixed"], default="follow")
    args = parser.parse_args()

    stage_path = ROOT / args.stage
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    if not stage_path.exists():
        raise FileNotFoundError(f"Stage file not found: {stage_path}")

    ctx = omni.usd.get_context()
    ctx.open_stage(str(stage_path))

    app = omni.kit.app.get_app()

    for _ in range(240):
        app.update()

    stage = ctx.get_stage()
    if stage is None:
        raise RuntimeError("Failed to load stage")

    robot_prim = stage.GetPrimAtPath(args.robot)
    if not robot_prim or not robot_prim.IsValid():
        raise RuntimeError(f"Robot not found: {args.robot}")

    waypoints = build_loop_waypoints(args.center_x, args.center_y, args.robot_z)
    segments = len(waypoints) - 1
    frames_per_segment = max(1, args.frames // segments)

    camera_path = "/World/Cameras/Patrol_Follow_Camera"
    viewport = vp_utils.get_active_viewport()

    print("[STAGE]", stage_path)
    print("[ROBOT]", args.robot)
    print("[OUT]", out_dir)
    print("[FRAMES]", args.frames)
    print("[WAYPOINTS]")
    for p in waypoints:
        print(" ", p)

    frame_idx = 0

    for seg_idx in range(segments):
        p0 = waypoints[seg_idx]
        p1 = waypoints[seg_idx + 1]
        yaw = yaw_from_delta(p0, p1)

        for local_i in range(frames_per_segment):
            if frame_idx >= args.frames:
                break

            t = local_i / float(frames_per_segment)
            pos = lerp(p0, p1, t)

            set_robot_pose(
                stage,
                args.robot,
                pos=pos,
                yaw_deg=yaw,
                scale=(args.robot_scale, args.robot_scale, args.robot_scale),
            )

            # follow camera: 로봇을 따라가며 공장 배경이 보이도록 대각선 후방에서 촬영
            if args.camera_mode == "follow":
                eye = (pos[0] - 2.2, pos[1] - 2.0, pos[2] + 1.45)
                target = (pos[0], pos[1], pos[2] + 0.55)
                focal = 26.0
            else:
                eye = (args.center_x - 3.0, args.center_y - 3.2, args.robot_z + 2.0)
                target = (args.center_x, args.center_y, args.robot_z + 0.6)
                focal = 22.0

            create_or_update_camera(stage, camera_path, eye, target, focal=focal)
            viewport.camera_path = camera_path

            for _ in range(8):
                app.update()

            out_path = out_dir / f"patrol_{frame_idx:04d}.png"
            vp_utils.capture_viewport_to_file(viewport, str(out_path))

            for _ in range(5):
                app.update()

            print("[CAPTURE]", out_path)
            frame_idx += 1

    print("[DONE]", out_dir)
    simulation_app.close()


if __name__ == "__main__":
    main()
