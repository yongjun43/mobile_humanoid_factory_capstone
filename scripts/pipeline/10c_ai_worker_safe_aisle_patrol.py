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


def find_first_op(xformable, op_type):
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == op_type:
            return op
    return None


def get_vec3(op, default):
    if op is None:
        return list(default)
    v = op.Get()
    if v is None:
        return list(default)
    return [float(v[0]), float(v[1]), float(v[2])]


def set_vec3_op(op, values):
    type_name = str(op.GetAttr().GetTypeName()).lower()
    values = [float(v) for v in values]

    if "double3" in type_name:
        op.Set(Gf.Vec3d(*values))
    else:
        op.Set(Gf.Vec3f(*values))


def get_robot_ops(stage, robot_path):
    prim = stage.GetPrimAtPath(robot_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Robot root not found: {robot_path}")

    xf = UsdGeom.Xformable(prim)

    translate_op = find_first_op(xf, UsdGeom.XformOp.TypeTranslate)
    rotate_op = find_first_op(xf, UsdGeom.XformOp.TypeRotateXYZ)

    if translate_op is None:
        translate_op = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat, "safePatrol")

    if rotate_op is None:
        rotate_op = xf.AddRotateXYZOp(UsdGeom.XformOp.PrecisionFloat, "safePatrol")

    init_t = get_vec3(translate_op, [0.0, 0.0, 0.0])
    init_r = get_vec3(rotate_op, [0.0, 0.0, 0.0])

    return prim, translate_op, rotate_op, init_t, init_r


def smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def yaw_from_delta(p0, p1, yaw_offset=0.0):
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    if abs(dx) < 1e-8 and abs(dy) < 1e-8:
        return yaw_offset
    return math.degrees(math.atan2(dy, dx)) + yaw_offset


def parse_relative_waypoints(text):
    """
    예:
    --relative-waypoints "0,0;0.25,0;0.25,0.18;0,0.18;0,0"
    """
    pts = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        x, y = item.split(",")
        pts.append((float(x), float(y)))

    if len(pts) < 2:
        raise ValueError("At least 2 relative waypoints are required.")

    return pts


def parse_absolute_waypoints(text):
    pts = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        x, y = item.split(",")
        pts.append((float(x), float(y)))

    if len(pts) < 2:
        raise ValueError("At least 2 waypoints are required.")

    return pts


def list_cameras(stage):
    cams = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera):
            cams.append(str(prim.GetPath()))
    return cams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="outputs/master_safety_factory_scene_robot_visible.usda")
    parser.add_argument("--robot", default="/World/Robots/AI_Worker")
    parser.add_argument("--camera", default="/World/Camera")
    parser.add_argument("--out", default="outputs/patrol_safe_aisle_frames")
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--fps", type=int, default=10)

    parser.add_argument("--waypoints", default="")
    parser.add_argument("--relative-waypoints", default="")

    parser.add_argument("--yaw-offset", type=float, default=0.0)
    parser.add_argument("--hold-yaw", action="store_true")
    args = parser.parse_args()

    stage_path = ROOT / args.stage
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    if not stage_path.exists():
        raise FileNotFoundError(stage_path)

    ctx = omni.usd.get_context()
    ctx.open_stage(str(stage_path))

    app = omni.kit.app.get_app()
    for _ in range(240):
        app.update()

    stage = ctx.get_stage()
    if stage is None:
        raise RuntimeError("Failed to load stage")

    cam_prim = stage.GetPrimAtPath(args.camera)
    if not cam_prim or not cam_prim.IsValid() or not cam_prim.IsA(UsdGeom.Camera):
        print("[ERROR] Camera not found:", args.camera)
        print("[AVAILABLE CAMERAS]")
        for c in list_cameras(stage):
            print(c)
        raise RuntimeError(f"Invalid camera: {args.camera}")

    robot_prim, translate_op, rotate_op, init_t, init_r = get_robot_ops(stage, args.robot)

    start_x, start_y, locked_z = init_t[0], init_t[1], init_t[2]

    if args.waypoints:
        waypoints = parse_absolute_waypoints(args.waypoints)
    elif args.relative_waypoints:
        rel = parse_relative_waypoints(args.relative_waypoints)
        waypoints = [(start_x + dx, start_y + dy) for dx, dy in rel]
    else:
        # 기본 안전 경로: 매우 작은 통로 순찰.
        # 이전 0.55m 루프보다 작게 설정해서 tote/rack 관통 방지.
        rel = [
            (0.00, 0.00),
            (0.22, 0.00),
            (0.22, 0.16),
            (0.00, 0.16),
            (0.00, 0.00),
        ]
        waypoints = [(start_x + dx, start_y + dy) for dx, dy in rel]

    print("[STAGE]", stage_path)
    print("[ROBOT]", args.robot)
    print("[CAMERA]", args.camera)
    print("[OUT]", out_dir)
    print("[INITIAL_TRANSLATE]", init_t)
    print("[INITIAL_ROTATE]", init_r)
    print("[LOCKED_Z]", locked_z)
    print("[WAYPOINTS]")
    for p in waypoints:
        print(" ", p)

    viewport = vp_utils.get_active_viewport()
    viewport.camera_path = args.camera

    for _ in range(120):
        app.update()

    segments = len(waypoints) - 1
    frames_per_segment = max(1, args.frames // segments)

    frame_idx = 0

    for si in range(segments):
        p0 = waypoints[si]
        p1 = waypoints[si + 1]

        if args.hold_yaw:
            yaw = init_r[2]
        else:
            yaw = yaw_from_delta(p0, p1, args.yaw_offset)

        for fi in range(frames_per_segment):
            if frame_idx >= args.frames:
                break

            t = smoothstep(fi / float(frames_per_segment))
            x = p0[0] + (p1[0] - p0[0]) * t
            y = p0[1] + (p1[1] - p0[1]) * t

            # 핵심: Z는 현재 접지값 그대로 유지
            set_vec3_op(translate_op, [x, y, locked_z])

            # pitch/roll은 유지, yaw만 변경 또는 고정
            set_vec3_op(rotate_op, [init_r[0], init_r[1], yaw])

            for _ in range(8):
                app.update()

            out_path = out_dir / f"safe_patrol_{frame_idx:04d}.png"
            vp_utils.capture_viewport_to_file(viewport, str(out_path))

            for _ in range(5):
                app.update()

            print("[CAPTURE]", out_path)
            frame_idx += 1

    print("[DONE]", out_dir)

    simulation_app.close()


if __name__ == "__main__":
    main()
