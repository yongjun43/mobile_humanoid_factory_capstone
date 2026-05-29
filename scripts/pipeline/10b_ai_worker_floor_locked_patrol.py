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


def set_vec3_op(op, values):
    """
    기존 USD transform op가 float3/double3로 섞여 있어 type mismatch 방지.
    """
    type_name = str(op.GetAttr().GetTypeName())
    values = [float(v) for v in values]

    if "double3" in type_name.lower():
        op.Set(Gf.Vec3d(*values))
    else:
        op.Set(Gf.Vec3f(*values))


def get_vec3(op, default):
    if op is None:
        return list(default)

    v = op.Get()
    if v is None:
        return list(default)

    return [float(v[0]), float(v[1]), float(v[2])]


def get_robot_xform(stage, robot_path):
    prim = stage.GetPrimAtPath(robot_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Robot root not found: {robot_path}")

    xf = UsdGeom.Xformable(prim)

    translate_op = find_first_op(xf, UsdGeom.XformOp.TypeTranslate)
    rotate_op = find_first_op(xf, UsdGeom.XformOp.TypeRotateXYZ)

    if translate_op is None:
        translate_op = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat, "floorLocked")

    if rotate_op is None:
        rotate_op = xf.AddRotateXYZOp(UsdGeom.XformOp.PrecisionFloat, "floorLocked")

    translate = get_vec3(translate_op, [0.0, 0.0, 0.0])
    rotate = get_vec3(rotate_op, [0.0, 0.0, 0.0])

    return prim, xf, translate_op, rotate_op, translate, rotate


def compute_bbox(stage, prim):
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )
    box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    if box.IsEmpty():
        return None
    return box


def yaw_from_delta(p0, p1, yaw_offset=0.0):
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]

    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return yaw_offset

    return math.degrees(math.atan2(dy, dx)) + yaw_offset


def smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def lerp2(p0, p1, t):
    return (
        p0[0] + (p1[0] - p0[0]) * t,
        p0[1] + (p1[1] - p0[1]) * t,
    )


def parse_waypoints(text, start_x, start_y):
    """
    --waypoints "x1,y1;x2,y2;x3,y3"
    입력이 없으면 현재 위치 주변에서 작은 안전 루프 생성.
    """
    if text:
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

    # 기본값: 현재 로봇 위치 주변의 작은 루프.
    # 큰 창고 한 바퀴가 아니라 충돌 방지용 안전 테스트 루프.
    return [
        (start_x, start_y),
        (start_x + 0.55, start_y),
        (start_x + 0.55, start_y + 0.55),
        (start_x, start_y + 0.55),
        (start_x, start_y),
    ]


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
    parser.add_argument("--out", default="outputs/patrol_floor_locked_frames")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--fps", type=int, default=10)

    # 직접 waypoint를 넣으면 그것을 사용.
    # 예: --waypoints "-1.2,-3.2;-0.5,-3.2;-0.5,-2.7;-1.2,-2.7;-1.2,-3.2"
    parser.add_argument("--waypoints", default="")

    # 로봇 모델의 정면 방향이 안 맞으면 90, -90, 180 등으로 조정.
    parser.add_argument("--yaw-offset", type=float, default=0.0)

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

    cam_prim = stage.GetPrimAtPath(args.camera)
    if not cam_prim or not cam_prim.IsValid() or not cam_prim.IsA(UsdGeom.Camera):
        print("[ERROR] Camera not found:", args.camera)
        print("[AVAILABLE CAMERAS]")
        for cam in list_cameras(stage):
            print(cam)
        raise RuntimeError(f"Invalid camera: {args.camera}")

    prim, xf, translate_op, rotate_op, init_t, init_r = get_robot_xform(stage, args.robot)

    bbox = compute_bbox(stage, prim)
    if bbox is not None:
        mn = bbox.GetMin()
        mx = bbox.GetMax()
        print("[ROBOT_BBOX_MIN]", tuple(round(v, 4) for v in mn))
        print("[ROBOT_BBOX_MAX]", tuple(round(v, 4) for v in mx))
        print("[ROBOT_BBOX_SIZE]", tuple(round(v, 4) for v in (mx - mn)))

    start_x = init_t[0]
    start_y = init_t[1]
    locked_z = init_t[2]

    # 현재 바닥 접지된 Z를 그대로 유지한다.
    print("[LOCKED_Z]", locked_z)
    print("[INITIAL_TRANSLATE]", init_t)
    print("[INITIAL_ROTATE]", init_r)

    waypoints = parse_waypoints(args.waypoints, start_x, start_y)

    print("[WAYPOINTS]")
    for p in waypoints:
        print(" ", p)

    viewport = vp_utils.get_active_viewport()
    viewport.camera_path = args.camera

    for _ in range(120):
        app.update()

    total_segments = len(waypoints) - 1
    frames_per_segment = max(1, args.frames // total_segments)

    frame_idx = 0

    for si in range(total_segments):
        p0 = waypoints[si]
        p1 = waypoints[si + 1]

        yaw = yaw_from_delta(p0, p1, args.yaw_offset)

        for fi in range(frames_per_segment):
            if frame_idx >= args.frames:
                break

            t = smoothstep(fi / float(frames_per_segment))
            x, y = lerp2(p0, p1, t)

            # 핵심: Z는 절대 바꾸지 않음.
            set_vec3_op(translate_op, [x, y, locked_z])

            # X/Y pitch/roll은 기존값 유지, Z yaw만 변경.
            set_vec3_op(rotate_op, [init_r[0], init_r[1], yaw])

            for _ in range(8):
                app.update()

            out_path = out_dir / f"floor_patrol_{frame_idx:04d}.png"
            vp_utils.capture_viewport_to_file(viewport, str(out_path))

            for _ in range(5):
                app.update()

            print("[CAPTURE]", out_path)
            frame_idx += 1

    print("[DONE]", out_dir)

    simulation_app.close()


if __name__ == "__main__":
    main()
