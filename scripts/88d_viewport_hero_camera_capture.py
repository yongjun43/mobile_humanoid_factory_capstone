import argparse
import asyncio
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--stage", default="outputs/factory_hero_scene_robotis_ai_worker_clean.usda")
parser.add_argument("--out", default="outputs/viewport_hero")
parser.add_argument("--frames", type=int, default=10)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)

# camera preset
parser.add_argument(
    "--preset",
    default="hero",
    choices=["hero", "wide", "left_robot", "robot_arm", "overhead"]
)

args = parser.parse_args()

simulation_app = SimulationApp({
    "headless": False,
    "width": args.width,
    "height": args.height,
})

import omni.usd
import omni.kit.app
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

STAGE_PATH = ROOT / args.stage
if not STAGE_PATH.exists():
    # clean stage가 없으면 original stage로 fallback
    fallback = ROOT / "outputs" / "factory_hero_scene_robotis_ai_worker.usda"
    print(f"[WARN] clean stage not found: {STAGE_PATH}")
    print(f"[WARN] fallback stage: {fallback}")
    STAGE_PATH = fallback

OUT_DIR = ROOT / args.out
OUT_DIR.mkdir(parents=True, exist_ok=True)


CAMERA_PRESETS = {
    # 첨부 이미지처럼 좌측 AI Worker + 우측 로봇암이 같이 보이는 구도
    "hero": {
        "eye": [-3.20, -2.35, 1.55],
        "target": [0.10, -0.35, 1.05],
    },

    # 전체 공장 장면 확인용
    "wide": {
        "eye": [-4.30, -3.20, 2.05],
        "target": [0.25, -0.20, 1.05],
    },

    # ROBOTIS AI Worker 쪽 확인용
    "left_robot": {
        "eye": [-3.00, -1.65, 1.45],
        "target": [-1.75, -0.55, 1.10],
    },

    # 노란 로봇암/공정 셀 확인용
    "robot_arm": {
        "eye": [-0.80, -2.10, 1.55],
        "target": [1.55, -0.30, 1.45],
    },

    # 위에서 전체 배치 확인용
    "overhead": {
        "eye": [-0.30, -2.00, 4.20],
        "target": [0.30, -0.25, 0.85],
    },
}


async def wait_updates(n: int):
    app = omni.kit.app.get_app()
    for _ in range(n):
        await app.next_update_async()


async def main_async():
    if not STAGE_PATH.exists():
        raise FileNotFoundError(f"Stage not found: {STAGE_PATH}")

    print("[INFO] open stage:", STAGE_PATH)
    ctx = omni.usd.get_context()
    ctx.open_stage(str(STAGE_PATH))

    await wait_updates(240)

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("No active viewport")

    viewport.resolution = (args.width, args.height)

    preset = CAMERA_PRESETS[args.preset]
    eye = preset["eye"]
    target = preset["target"]

    print("[INFO] preset:", args.preset)
    print("[INFO] eye:", eye)
    print("[INFO] target:", target)

    # set_camera_view는 SyntheticData/Replicator를 쓰지 않는 viewport camera 제어 함수
    try:
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(
            eye=eye,
            target=target,
            camera_prim_path="/OmniverseKit_Persp"
        )
        viewport.camera_path = "/OmniverseKit_Persp"
        print("[INFO] viewport camera set by set_camera_view: /OmniverseKit_Persp")

    except Exception as e:
        print("[WARN] set_camera_view failed:", e)
        print("[WARN] fallback to existing /World/Cameras/CinematicCamera")
        viewport.camera_path = "/World/Cameras/CinematicCamera"

    await wait_updates(120)

    for i in range(args.frames):
        out_path = OUT_DIR / f"{args.preset}_{i:04d}.png"
        capture_viewport_to_file(viewport, str(out_path))
        await wait_updates(20)
        print("[SAVE]", out_path)

    await wait_updates(60)
    print("[DONE] screenshots:", OUT_DIR)


def main():
    task = asyncio.ensure_future(main_async())

    total_updates = 600 + args.frames * 40

    for _ in range(total_updates):
        simulation_app.update()
        if task.done():
            break

    if task.done() and task.exception():
        raise task.exception()

    simulation_app.close()


if __name__ == "__main__":
    main()
