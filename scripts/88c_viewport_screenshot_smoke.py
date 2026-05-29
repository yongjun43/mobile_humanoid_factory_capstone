import argparse
import asyncio
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--stage", default="outputs/factory_hero_scene_robotis_ai_worker_clean.usda")
parser.add_argument("--out", default="outputs/viewport_smoke")
parser.add_argument("--frames", type=int, default=10)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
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
OUT_DIR = ROOT / args.out
OUT_DIR.mkdir(parents=True, exist_ok=True)


async def wait_updates(n: int):
    app = omni.kit.app.get_app()
    for _ in range(n):
        await app.next_update_async()


async def main_async():
    if not STAGE_PATH.exists():
        raise FileNotFoundError(STAGE_PATH)

    print("[INFO] open stage:", STAGE_PATH)
    ctx = omni.usd.get_context()
    ctx.open_stage(str(STAGE_PATH))

    await wait_updates(240)

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("No active viewport")

    camera_path = "/World/Cameras/CinematicCamera"
    viewport.camera_path = camera_path
    viewport.resolution = (args.width, args.height)

    print("[INFO] viewport camera:", camera_path)
    print("[INFO] output:", OUT_DIR)

    await wait_updates(80)

    for i in range(args.frames):
        out_path = OUT_DIR / f"viewport_{i:04d}.png"
        capture_viewport_to_file(viewport, str(out_path))
        await wait_updates(20)
        print("[SAVE]", out_path)

    await wait_updates(60)
    print("[DONE] screenshots:", OUT_DIR)


def main():
    task = asyncio.ensure_future(main_async())

    total_updates = 500 + args.frames * 40
    for _ in range(total_updates):
        simulation_app.update()
        if task.done():
            break

    if task.done() and task.exception():
        raise task.exception()

    simulation_app.close()


if __name__ == "__main__":
    main()
