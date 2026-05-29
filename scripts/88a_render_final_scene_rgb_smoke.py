import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--stage", default="outputs/factory_hero_scene_robotis_ai_worker.usda")
parser.add_argument("--out", default="datasets/robotis_replicator_final_scene_smoke_rgb")
parser.add_argument("--frames", type=int, default=10)
args = parser.parse_args()

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

import omni.usd
from isaacsim.sensors.camera import Camera
from isaacsim.core.api import World
from isaacsim.core.utils.rotations import euler_angles_to_quat

import math


ROOT = Path.home() / "mobile_humanoid_factory_capstone"
STAGE_PATH = ROOT / args.stage
OUT_DIR = ROOT / args.out
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_rgb(rgb, path: Path):
    if rgb is None:
        print("[WARN] RGB is None:", path)
        return False

    arr = np.asarray(rgb)

    if arr.ndim != 3:
        print("[WARN] invalid RGB shape:", arr.shape)
        return False

    if arr.shape[-1] == 4:
        arr = arr[:, :, :3]

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    print("[SAVE]", path)
    return True


def main():
    if not STAGE_PATH.exists():
        raise FileNotFoundError(STAGE_PATH)

    print("[INFO] open stage:", STAGE_PATH)
    omni.usd.get_context().open_stage(str(STAGE_PATH))

    for _ in range(180):
        simulation_app.update()

    world = World(stage_units_in_meters=1.0)

    camera = Camera(
        prim_path="/World/Sensors/RGBSmokeCamera",
        name="rgb_smoke_camera",
        position=np.array([-3.2, -2.35, 1.55]),
        orientation=euler_angles_to_quat(np.array([math.radians(68), 0.0, math.radians(-42)])),
        frequency=30,
        resolution=(1280, 720),
    )
    world.scene.add(camera)

    world.reset()
    camera.initialize()

    for _ in range(60):
        world.step(render=True)

    saved = 0

    for i in range(args.frames):
        world.step(render=True)
        rgb = camera.get_rgb()
        if save_rgb(rgb, OUT_DIR / f"rgb_smoke_{i:04d}.png"):
            saved += 1

    print("[DONE] saved:", saved)
    print("[DONE] output:", OUT_DIR)

    simulation_app.close()


if __name__ == "__main__":
    main()
