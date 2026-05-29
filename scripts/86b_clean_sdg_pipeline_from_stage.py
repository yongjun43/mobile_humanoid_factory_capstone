from pathlib import Path
import argparse

from isaacsim import SimulationApp

# pxr import는 SimulationApp 초기화 이후에 해야 함
simulation_app = SimulationApp({
    "headless": True,
})

from pxr import Usd

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

REMOVE_PATHS = [
    "/Render/PostProcess/SDGPipeline",
    "/Render/PostProcess/SDGPipeline_01",
    "/Render/Products",
    "/Replicator",
    "/OmniverseKit_Persp",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="outputs/factory_hero_scene_robotis_ai_worker.usda"
    )
    parser.add_argument(
        "--out",
        default="outputs/factory_hero_scene_robotis_ai_worker_clean.usda"
    )
    args = parser.parse_args()

    stage_path = ROOT / args.stage
    out_path = ROOT / args.out

    if not stage_path.exists():
        raise FileNotFoundError(f"Stage not found: {stage_path}")

    print("[INFO] open stage:", stage_path)

    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"Failed to open stage: {stage_path}")

    removed = []

    for path in REMOVE_PATHS:
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            print("[REMOVE]", path)
            stage.RemovePrim(path)
            removed.append(path)

    render = stage.GetPrimAtPath("/Render")
    if render and render.IsValid():
        print("[INFO] Remaining /Render children:")
        for child in render.GetChildren():
            print(" -", child.GetPath())

    stage.Export(str(out_path))

    print("[DONE] input:", stage_path)
    print("[DONE] output:", out_path)
    print("[DONE] removed:", removed)

    simulation_app.close()


if __name__ == "__main__":
    main()
