import argparse
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--stage", default="outputs/factory_hero_scene_robotis_ai_worker.usda")
parser.add_argument("--out", default="datasets/robotis_replicator_final_scene")
parser.add_argument("--frames", type=int, default=120)
parser.add_argument(
    "--camera",
    default="cinematic",
    choices=["cinematic", "shoulder", "cctv"]
)
args = parser.parse_args()

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

import omni.usd
import omni.replicator.core as rep
from pxr import Usd, Semantics

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

STAGE_PATH = ROOT / args.stage
OUT_DIR = ROOT / args.out
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAMERA_PATHS = {
    "cinematic": "/World/Cameras/CinematicCamera",
    "shoulder": "/World/Sensors/ShoulderCamera",
    "cctv": "/World/Sensors/CCTV_01",
}

SEMANTIC_TARGETS = {
    "/World/Process_Line/TargetParts": "target_part",
    "/World/Process_Line/InspectionTray": "inspection_tray",
    "/World/Props/Totes": "box",
    "/World/Props/Racks": "rack",
    "/World/Props/Pallets": "pallet",
    "/World/Props/WarningCones": "warning_cone",
    "/World/Robots/AI_Worker": "ai_worker",
    "/World/Robots/RobotArm": "robot_arm",
    "/World/Process_Line/Conveyor": "conveyor",
    "/World/Props/SafetyLines": "safety_line",
}


def apply_semantic(prim, label: str):
    if not prim or not prim.IsValid():
        return False

    try:
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)
        return True
    except Exception:
        return False


def apply_semantic_recursive(stage, root_path: str, label: str):
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        print(f"[WARN] semantic root missing: {root_path}")
        return

    count = 0
    for prim in Usd.PrimRange(root):
        if prim.IsValid():
            if apply_semantic(prim, label):
                count += 1

    print(f"[SEMANTIC] {root_path} -> {label}, prims={count}")


def main():
    if not STAGE_PATH.exists():
        raise FileNotFoundError(f"Final stage not found: {STAGE_PATH}")

    print("[INFO] opening final stage:", STAGE_PATH)
    ctx = omni.usd.get_context()
    ctx.open_stage(str(STAGE_PATH))

    for _ in range(120):
        simulation_app.update()

    stage = ctx.get_stage()

    if stage is None:
        raise RuntimeError("Failed to open USD stage")

    for root_path, label in SEMANTIC_TARGETS.items():
        apply_semantic_recursive(stage, root_path, label)

    camera_path = CAMERA_PATHS[args.camera]
    camera_prim = stage.GetPrimAtPath(camera_path)

    if not camera_prim or not camera_prim.IsValid():
        raise RuntimeError(f"Camera not found: {camera_path}")

    print("[INFO] camera:", camera_path)
    print("[INFO] output:", OUT_DIR)

    render_product = rep.create.render_product(camera_path, (1280, 720))

    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(
        output_dir=str(OUT_DIR),
        rgb=True,
        semantic_segmentation=True,
        bounding_box_2d_tight=True,
    )
    writer.attach([render_product])

    with rep.trigger.on_frame(num_frames=args.frames):
        pass

    print("[INFO] running replicator frames:", args.frames)
    rep.orchestrator.run()

    try:
        rep.orchestrator.wait_until_complete()
    except Exception:
        for _ in range(args.frames * 5):
            simulation_app.update()

    for _ in range(60):
        simulation_app.update()

    print("[DONE] replicator dataset:", OUT_DIR)
    simulation_app.close()


if __name__ == "__main__":
    main()
