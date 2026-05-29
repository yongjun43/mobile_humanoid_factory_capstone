from pathlib import Path
import json
import numpy as np

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

import omni.usd
import omni.replicator.core as rep

from pxr import UsdGeom, Gf, Semantics

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.utils.stage import add_reference_to_stage


PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"

ASSET_JSON = PROJECT_ROOT / "assets" / "robotis_ai_worker_assets.json"
REALISTIC_ASSET_JSON = PROJECT_ROOT / "assets" / "realistic_assets.json"

OUT_DIR = PROJECT_ROOT / "datasets" / "robotis_replicator"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    if not path.exists():
        print(f"[WARN] json not found: {path}")
        return {}
    with open(path, "r") as f:
        return json.load(f)


def set_semantic_label(stage, prim_path: str, label: str):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        print(f"[WARN] invalid semantic prim: {prim_path}")
        return

    try:
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)
        print(f"[SEMANTIC] {prim_path} -> {label}")
    except Exception as e:
        print(f"[WARN] semantic label failed: {prim_path} -> {label}, {e}")


def set_xform_pose(stage, prim_path: str, x: float, y: float, z: float, yaw_deg: float = 0.0):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        UsdGeom.Xform.Define(stage, prim_path)
        prim = stage.GetPrimAtPath(prim_path)

    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(x, y, z))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw_deg))


def add_custom_labeled_objects(world: World, stage):
    objects = [
        {
            "name": "TargetBox",
            "position": [0.2, -0.2, 0.25],
            "scale": [0.35, 0.35, 0.35],
            "color": [0.0, 0.35, 0.90],
            "label": "box",
        },
        {
            "name": "FallenObject",
            "position": [0.8, 0.1, 0.08],
            "scale": [0.45, 0.25, 0.15],
            "color": [0.75, 0.05, 0.05],
            "label": "fallen_object",
        },
        {
            "name": "SafetyZone",
            "position": [1.4, 0.0, 0.02],
            "scale": [1.2, 1.2, 0.03],
            "color": [0.95, 0.85, 0.05],
            "label": "safety_zone",
        },
        {
            "name": "BlueBoxNearRack",
            "position": [-1.0, 0.8, 0.25],
            "scale": [0.35, 0.35, 0.35],
            "color": [0.0, 0.25, 0.85],
            "label": "box",
        },
        {
            "name": "WorkerDummy",
            "position": [3.0, 0.7, 0.9],
            "scale": [0.35, 0.25, 1.75],
            "color": [0.95, 0.50, 0.08],
            "label": "worker",
        },
    ]

    for obj in objects:
        prim_path = f"/World/{obj['name']}"
        world.scene.add(
            FixedCuboid(
                prim_path=prim_path,
                name=obj["name"].lower(),
                position=np.array(obj["position"]),
                scale=np.array(obj["scale"]),
                color=np.array(obj["color"]),
            )
        )
        set_semantic_label(stage, prim_path, obj["label"])


def main():
    assets = load_json(ASSET_JSON)
    realistic = load_json(REALISTIC_ASSET_JSON)

    robot_usd = assets.get("selected_usd")
    env_url = realistic.get("environment")

    print("[INFO] robot_usd:", robot_usd)
    print("[INFO] env_url:", env_url)
    print("[INFO] output_dir:", OUT_DIR)

    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()

    UsdGeom.Xform.Define(stage, "/World")

    if env_url:
        print("[INFO] referencing warehouse:", env_url)
        add_reference_to_stage(env_url, "/World/Warehouse")
        set_semantic_label(stage, "/World/Warehouse", "warehouse")
    else:
        print("[WARN] env_url missing. using default ground plane")
        world.scene.add_default_ground_plane()

    if robot_usd and Path(robot_usd).exists():
        print("[INFO] referencing ROBOTIS AI Worker:", robot_usd)
        add_reference_to_stage(robot_usd, "/World/RobotisAIWorker")
        set_xform_pose(stage, "/World/RobotisAIWorker", -1.5, -0.5, 0.0, 0.0)
        set_semantic_label(stage, "/World/RobotisAIWorker", "ai_worker")
    else:
        print("[WARN] ROBOTIS USD missing. ai_worker label skipped.")

    add_custom_labeled_objects(world, stage)

    world.reset()

    # 렌더 안정화
    for _ in range(60):
        world.step(render=True)

    # Replicator camera
    camera = rep.create.camera(
        position=(-1.0, -2.0, 1.6),
        rotation=(65, 0, 25),
        focal_length=28,
    )

    render_product = rep.create.render_product(camera, (1024, 768))

    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(
        output_dir=str(OUT_DIR),
        rgb=True,
        semantic_segmentation=True,
        bounding_box_2d_tight=True,
    )
    writer.attach([render_product])

    # Domain randomization: labeled objects 위치를 약간 흔들어 데이터 다양화
    target_box = rep.get.prims(path_pattern="/World/TargetBox")
    fallen_obj = rep.get.prims(path_pattern="/World/FallenObject")
    blue_box = rep.get.prims(path_pattern="/World/BlueBoxNearRack")

    with rep.trigger.on_frame(num_frames=120):
        with target_box:
            rep.modify.pose(
                position=rep.distribution.uniform(
                    (-0.2, -0.8, 0.25),
                    (1.4, 0.4, 0.25),
                )
            )

        with fallen_obj:
            rep.modify.pose(
                position=rep.distribution.uniform(
                    (0.5, -0.4, 0.08),
                    (2.0, 0.8, 0.08),
                )
            )

        with blue_box:
            rep.modify.pose(
                position=rep.distribution.uniform(
                    (-1.4, 0.4, 0.25),
                    (-0.4, 1.2, 0.25),
                )
            )

    print("[INFO] Running Replicator orchestrator")
    rep.orchestrator.run()

    # writer flush 대기
    for _ in range(30):
        world.step(render=True)

    print("[DONE] Replicator dataset generated:", OUT_DIR)
    simulation_app.close()


if __name__ == "__main__":
    main()
