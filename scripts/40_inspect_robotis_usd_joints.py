from pathlib import Path
import json

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

import omni.usd
from pxr import UsdPhysics

from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage


PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
ASSET_JSON = PROJECT_ROOT / "assets" / "robotis_ai_worker_assets.json"
OUT_JSON = PROJECT_ROOT / "outputs" / "logs" / "robotis_joint_tree.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def load_robotis_asset():
    with open(ASSET_JSON, "r") as f:
        data = json.load(f)
    return data.get("selected_usd")


def main():
    robot_usd = load_robotis_asset()
    print("[INFO] robot_usd:", robot_usd)

    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()

    add_reference_to_stage(robot_usd, "/World/RobotisAIWorker")

    world.reset()
    for _ in range(20):
        world.step(render=True)

    joints = []
    articulation_roots = []

    for prim in stage.Traverse():
        path = str(prim.GetPath())
        type_name = prim.GetTypeName()

        is_joint = (
            prim.IsA(UsdPhysics.Joint)
            or prim.IsA(UsdPhysics.RevoluteJoint)
            or prim.IsA(UsdPhysics.PrismaticJoint)
            or "Joint" in type_name
        )

        if is_joint:
            joints.append({
                "path": path,
                "type": type_name,
            })
            print("[JOINT]", path, type_name)

        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots.append(path)
            print("[ARTICULATION_ROOT]", path)

    result = {
        "robot_usd": robot_usd,
        "joint_count": len(joints),
        "articulation_roots": articulation_roots,
        "joints": joints,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    print("[DONE] joint_count:", len(joints))
    print("[DONE] articulation_roots:", articulation_roots)
    print("[DONE] saved:", OUT_JSON)

    simulation_app.close()


if __name__ == "__main__":
    main()
