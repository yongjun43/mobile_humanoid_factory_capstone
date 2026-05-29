from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

import json
from pathlib import Path
import numpy as np

from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage

try:
    from isaacsim.core.prims import Articulation
    API_PATH = "isaacsim.core.prims.Articulation"
except Exception:
    try:
        from isaacsim.core.api.articulations import Articulation
        API_PATH = "isaacsim.core.api.articulations.Articulation"
    except Exception:
        try:
            from omni.isaac.core.articulations import Articulation
            API_PATH = "omni.isaac.core.articulations.Articulation"
        except Exception as e:
            raise RuntimeError(f"Cannot import Articulation API: {e}")


PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
ASSET_JSON = PROJECT_ROOT / "assets" / "robotis_ai_worker_assets.json"
JOINT_TREE = PROJECT_ROOT / "outputs" / "logs" / "robotis_joint_tree.json"


def load_robotis_asset():
    with open(ASSET_JSON, "r") as f:
        return json.load(f).get("selected_usd")


def main():
    print("[INFO] Articulation API:", API_PATH)

    robot_usd = load_robotis_asset()
    world = World(stage_units_in_meters=1.0)

    add_reference_to_stage(robot_usd, "/World/RobotisAIWorker")

    world.reset()
    for _ in range(50):
        world.step(render=True)

    joint_data = json.loads(JOINT_TREE.read_text())
    roots = joint_data.get("articulation_roots", [])

    print("[INFO] articulation root candidates:", roots)

    candidate_paths = roots + [
        "/World/RobotisAIWorker",
        "/World/RobotisAIWorker/ffw_bg2_follower",
        "/World/RobotisAIWorker/Model",
        "/World/RobotisAIWorker/Model/ffw_bg2_follower",
    ]

    for path in candidate_paths:
        try:
            robot = Articulation(path)
            robot.initialize()

            dof_names = getattr(robot, "dof_names", None)
            num_dof = len(dof_names) if dof_names is not None else -1

            print(f"[TRY] {path}")
            print("  dof_count:", num_dof)
            print("  dof_names:", dof_names)

            if dof_names and len(dof_names) > 0:
                print("[SUCCESS] usable articulation path:", path)
                break

        except Exception as e:
            print(f"[FAIL] {path}: {e}")

    simulation_app.close()


if __name__ == "__main__":
    main()
