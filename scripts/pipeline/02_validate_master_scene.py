from pathlib import Path

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

from pxr import Usd

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
STAGE = ROOT / "outputs" / "master_safety_factory_scene.usda"

CHECK_PATHS = [
    "/World",
    "/World/Environment",
    "/World/Robots",
    "/World/Robots/AI_Worker",
    "/World/Process_Line",
    "/World/Process_Line/ConveyorReal",
    "/World/Safety",
    "/World/Safety/ExtinguisherReal",
    "/World/Props",
    "/World/Hazards",
    "/World/Hazards/FireSpark",
    "/World/Safety/SuppressionSpray",
    "/World/Lights"
]

SUSPECT_PATHS = [
    "/World/Robots/AI_Worker/ffw_bg2_follower/left_arm/arm_l_link6/collisions/arm_l_link6",
    "/World/Robots/AI_Worker/ffw_bg2_follower/left_arm/arm_l_link6",
    "/World/Robots/AI_Worker/ffw_bg2_follower/left_arm"
]

def main():
    if not STAGE.exists():
        raise FileNotFoundError(STAGE)

    stage = Usd.Stage.Open(str(STAGE))
    if stage is None:
        raise RuntimeError(f"Failed to open stage: {STAGE}")

    print("[STAGE]", STAGE)
    print("[PRIM COUNT]", len(list(stage.Traverse())))

    print("\n[CORE PATH CHECK]")
    for p in CHECK_PATHS:
        prim = stage.GetPrimAtPath(p)
        print(f"{p}: {prim.IsValid()}")

    print("\n[SUSPECT AI_WORKER COLLISION PATH CHECK]")
    for p in SUSPECT_PATHS:
        prim = stage.GetPrimAtPath(p)
        print(f"{p}: {prim.IsValid()}")

    print("\n[AI_WORKER CHILDREN SAMPLE]")
    root = stage.GetPrimAtPath("/World/Robots/AI_Worker")
    if root and root.IsValid():
        count = 0
        for prim in Usd.PrimRange(root):
            print(prim.GetPath())
            count += 1
            if count >= 80:
                break

    simulation_app.close()

if __name__ == "__main__":
    main()
