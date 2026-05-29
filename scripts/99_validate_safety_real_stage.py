from pathlib import Path

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

from pxr import Usd

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
STAGE = ROOT / "outputs" / "factory_hero_scene_safety_real.usda"

EXPECTED = [
    "/World/Safety/ExtinguisherReal",
    "/World/Props/Totes/ToteBoxReal_01",
    "/World/Process_Line/ConveyorReal",
    "/World/Hazards/FireSpark",
    "/World/Safety/SuppressionSpray",
    "/World/Safety/EStop",
]

PROXY_SHOULD_BE_REMOVED = [
    "/World/Safety/Extinguisher",
    "/World/Process_Line/Conveyor",
    "/World/Props/Totes",
]

def main():
    if not STAGE.exists():
        raise FileNotFoundError(STAGE)

    stage = Usd.Stage.Open(str(STAGE))
    if stage is None:
        raise RuntimeError(f"Failed to open stage: {STAGE}")

    print("[STAGE]", STAGE)

    print("\n[EXPECTED REAL / SAFETY PRIMS]")
    for p in EXPECTED:
        prim = stage.GetPrimAtPath(p)
        print(f"{p}: {'OK' if prim and prim.IsValid() else 'MISSING'}")

    print("\n[PROXY CHECK]")
    for p in PROXY_SHOULD_BE_REMOVED:
        prim = stage.GetPrimAtPath(p)
        print(f"{p}: {'STILL_EXISTS' if prim and prim.IsValid() else 'REMOVED_OR_NOT_FOUND'}")

    print("\n[REAL ASSET CHILDREN]")
    for p in ["/World/Safety", "/World/Props/Totes", "/World/Process_Line"]:
        prim = stage.GetPrimAtPath(p)
        print(f"\n{p}")
        if prim and prim.IsValid():
            for child in prim.GetChildren():
                print(" -", child.GetPath())

    simulation_app.close()

if __name__ == "__main__":
    main()
