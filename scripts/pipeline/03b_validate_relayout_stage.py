from pathlib import Path
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

from pxr import Usd

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
STAGE = ROOT / "outputs" / "master_safety_factory_scene_relayout.usda"

paths = [
    "/World/Robots/AI_Worker",
    "/World/Process_Line/ConveyorReal",
    "/World/Safety/ExtinguisherReal",
    "/World/Hazards/FireSpark",
    "/World/Safety/SuppressionSpray",
    "/World/Props/Totes/ToteBoxReal_01"
]

stage = Usd.Stage.Open(str(STAGE))
if stage is None:
    raise RuntimeError(f"Failed to open stage: {STAGE}")

print("[STAGE]", STAGE)
print("[PRIM_COUNT]", len(list(stage.Traverse())))

for p in paths:
    prim = stage.GetPrimAtPath(p)
    print(f"{p}: {prim.IsValid()}")

simulation_app.close()
