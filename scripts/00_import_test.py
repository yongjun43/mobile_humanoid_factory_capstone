from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": True,
    "width": 640,
    "height": 480,
})

print("[OK] SimulationApp imported")

try:
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.sensors.camera import Camera
    from isaacsim.core.utils.rotations import euler_angles_to_quat
    print("[OK] isaacsim.* import path works")
except Exception as e:
    print("[FAIL] isaacsim.* import path failed:", e)

simulation_app.close()
