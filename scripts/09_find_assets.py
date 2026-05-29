from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

try:
    from isaacsim.storage.native import get_assets_root_path
    assets_root = get_assets_root_path()
    print("ASSETS_ROOT:", assets_root)
except Exception as e:
    print("[WARN] get_assets_root_path failed:", e)

simulation_app.close()
