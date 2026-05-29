import json
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": True,
    "width": 640,
    "height": 480,
})

import omni.client
from isaacsim.storage.native import get_assets_root_path


PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
OUT_JSON = PROJECT_ROOT / "assets" / "resolved_assets.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def stat_url(url: str) -> bool:
    try:
        result, entry = omni.client.stat(url)
        result_str = str(result)
        return "OK" in result_str
    except Exception as e:
        print(f"[ERROR] stat failed: {url} -> {e}")
        return False


def main():
    assets_root = get_assets_root_path().rstrip("/")
    print(f"[INFO] ASSETS_ROOT = {assets_root}")

    # assets_root가 이미 .../Assets/Isaac/5.1 까지 포함하므로
    # 상대 경로에는 Isaac/ 을 다시 붙이지 않는다.
    candidates = {
        "robot": [
            "Robots/NVIDIA/Jetbot/jetbot.usd",
            "Robots/NVIDIA/Jetbot/Jetbot.usd",
            "Robots/NVIDIA/Carter/carter.usd",
            "Robots/NVIDIA/Carter/carter_v1.usd",
            "Robots/NVIDIA/Nova_Carter/nova_carter.usd",
            "Robots/NVIDIA/Nova_Carter/nova_carter_sensors.usd",
            "Robots/NVIDIA/NovaCarter/nova_carter.usd",
            "Robots/Jetbot/jetbot.usd",
            "Robots/Carter/carter.usd",
        ],
        "environment": [
            "Environments/Grid/default_environment.usd",
            "Environments/Simple_Room/simple_room.usd",
            "Environments/Simple_Warehouse/warehouse.usd",
            "Environments/Simple_Warehouse/full_warehouse.usd",
            "Environments/Warehouse/warehouse.usd",
            "Environments/Factory/factory.usd",
        ],
        "manipulator": [
            "Robots/Franka/franka.usd",
            "Robots/Franka/franka_alt_fingers.usd",
            "Robots/UniversalRobots/ur10/ur10.usd",
        ],
    }

    resolved = {
        "assets_root": assets_root,
        "robot": None,
        "environment": None,
        "manipulator": None,
        "checked": {},
    }

    for group, paths in candidates.items():
        print(f"\n[CHECK] {group}")
        resolved["checked"][group] = []

        for rel_path in paths:
            url = f"{assets_root}/{rel_path}"
            ok = stat_url(url)
            status = "OK" if ok else "MISS"
            print(f"  [{status}] {url}")

            resolved["checked"][group].append({
                "path": rel_path,
                "url": url,
                "ok": ok,
            })

            if ok and resolved[group] is None:
                resolved[group] = url

    print("\n[RESOLVED]")
    print(json.dumps(resolved, indent=2))

    with open(OUT_JSON, "w") as f:
        json.dump(resolved, f, indent=2)

    print(f"\n[DONE] saved: {OUT_JSON}")

    simulation_app.close()


if __name__ == "__main__":
    main()
