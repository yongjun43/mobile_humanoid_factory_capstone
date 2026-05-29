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
OUT_JSON = PROJECT_ROOT / "assets" / "realistic_assets.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def stat_url(url: str) -> bool:
    try:
        result, entry = omni.client.stat(url)
        result_str = str(result)
        return "OK" in result_str
    except Exception as e:
        print(f"[ERROR] {url} -> {e}")
        return False


def main():
    assets_root = get_assets_root_path().rstrip("/")
    print(f"[INFO] ASSETS_ROOT = {assets_root}")

    # 중요: assets_root 뒤에 Isaac/ 을 추가해야 실제 Isaac asset 경로가 된다.
    candidates = {
        "environment": [
            f"{assets_root}/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd",
            f"{assets_root}/Isaac/Environments/Simple_Warehouse/warehouse.usd",
        ],
        "robot": [
            f"{assets_root}/Isaac/Robots/Carter/nova_carter.usd",
            f"{assets_root}/Isaac/Samples/ROS2/Robots/Nova_Carter_ROS.usd",
        ],
        "props_root": [
            f"{assets_root}/Isaac/Props",
        ],
    }

    resolved = {
        "assets_root": assets_root,
        "environment": None,
        "robot": None,
        "props_root": None,
        "checked": {},
    }

    for group, urls in candidates.items():
        print(f"\n[CHECK] {group}")
        resolved["checked"][group] = []

        for url in urls:
            ok = stat_url(url)
            print(f"  [{'OK' if ok else 'MISS'}] {url}")

            resolved["checked"][group].append({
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
