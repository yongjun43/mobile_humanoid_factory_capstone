from pathlib import Path
import json

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

import omni.client

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
REGISTRY = ROOT / "configs" / "scene" / "asset_registry.json"


def check_path(path):
    if not path:
        return False, "EMPTY"

    if path.startswith("omniverse://") or path.startswith("http://") or path.startswith("https://"):
        try:
            result, entry = omni.client.stat(path)
            ok = "OK" in str(result)
            return ok, str(result)
        except Exception as e:
            return False, repr(e)

    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return p.exists(), str(p)


def main():
    reg = json.loads(REGISTRY.read_text())

    checks = []

    for item in reg.get("environment_candidates", []):
        checks.append(("environment", item["name"], item["path"]))

    for name, spec in reg.get("robots", {}).items():
        if spec.get("enabled", True):
            checks.append(("robot", name, spec["path"]))

    for name, spec in reg.get("simready_assets", {}).items():
        checks.append(("simready", name, spec["path"]))

    print("[ASSET REGISTRY PROBE]")
    print("=" * 90)

    ok_count = 0

    for group, name, path in checks:
        ok, status = check_path(path)
        print(f"[{group}] {name}")
        print(f"  path   : {path}")
        print(f"  ok     : {ok}")
        print(f"  status : {status}")
        print("-" * 90)

        if ok:
            ok_count += 1

    print(f"[SUMMARY] OK={ok_count}/{len(checks)}")

    simulation_app.close()


if __name__ == "__main__":
    main()
