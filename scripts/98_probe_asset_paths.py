from pathlib import Path
import json
import argparse

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.client

ROOT = Path.home() / "mobile_humanoid_factory_capstone"


def omni_stat(path: str):
    try:
        result, entry = omni.client.stat(path)
        return str(result), entry
    except Exception as e:
        return f"ERROR: {e}", None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="configs/scene/safety_real_asset_manifest.json")
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text())

    paths = []

    env = manifest.get("environment", {})
    for k, v in env.items():
        if v:
            paths.append((f"environment.{k}", v))

    robots = manifest.get("robots", {})
    for k, v in robots.items():
        if v:
            paths.append((f"robots.{k}", v))

    assets = manifest.get("real_assets", {})
    for name, spec in assets.items():
        p = spec.get("path", "")
        if p:
            paths.append((f"real_assets.{name}", p))

    print("[ASSET PATH PROBE]")
    ok_count = 0

    for name, path in paths:
        if path.startswith("omniverse://"):
            status, entry = omni_stat(path)
            ok = "OK" in status or "Result.OK" in status
            print(f"{name}: {path}")
            print(f"  status: {status}")
            if entry:
                print(f"  size: {getattr(entry, 'size', None)}")
            if ok:
                ok_count += 1
        else:
            p = Path(path)
            if not p.is_absolute():
                p = ROOT / p
            ok = p.exists()
            print(f"{name}: {p}")
            print(f"  exists: {ok}")
            if ok:
                ok_count += 1

    print(f"[SUMMARY] ok={ok_count}, total={len(paths)}")
    simulation_app.close()


if __name__ == "__main__":
    main()
