from pathlib import Path
import argparse
import json

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

from pxr import Usd, UsdGeom, Gf, Semantics
from isaacsim.core.utils.stage import add_reference_to_stage

ROOT = Path.home() / "mobile_humanoid_factory_capstone"


def ensure_xform(stage, path):
    if not stage.GetPrimAtPath(path).IsValid():
        UsdGeom.Xform.Define(stage, path)


def set_pose(stage, prim_path, position, rotation, scale):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return False
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*position))
    api.SetRotate(Gf.Vec3f(*rotation))
    api.SetScale(Gf.Vec3f(*scale))
    return True


def add_semantic(stage, prim_path, label):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return
    try:
        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)
        print(f"[SEMANTIC] {prim_path} -> {label}")
    except Exception as e:
        print(f"[WARN] semantic failed: {prim_path}: {e}")


def remove_prim(stage, prim_path):
    prim = stage.GetPrimAtPath(prim_path)
    if prim and prim.IsValid():
        stage.RemovePrim(prim_path)
        print("[REMOVE]", prim_path)


def reference_asset(stage, name, spec):
    asset_path = spec.get("path", "")
    prim_path = spec.get("prim_path", "")

    if not asset_path or not prim_path:
        print(f"[SKIP] {name}: empty path or prim_path")
        return False

    parent = str(Path(prim_path).parent).replace("\\", "/")
    ensure_xform(stage, parent)

    try:
        print(f"[REFERENCE] {name}: {asset_path} -> {prim_path}")
        add_reference_to_stage(asset_path, prim_path)
        set_pose(
            stage,
            prim_path,
            spec.get("position", [0, 0, 0]),
            spec.get("rotation", [0, 0, 0]),
            spec.get("scale", [1, 1, 1])
        )
        if spec.get("semantic"):
            add_semantic(stage, prim_path, spec["semantic"])
        return True
    except Exception as e:
        print(f"[FAIL] {name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="configs/scene/safety_real_asset_manifest.json")
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text())

    base_stage = ROOT / manifest["base_stage"]
    out_stage = ROOT / manifest["output_stage"]

    if not base_stage.exists():
        raise FileNotFoundError(f"Base stage not found: {base_stage}")

    stage = Usd.Stage.Open(str(base_stage))
    if stage is None:
        raise RuntimeError(f"Failed to open stage: {base_stage}")

    applied = []

    for name, spec in manifest.get("real_assets", {}).items():
        if reference_asset(stage, name, spec):
            applied.append(name)

    if applied:
        for path in manifest.get("delete_proxy_prims_if_real_asset_applied", []):
            remove_prim(stage, path)

    out_stage.parent.mkdir(parents=True, exist_ok=True)
    stage.Export(str(out_stage))

    print("[DONE] base:", base_stage)
    print("[DONE] output:", out_stage)
    print("[DONE] applied:", applied)

    simulation_app.close()


if __name__ == "__main__":
    main()
