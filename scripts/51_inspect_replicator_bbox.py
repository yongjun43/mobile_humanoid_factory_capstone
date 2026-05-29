from pathlib import Path
import json
import numpy as np

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
DATA = ROOT / "datasets" / "robotis_replicator"

def main():
    npy_files = sorted(DATA.glob("bounding_box_2d_tight_*.npy"))
    if not npy_files:
        raise FileNotFoundError("No bounding_box_2d_tight_*.npy files found")

    for f in npy_files[:5]:
        arr = np.load(f, allow_pickle=True)
        print("\n[FILE]", f.name)
        print("shape:", arr.shape)
        print("dtype:", arr.dtype)
        print("repr:", repr(arr[:10]))

        stem = f.stem.replace("bounding_box_2d_tight_", "")
        labels = DATA / f"bounding_box_2d_tight_labels_{stem}.json"
        prims = DATA / f"bounding_box_2d_tight_prim_paths_{stem}.json"

        if labels.exists():
            print("[LABELS]", labels.name)
            print(json.dumps(json.loads(labels.read_text()), indent=2)[:1000])

        if prims.exists():
            print("[PRIMS]", prims.name)
            print(json.dumps(json.loads(prims.read_text()), indent=2)[:1000])

if __name__ == "__main__":
    main()
