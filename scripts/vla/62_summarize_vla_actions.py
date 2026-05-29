from pathlib import Path
import json
import csv
from collections import Counter

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
ACTION_DIR = ROOT / "outputs" / "vla" / "actions"
OUT_CSV = ROOT / "outputs" / "vla" / "vla_action_summary.csv"
OUT_JSON = ROOT / "outputs" / "vla" / "vla_action_summary.json"

def main():
    files = sorted(ACTION_DIR.glob("vla_action_*.json"))

    if not files:
        raise FileNotFoundError(f"No action files found: {ACTION_DIR}")

    rows = []
    counter = Counter()
    source_counter = Counter()

    for path in files:
        data = json.loads(path.read_text())
        action = data["action"]
        scene = data["scene"]

        action_type = action["action_type"]
        counter[action_type] += 1
        source_counter[data.get("source_type", "unknown")] += 1

        rows.append({
            "frame": data["frame"],
            "source_type": data.get("source_type"),
            "nearest_target": scene.get("nearest_target"),
            "nearest_direction": scene.get("nearest_direction"),
            "has_box": scene.get("has_box"),
            "has_rack": scene.get("has_rack"),
            "has_pallet": scene.get("has_pallet"),
            "has_forklift": scene.get("has_forklift"),
            "has_barrel": scene.get("has_barrel"),
            "action_type": action_type,
            "linear_x": action["base_cmd"]["linear_x"],
            "angular_z": action["base_cmd"]["angular_z"],
            "head_yaw": action["head_cmd"]["yaw"],
            "head_pitch": action["head_cmd"]["pitch"],
            "right_arm_pose": action["arm_cmd"]["right_arm_pose"],
            "reason": action["reason"],
        })

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total_actions": len(rows),
        "action_counts": dict(counter),
        "source_counts": dict(source_counter),
        "csv": str(OUT_CSV),
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2))

    print("[DONE] CSV:", OUT_CSV)
    print("[DONE] JSON:", OUT_JSON)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
