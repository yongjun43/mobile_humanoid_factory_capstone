from pathlib import Path
import json

PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
IN_JSON = PROJECT_ROOT / "outputs" / "logs" / "robotis_joint_tree.json"
OUT_JSON = PROJECT_ROOT / "outputs" / "logs" / "robotis_joint_groups.json"

KEYWORDS = {
    "head": ["head", "neck", "camera"],
    "left_arm": ["left_arm", "arm_l", "l_arm", "shoulder_l", "elbow_l", "wrist_l"],
    "right_arm": ["right_arm", "arm_r", "r_arm", "shoulder_r", "elbow_r", "wrist_r"],
    "gripper": ["gripper", "finger", "hand"],
    "wheel": ["wheel", "caster", "drive"],
    "torso": ["torso", "waist", "body"],
}


def classify(path: str):
    s = path.lower()
    groups = []

    for group, keys in KEYWORDS.items():
        if any(k in s for k in keys):
            groups.append(group)

    return groups or ["other"]


def main():
    data = json.loads(IN_JSON.read_text())

    grouped = {
        "articulation_roots": data.get("articulation_roots", []),
        "groups": {k: [] for k in list(KEYWORDS.keys()) + ["other"]},
    }

    for j in data["joints"]:
        groups = classify(j["path"])
        for g in groups:
            grouped["groups"][g].append(j)

    OUT_JSON.write_text(json.dumps(grouped, indent=2))

    for group, items in grouped["groups"].items():
        print(f"\n[{group}] count={len(items)}")
        for item in items[:50]:
            print(" ", item["path"], item["type"])

    print("\n[DONE] saved:", OUT_JSON)


if __name__ == "__main__":
    main()
