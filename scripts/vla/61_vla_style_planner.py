from pathlib import Path
import json

ROOT = Path.home() / "mobile_humanoid_factory_capstone"

STATE_DIR = ROOT / "outputs" / "vla" / "scene_states"
OUT_DIR = ROOT / "outputs" / "vla" / "actions"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def angular_from_direction(direction):
    if direction == "front_left":
        return 0.25
    if direction == "front_right":
        return -0.25
    return 0.0


def select_action(state):
    scene = state["scene"]

    if scene.get("has_forklift"):
        direction = scene.get("nearest_direction") or "front_center"
        return {
            "action_type": "slow_down_and_avoid_forklift",
            "base_cmd": {
                "linear_x": 0.03,
                "angular_z": -angular_from_direction(direction)
            },
            "head_cmd": {
                "yaw": angular_from_direction(direction),
                "pitch": 0.05
            },
            "arm_cmd": {
                "right_arm_pose": "neutral",
                "left_arm_pose": "neutral"
            },
            "reason": "Forklift detected. Slow down and avoid obstacle area."
        }

    if scene.get("has_box"):
        direction = scene.get("nearest_direction") or "front_center"
        return {
            "action_type": "inspect_box",
            "base_cmd": {
                "linear_x": 0.06,
                "angular_z": angular_from_direction(direction)
            },
            "head_cmd": {
                "yaw": angular_from_direction(direction),
                "pitch": 0.10
            },
            "arm_cmd": {
                "right_arm_pose": "inspection",
                "left_arm_pose": "neutral"
            },
            "reason": "Box detected. Approach slowly and perform inspection pose."
        }

    if scene.get("has_pallet"):
        return {
            "action_type": "approach_pallet_area",
            "base_cmd": {
                "linear_x": 0.10,
                "angular_z": 0.0
            },
            "head_cmd": {
                "yaw": 0.0,
                "pitch": 0.05
            },
            "arm_cmd": {
                "right_arm_pose": "neutral",
                "left_arm_pose": "neutral"
            },
            "reason": "Pallet detected. Continue approach for logistics inspection."
        }

    if scene.get("has_barrel"):
        direction = scene.get("nearest_direction") or "front_center"
        return {
            "action_type": "avoid_barrel",
            "base_cmd": {
                "linear_x": 0.05,
                "angular_z": -angular_from_direction(direction)
            },
            "head_cmd": {
                "yaw": angular_from_direction(direction),
                "pitch": 0.00
            },
            "arm_cmd": {
                "right_arm_pose": "neutral",
                "left_arm_pose": "neutral"
            },
            "reason": "Barrel detected. Treat as obstacle and avoid."
        }

    return {
        "action_type": "continue_patrol",
        "base_cmd": {
            "linear_x": 0.18,
            "angular_z": 0.0
        },
        "head_cmd": {
            "yaw": 0.0,
            "pitch": 0.0
        },
        "arm_cmd": {
            "right_arm_pose": "neutral",
            "left_arm_pose": "neutral"
        },
        "reason": "No high-priority object detected."
    }


def main():
    files = sorted(STATE_DIR.glob("scene_state_*.json"))

    if not files:
        raise FileNotFoundError(f"No scene state files found: {STATE_DIR}")

    for p in OUT_DIR.glob("vla_action_*.json"):
        p.unlink()

    for path in files:
        state = json.loads(path.read_text())
        action = select_action(state)

        out = OUT_DIR / path.name.replace("scene_state", "vla_action")
        out.write_text(json.dumps({
            "frame": state["frame"],
            "source_type": state.get("source_type"),
            "instruction": state["instruction"],
            "scene": state["scene"],
            "detections": state["detections"],
            "action": action
        }, indent=2))

    print(f"[DONE] VLA-style actions saved: {OUT_DIR}")
    print(f"[DONE] count: {len(files)}")


if __name__ == "__main__":
    main()
