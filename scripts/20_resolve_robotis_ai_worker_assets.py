import json
from pathlib import Path

PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
EXTERNAL_DIR = PROJECT_ROOT / "external"
OUT_JSON = PROJECT_ROOT / "assets" / "robotis_ai_worker_assets.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def find_files(root: Path, suffixes):
    if not root.exists():
        return []
    out = []
    for p in root.rglob("*"):
        if p.is_file() and any(str(p).lower().endswith(s) for s in suffixes):
            out.append(p)
    return sorted(out)


def score_path(path: Path):
    s = str(path).lower()
    score = 0

    # Strongly prefer actual robot USDs.
    if "/data/robots/ffw/" in s:
        score += 100
    if "ffw_bg2.usd" in s:
        score += 80
    if "ffw_bg2_without_mimic.usd" in s:
        score += 60
    if "ffw_sg2.usd" in s:
        score += 50

    # Prefer FFW / AI Worker robot-related files.
    for key in ["ffw", "ai_worker", "worker", "robot"]:
        if key in s:
            score += 10

    # USD is preferred for Isaac Sim reference.
    for key in [".usd", ".usda", ".usdc"]:
        if s.endswith(key):
            score += 5

    # Penalize object assets and tables.
    if "/data/object/" in s:
        score -= 100
    for bad in ["table", "basket", "bottle", "ring", "brush", "scissors", "pliers", "screw_driver", "tube", "omy", "omx", "hand"]:
        if bad in s:
            score -= 40

    return score


def main():
    usd_files = find_files(EXTERNAL_DIR / "robotis_lab", [".usd", ".usda", ".usdc"])
    urdf_files = find_files(EXTERNAL_DIR / "ai_worker", [".urdf", ".urdf.xacro", ".xacro"])

    usd_ranked = sorted(usd_files, key=score_path, reverse=True)
    urdf_ranked = sorted(urdf_files, key=score_path, reverse=True)

    selected_usd = str(usd_ranked[0]) if usd_ranked else None
    selected_urdf = str(urdf_ranked[0]) if urdf_ranked else None

    data = {
        "selected_usd": selected_usd,
        "selected_urdf_or_xacro": selected_urdf,
        "usd_candidates": [str(p) for p in usd_ranked[:50]],
        "urdf_xacro_candidates": [str(p) for p in urdf_ranked[:50]],
    }

    print(json.dumps(data, indent=2))

    with open(OUT_JSON, "w") as f:
        json.dump(data, f, indent=2)

    print(f"[DONE] saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
