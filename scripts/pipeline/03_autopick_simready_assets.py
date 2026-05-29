from pathlib import Path
import json
import os
import shutil
from datetime import datetime

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
ASSET_ROOT = Path(os.environ.get("ISAACSIM_ASSET_ROOT", "/home/nepes/isaacsim_assets/Assets/Isaac/5.1"))
REG = ROOT / "configs" / "scene" / "asset_registry.json"

BLOCKED_PARTS = [
    "/.thumbs/",
    "/materials/",
    "/Source/materials/",
]


def valid_usd(p: Path) -> bool:
    s = str(p)
    if not p.is_file():
        return False
    if p.suffix.lower() not in [".usd", ".usda", ".usdc"]:
        return False
    if any(b in s for b in BLOCKED_PARTS):
        return False
    return True


def find_usds():
    return [p for p in ASSET_ROOT.rglob("*") if valid_usd(p)]


def score_path(path: Path, positive, negative=None):
    negative = negative or []
    s = str(path).lower()
    name = path.name.lower()

    score = 0

    for weight, kw in positive:
        if kw.lower() in name:
            score += weight * 3
        elif kw.lower() in s:
            score += weight

    for weight, kw in negative:
        if kw.lower() in name:
            score -= weight * 3
        elif kw.lower() in s:
            score -= weight

    # SimReady / Props 쪽 우선
    if "simready" in s:
        score += 20
    if "/props/" in s.lower():
        score += 10
    if "/source/" in s.lower():
        score -= 3

    return score


def pick(candidates, positive, negative=None):
    scored = []
    for p in candidates:
        sc = score_path(p, positive, negative)
        if sc > 0:
            scored.append((sc, p))

    scored.sort(key=lambda x: (-x[0], len(str(x[1])), str(x[1])))

    return scored[:10]


def main():
    if not REG.exists():
        raise FileNotFoundError(REG)

    if not ASSET_ROOT.exists():
        raise FileNotFoundError(f"ASSET_ROOT not found: {ASSET_ROOT}")

    backup = REG.with_suffix(f".json.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(REG, backup)

    reg = json.loads(REG.read_text())

    candidates = find_usds()

    picks = {}

    # 1. Fire extinguisher
    extinguisher_hits = pick(
        candidates,
        positive=[
            (100, "SM_FireExtinguisher_02"),
            (90, "FireExtinguisher"),
            (80, "Extinguisher"),
            (50, "fire"),
        ],
        negative=[
            (50, "thumbnail"),
            (30, "material"),
            (20, "label"),
        ],
    )

    # 2. Tote / box
    box_hits = pick(
        candidates,
        positive=[
            (100, "Tote_Box"),
            (95, "ToteBox"),
            (90, "Tote"),
            (85, "SM_CardBoxA_01"),
            (75, "CardBox"),
            (60, "Box"),
            (40, "Container"),
        ],
        negative=[
            (80, "Extinguisher"),
            (60, "warehouse"),
            (30, "material"),
        ],
    )

    # 3. Conveyor
    conveyor_hits = pick(
        candidates,
        positive=[
            (100, "ConveyorBelt_A01"),
            (95, "Conveyor_Belt"),
            (90, "ConveyorBelt"),
            (80, "Conveyor"),
            (60, "Belt"),
        ],
        negative=[
            (80, "material"),
            (60, "texture"),
            (40, "thumbnail"),
        ],
    )

    if extinguisher_hits:
        picks["extinguisher"] = str(extinguisher_hits[0][1])

    if box_hits:
        picks["tote_box"] = str(box_hits[0][1])

    if conveyor_hits:
        picks["conveyor"] = str(conveyor_hits[0][1])

    print("[ASSET_ROOT]", ASSET_ROOT)
    print("[BACKUP]", backup)

    print("\n[TOP extinguisher]")
    for sc, p in extinguisher_hits[:5]:
        print(sc, p)

    print("\n[TOP tote_box / box]")
    for sc, p in box_hits[:5]:
        print(sc, p)

    print("\n[TOP conveyor]")
    for sc, p in conveyor_hits[:5]:
        print(sc, p)

    # Patch registry
    sim = reg.setdefault("simready_assets", {})

    defaults = {
        "extinguisher": {
            "prim_path": "/World/Safety/ExtinguisherReal",
            "position": [-0.82, -1.02, 0.55],
            "rotation": [0, 0, 0],
            "scale": [1.0, 1.0, 1.0],
            "semantic": "extinguisher",
        },
        "tote_box": {
            "prim_path": "/World/Props/Totes/ToteBoxReal_01",
            "position": [0.25, -0.85, 0.88],
            "rotation": [0, 0, 0],
            "scale": [1.0, 1.0, 1.0],
            "semantic": "box",
        },
        "conveyor": {
            "prim_path": "/World/Process_Line/ConveyorReal",
            "position": [-0.15, -0.55, 0.76],
            "rotation": [0, 0, 0],
            "scale": [1.0, 1.0, 1.0],
            "semantic": "conveyor",
        },
    }

    for name, path in picks.items():
        spec = sim.setdefault(name, {})
        spec.update(defaults[name])
        spec["path"] = path

    # Disable jetbot_reference completely
    robots = reg.setdefault("robots", {})
    if "jetbot_reference" in robots:
        robots["jetbot_reference"]["enabled"] = False
        robots["jetbot_reference"]["path"] = ""

    REG.write_text(json.dumps(reg, indent=2))

    print("\n[DONE] registry patched:", REG)
    print("[PICKS]")
    print(json.dumps(picks, indent=2))

    missing = [k for k in ["extinguisher", "tote_box", "conveyor"] if k not in picks]
    if missing:
        print("[WARN] missing picks:", missing)


if __name__ == "__main__":
    main()
