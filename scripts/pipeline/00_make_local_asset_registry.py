from pathlib import Path
import json
import os
import shutil
from datetime import datetime

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
ASSET_ROOT = Path(os.environ.get("ISAACSIM_ASSET_ROOT", "/home/nepes/isaacsim_assets/Assets/Isaac/5.1"))
OUT = ROOT / "configs" / "scene" / "asset_registry.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

BLOCKED = [
    "/.thumbs/",
    "/materials/",
    "/Source/materials/",
    "/Textures/",
]


def valid_usd(p: Path) -> bool:
    s = str(p)
    return (
        p.is_file()
        and p.suffix.lower() in [".usd", ".usda", ".usdc"]
        and not any(b in s for b in BLOCKED)
    )


def find_by_name(names):
    hits = []
    for name in names:
        hits += list(ASSET_ROOT.rglob(name))
    hits = [p for p in hits if valid_usd(p)]
    hits = sorted(set(hits), key=lambda p: (len(str(p)), str(p)))
    return str(hits[0]) if hits else ""


def find_candidates(names, limit=20):
    hits = []
    for name in names:
        hits += list(ASSET_ROOT.rglob(name))
    hits = [p for p in hits if valid_usd(p)]
    hits = sorted(set(hits), key=lambda p: str(p))
    return [str(p) for p in hits[:limit]]


# 환경 후보: 실제 로컬 파일만 등록
env_candidates = []

preferred_env_patterns = [
    "full_warehouse.usd",
    "warehouse_multiple_shelves.usd",
    "warehouse.usd",
    "warehouse_with_forklifts.usd",
    "small_warehouse_digital_twin.usd",
    "large_empty_warehouse.usd",
    "large_empty_warehouse_02.usd",
]

for p in find_candidates(preferred_env_patterns, limit=50):
    s = str(p)
    if "/Modular_Warehouse/Props/" in s:
        continue
    env_candidates.append({
        "name": Path(p).stem,
        "path": p
    })

# 중복 제거
dedup = {}
for e in env_candidates:
    dedup[e["path"]] = e
env_candidates = list(dedup.values())

# 핵심 실제 에셋 자동 선택
extinguisher = find_by_name([
    "SM_FireExtinguisher_02.usd",
    "*FireExtinguisher*.usd",
    "*Extinguisher*.usd",
    "*extinguisher*.usd",
])

tote_box = find_by_name([
    "SM_CardBoxA_01.usd",
    "*Tote*Box*.usd",
    "*Tote*.usd",
    "*CardBox*.usd",
    "*Box*.usd",
])

conveyor = find_by_name([
    "ConveyorBelt_A01.usd",
    "ConveyorBelt_A01_PR_NVD_01.usd",
    "*ConveyorBelt_A01*.usd",
    "*Conveyor*.usd",
])

robotis = ROOT / "external/robotis_lab/source/robotis_lab/data/robots/FFW/FFW_BG2.usd"

# 기존 registry 백업
if OUT.exists():
    backup = OUT.with_suffix(f".json.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(OUT, backup)
    print("[BACKUP]", backup)

registry = {
    "project": "mobile_humanoid_factory_safety_vla",
    "version": "0.8-local-asset-registry",
    "asset_root": str(ASSET_ROOT),

    "output": {
        "master_stage": "outputs/master_safety_factory_scene.usda",
        "viewport_frames": "outputs/viewport_master_safety_real",
        "vla_output": "outputs/master_safety_vla",
        "video_output": "outputs/videos/master_safety_vla_demo.mp4",
        "cosmos_input": "cosmos/input/master_safety_transfer25",
        "cosmos_output": "cosmos/results/master_safety_transfer25"
    },

    "environment_candidates": env_candidates,

    "robots": {
        "robotis_ai_worker": {
            "path": str(robotis),
            "prim_path": "/World/Robots/AI_Worker",
            "position": [-1.95, -0.55, 0.86],
            "rotation": [0, 0, -8],
            "scale": [0.45, 0.45, 0.45],
            "semantic": "ai_worker",
            "enabled": True
        },
        "jetbot_reference": {
            "path": "",
            "prim_path": "/World/Robots/JetbotReference",
            "position": [-2.8, 0.8, 0.15],
            "rotation": [0, 0, 0],
            "scale": [1, 1, 1],
            "semantic": "mobile_robot_reference",
            "enabled": False
        }
    },

    "simready_assets": {
        "extinguisher": {
            "path": extinguisher,
            "prim_path": "/World/Safety/ExtinguisherReal",
            "position": [-0.82, -1.02, 0.55],
            "rotation": [0, 0, 0],
            "scale": [1.0, 1.0, 1.0],
            "semantic": "extinguisher"
        },
        "tote_box": {
            "path": tote_box,
            "prim_path": "/World/Props/Totes/ToteBoxReal_01",
            "position": [0.25, -0.85, 0.88],
            "rotation": [0, 0, 0],
            "scale": [1.0, 1.0, 1.0],
            "semantic": "box"
        },
        "conveyor": {
            "path": conveyor,
            "prim_path": "/World/Process_Line/ConveyorReal",
            "position": [-0.15, -0.55, 0.76],
            "rotation": [0, 0, 0],
            "scale": [1.0, 1.0, 1.0],
            "semantic": "conveyor"
        }
    },

    "hazard": {
        "fire_spark_position": [0.03, -0.55, 1.03],
        "semantic": "fire_spark"
    },

    "camera": {
        "preset": "wide",
        "width": 1280,
        "height": 720,
        "frames": 10
    },

    "cosmos": {
        "model": "edge/distilled",
        "guidance": 3,
        "num_steps": 4,
        "fps": 3,
        "prompt": "A photorealistic high-tech industrial factory and warehouse safety scene. A mobile humanoid robot monitors a process line. A fire or spark hazard appears near industrial equipment. A realistic fire extinguisher, conveyor belt, cardboard box, racks, pallets, forklifts, and safety equipment are visible. Realistic PBR materials, cinematic industrial lighting, clean factory floor, no extra people, no text overlay."
    }
}

OUT.write_text(json.dumps(registry, indent=2))

print("[DONE]", OUT)
print(json.dumps({
    "asset_root": str(ASSET_ROOT),
    "environment_candidates": env_candidates[:10],
    "extinguisher": extinguisher,
    "tote_box": tote_box,
    "conveyor": conveyor,
    "robotis": str(robotis),
    "robotis_exists": robotis.exists()
}, indent=2))
