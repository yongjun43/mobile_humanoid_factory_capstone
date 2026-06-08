#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

ISAACSIM_PATH=/home/nepes/isaac_ws/IsaacSim/_build/linux-aarch64/release
ISAACSIM_PYTHON_EXE=$ISAACSIM_PATH/python.sh

if [ ! -x "$ISAACSIM_PYTHON_EXE" ]; then
  echo "[ERROR] Isaac Sim python.sh not found: $ISAACSIM_PYTHON_EXE"
  exit 1
fi

pkill -f 102_fire_response_integrated.py || true
pkill -f isaac-sim.sh || true

OUT_DIR=/home/nepes/mobile_humanoid_factory_capstone/outputs/videos/fire_response_lidar_replan_120f
LOG=outputs/logs/fire_response_lidar_replan_120f.log

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR" outputs/logs

env -u PYTHONPATH \
    -u PYTHONHOME \
    -u VIRTUAL_ENV \
    -u CONDA_PREFIX \
    -u CONDA_DEFAULT_ENV \
    -u CUDA_VISIBLE_DEVICES \
    PYTHONUNBUFFERED=1 \
    "$ISAACSIM_PYTHON_EXE" \
    scripts/102_fire_response_integrated.py \
    --stage /home/nepes/mobile_humanoid_factory_capstone/outputs/master_safety_factory_scene_firespark_lidar.usda \
    --camera-path /World/Camera \
    --out-dir "$OUT_DIR" \
    --width 960 \
    --height 540 \
    --frames 120 \
    --fps 30 \
    --enable-lidar-replan \
    2>&1 | tee "$LOG"
