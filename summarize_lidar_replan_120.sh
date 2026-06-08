#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

LOG=${1:-outputs/logs/fire_response_lidar_replan_120f.log}
SUMMARY=${2:-outputs/logs/fire_response_lidar_replan_120f_summary.log}
FRAME_DIR=${3:-outputs/videos/fire_response_lidar_replan_120f}

if [ ! -f "$LOG" ]; then
  echo "[ERROR] Log not found: $LOG"
  exit 1
fi

mkdir -p "$(dirname "$SUMMARY")"

grep -E "\[LIDAR_NAV\]|\[REPLAN_SUMMARY\]|\[NAV_DEBUG\]|\[GRID_CLEAR_CORRIDOR\]|Phase aisle|Safe waypoint route found|Safe waypoint .*unreachable|\[PHASE\]|MISSION SUMMARY|MISSION COMPLETE|State:|Fire Suppressed|Traceback|Error|ModuleNotFoundError" \
  "$LOG" | tail -200 > "$SUMMARY" || true

echo "[SUMMARY] $SUMMARY"
cat "$SUMMARY"

echo
echo "[FRAME_COUNT]"
find "$FRAME_DIR" -type f \( -name "*.png" -o -name "*.jpg" \) 2>/dev/null | wc -l
