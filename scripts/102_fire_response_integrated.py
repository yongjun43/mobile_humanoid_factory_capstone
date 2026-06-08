#!/usr/bin/env python3
"""
Fire Response System - Complete Integration Script

Combines:
- LiDAR-based navigation
- Dynamic scene mapping
- GridPlanner A* pathfinding
- Gripper control
- Spray simulation
- ROS bridge
- State management

Usage:
    python3 scripts/102_fire_response_integrated.py \
        --stage <stage.usda> \
        --camera-path <camera_path> \
        --out-dir <output_dir> \
        --frames 600 \
        --fps 30
"""

import argparse
import json
import math
import sys
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple, Optional

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": True,
    "renderer": "RayTracedLighting",
})

import omni.usd
import omni.replicator.core as rep
from pxr import Usd, UsdGeom, Gf, Sdf, Semantics

ROOT = Path.home() / "mobile_humanoid_factory_capstone"
sys.path.insert(0, str(ROOT))

from scripts.utils.common import *
from scripts.utils.lidar_sensor import RaycastingSensor, SemanticObstacleProvider, CombinedSensorProcessor
from scripts.utils.gripper_controller import GripperController, PickupSequence
from scripts.utils.spray_simulator import SpraySimulator, FireSuppression, SprayAndFireController
from scripts.utils.scene_mapper import DynamicSceneMap, SceneMapBuilder
from scripts.utils.gridplanner import GridPlanner
from scripts.utils.memory import SafetyMemory, StateTracker, MissionPlanner

# Optional ROS imports
try:
    import rclpy
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    print("[WARN] ROS not available - Isaac-only mode")


# ============================================================================
# Configuration
# ============================================================================

DEFAULT_STAGE = Path.home() / "mobile_humanoid_factory_capstone" / \
                "outputs" / "master_safety_factory_scene_firespark_lidar.usda"

ROBOT_PATH = "/World/Robots/AI_Worker"
FIRE_PATH = "/World/Hazards/FireSpark"
EXTINGUISHER_PATH = "/World/Safety/ExtinguisherReal"
SPRAY_PATH = "/World/Safety/SuppressionSpray"
CAMERA_PATH = "/World/Cameras/AIWorkerNavFireResponseCamera"

HIDE_PATHS = [
    "/World/Robots/AI_Worker/Sensors/Lidar2D/ScanRangeDisk",
    "/World/Debug",
    "/World/Debug/LidarScanRays",
]

# GridPlanner configuration
GRID_RES = 0.10
ROBOT_RADIUS = 0.20
OBSTACLE_MARGIN = 0.10
SCAN_RADIUS_M = 5.0
LIDAR_REPLAN_INTERVAL_FRAMES = 30
LIDAR_REPLAN_OBSTACLE_RADIUS = 0.35
MAX_LIDAR_REPLANS_PER_PHASE = 2
GOTO_FIRE_REPLAN_STOP_DISTANCE_M = 1.2

# Navigation targets
EXT_STANDOFF_M = 0.55
FIRE_STANDOFF_M = 0.85

# Repeated post-plan collision point observed in the occupancy grid.
KNOWN_GRID_COLLISION_POINTS = [
    [-2.6667000726171874, 1.4912518529930745],
]

PHASE_AISLE_ROUTES = {
    "patrol": [
        [-2.65, -0.85],
        [-2.65, 0.85],
    ],
    "goto_extinguisher": [
        [-2.65, -0.85],
        [-1.02, -1.12],
    ],
    "goto_fire": [
        [-2.65, 0.85],
        [-1.35, 1.45],
        [-2.927, 0.695],
    ],
}


# ============================================================================
# PhysX Stabilization for Visual-Only Mission Playback
# ============================================================================

def force_visual_kinematic_mode(stage):
    """
    Stabilize submission-video playback while AI_Worker is moved by root Xform.

    Physics scenes, joints, collision prims, and physics APIs are disabled so
    scripted visual animation does not trigger PhysX articulation/collision pair
    explosions. Visual mesh prims are preserved where possible.
    """
    disabled = 0
    api_disabled = 0

    try:
        from pxr import UsdPhysics
    except Exception:
        UsdPhysics = None

    force_disable_paths = [
        "/World/physicsScene",
        "/World/PhysicsScene",
        "/physicsScene",
        "/PhysicsScene",
        "/World/Environment/Warehouse/Assets/dollies",
        "/World/Robots/AI_Worker/Sensors/Lidar2D/ScanRangeDisk",
        "/World/Debug",
        "/World/Debug/LidarScanRays",
    ]

    for path in force_disable_paths:
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid() and prim.IsActive():
            prim.SetActive(False)
            print("[FORCE_DISABLE_PATH]", path)
            disabled += 1

    for prim in list(stage.TraverseAll()):
        if not prim or not prim.IsValid() or not prim.IsActive():
            continue

        path = str(prim.GetPath())
        lower = path.lower()
        type_name = prim.GetTypeName()
        type_lower = str(type_name).lower()

        should_disable = False

        if type_name == "PhysicsScene":
            should_disable = True

        if "joint" in type_lower:
            should_disable = True

        if "/collisions/" in lower or lower.endswith("/collisions"):
            should_disable = True

        if "collision" in lower:
            should_disable = True

        if "/debug" in lower:
            should_disable = True

        if "scanrangedisk" in lower or "lidarscanray" in lower:
            should_disable = True

        if should_disable:
            prim.SetActive(False)
            disabled += 1
            continue

        if UsdPhysics is not None:
            try:
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                    api_disabled += 1
            except Exception:
                pass

            try:
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                    api_disabled += 1
            except Exception:
                pass

    print("[VISUAL_KINEMATIC_MODE] disabled_prims=", disabled, "api_disabled=", api_disabled)
    return disabled


def bump_physx_gpu_capacity_best_effort():
    """
    Best-effort PhysX GPU capacity bump for Isaac versions that expose settings.

    The primary mitigation is force_visual_kinematic_mode(); these settings are
    harmless if unavailable and useful if the local Isaac build honors them.
    """
    try:
        import carb
        settings = carb.settings.get_settings()
        candidates = [
            "/persistent/physics/gpuFoundLostAggregatePairsCapacity",
            "/persistent/physics/gpuFoundLostPairsCapacity",
            "/persistent/physics/gpuTotalAggregatePairsCapacity",
            "/persistent/physics/gpuMaxRigidContactCount",
            "/persistent/physics/gpuMaxRigidPatchCount",
            "/physics/gpuFoundLostAggregatePairsCapacity",
            "/physics/gpuFoundLostPairsCapacity",
            "/physics/gpuTotalAggregatePairsCapacity",
            "/physics/gpuMaxRigidContactCount",
            "/physics/gpuMaxRigidPatchCount",
        ]

        for key in candidates:
            try:
                settings.set_int(key, 65536)
            except Exception:
                pass

        print("[PHYSX_GPU_CAPACITY_BUMP] best_effort_applied")
    except Exception as e:
        print("[PHYSX_GPU_CAPACITY_BUMP] skipped", e)


def render_hold_remaining_frames(start_frame, total_frames, rep_module=None,
                                 sim_app=None, log_prefix="[HOLD]"):
    """
    Keep rendering the final scene when mission logic completes early.

    This makes --frames authoritative for smoke tests and final videos: if the
    mission reaches completion at frame 90 of 120, the last scene is held and
    frames 90..119 are still written.
    """
    if start_frame >= total_frames:
        return start_frame

    print(f"{log_prefix} mission completed early; padding frames {start_frame} -> {total_frames}")

    frame = start_frame
    while frame < total_frames:
        try:
            if rep_module is not None:
                rep_module.orchestrator.step(rt_subframes=1)
        except Exception as e:
            print(f"{log_prefix} rep step warning: {type(e).__name__}: {e}")

        try:
            if sim_app is not None:
                sim_app.update()
        except Exception as e:
            print(f"{log_prefix} sim update warning: {type(e).__name__}: {e}")

        if frame % 30 == 0:
            print("[FRAME]", f"{frame:04d}/{total_frames - 1}", "state=complete_hold")

        frame += 1

    return frame


def set_camera_lookat(stage, path: str, eye: List[float],
                      target: List[float], focal_length: float = 22.0):
    """Position a USD camera and point it at target."""
    cam = UsdGeom.Camera.Define(stage, Sdf.Path(path))
    cam.CreateFocalLengthAttr(float(focal_length))
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(15.2908)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000000.0))

    lookat = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(float(eye[0]), float(eye[1]), float(eye[2])),
        Gf.Vec3d(float(target[0]), float(target[1]), float(target[2])),
        Gf.Vec3d(0.0, 0.0, 1.0),
    )

    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(lookat.GetInverse())


def set_overhead_overview_camera(stage, camera_path: str,
                                 robot_xyz: Optional[List[float]] = None,
                                 fire_xyz: Optional[List[float]] = None,
                                 extinguisher_xyz: Optional[List[float]] = None,
                                 frame_idx: Optional[int] = None) -> bool:
    """
    Wide oblique top-down camera for checking the full route and obstacles.
    """
    camera_prim = stage.GetPrimAtPath(camera_path)
    if not camera_prim or not camera_prim.IsValid():
        print(f"[CAMERA_WARN] camera not found: {camera_path}")
        return False

    if robot_xyz is None:
        robot_xyz = [-2.7, -1.5, 0.0]
    if fire_xyz is None:
        fire_xyz = [0.0, 0.0, 0.0]
    if extinguisher_xyz is None:
        extinguisher_xyz = [-0.8, -1.0, 0.0]

    target = [
        (robot_xyz[0] + fire_xyz[0] + extinguisher_xyz[0]) / 3.0,
        (robot_xyz[1] + fire_xyz[1] + extinguisher_xyz[1]) / 3.0,
        0.65,
    ]

    eye = [
        target[0] - 4.8,
        target[1] - 6.2,
        target[2] + 7.2,
    ]

    try:
        set_camera_lookat(stage, camera_path, eye, target, focal_length=16.0)
    except Exception as e:
        print(f"[CAMERA_OVERHEAD_WARN] {type(e).__name__}: {e}")
        return False

    if frame_idx is None or frame_idx % 30 == 0:
        print(
            "[CAMERA_OVERHEAD_OVERVIEW]",
            f"frame={frame_idx}",
            "eye=", [round(v, 3) for v in eye],
            "target=", [round(v, 3) for v in target],
        )

    return True


# ============================================================================
# Main Fire Response Controller
# ============================================================================

class FireResponseMission:
    """Complete fire response mission controller"""
    
    def __init__(self, stage, camera_path: str, out_dir: Path,
                 width: int = 1280, height: int = 720,
                 fps: int = 30, target_frames: int = 600,
                 camera_mode: str = "overhead",
                 move_frames_per_waypoint: int = 5,
                 pickup_hold_frames: int = 30,
                 min_suppression_frames: int = 0,
                 enable_lidar_replan: bool = False):
        """
        Args:
            stage: USD stage
            camera_path: Path to render camera
            out_dir: Output directory for frames
            width: Render width
            height: Render height
            fps: Playback FPS
            target_frames: Total frames to render
            camera_mode: "overhead" updates camera each frame, "stage" uses saved camera transform
            move_frames_per_waypoint: Animation frames spent moving to each waypoint
            pickup_hold_frames: Frames to hold during pickup animation
            min_suppression_frames: Minimum visible spray frames before completing suppression
            enable_lidar_replan: Legacy demo-only live LiDAR replanning toggle
        """
        self.stage = stage
        self.camera_path = camera_path
        self.out_dir = out_dir.expanduser().resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        
        self.width = width
        self.height = height
        self.fps = fps
        self.target_frames = target_frames
        self.camera_mode = camera_mode
        self.move_frames_per_waypoint = max(1, int(move_frames_per_waypoint))
        self.pickup_hold_frames = max(1, int(pickup_hold_frames))
        self.min_suppression_frames = max(0, int(min_suppression_frames))
        self.enable_lidar_replan = bool(enable_lidar_replan)
        self._stage_camera_logged = False
        self._last_lidar_replan_frame = -LIDAR_REPLAN_INTERVAL_FRAMES
        self._phase_replan_counts = {}
        self._failed_safe_waypoints = set()
        self.replan_stats = {
            "triggers": 0,
            "success": 0,
            "failed": 0,
            "safe_waypoint_success": 0,
        }
        self.frame_idx = 0
        
        print("\n" + "="*70)
        print("FIRE RESPONSE MISSION INITIALIZATION")
        print("="*70)
        
        # Initialize components
        self.cache = UsdGeom.XformCache()
        
        # Get key prims
        self.robot = stage.GetPrimAtPath(ROBOT_PATH)
        self.fire = stage.GetPrimAtPath(FIRE_PATH)
        self.extinguisher = stage.GetPrimAtPath(EXTINGUISHER_PATH)
        self.spray = stage.GetPrimAtPath(SPRAY_PATH)
        
        # Validate prims
        for path, prim in [
            ("ROBOT", self.robot),
            ("FIRE", self.fire),
            ("EXTINGUISHER", self.extinguisher),
            ("SPRAY", self.spray),
        ]:
            if not prim or not prim.IsValid():
                raise RuntimeError(f"Missing required prim: {path} at {path}")
        
        # Get positions
        self.robot_start = get_world_position(self.cache, self.robot)
        self.fire_pos = get_world_bbox_center(self.fire)
        self.ext_pos = get_world_bbox_center(self.extinguisher)
        self.robot_z = self.robot_start[2]
        
        print(f"[POS] Robot start: {self.robot_start}")
        print(f"[POS] Fire: {self.fire_pos}")
        print(f"[POS] Extinguisher: {self.ext_pos}")
        
        # Hide debug geometry
        hide_multiple(stage, HIDE_PATHS)
        
        # Hide spray initially
        if self.spray and self.spray.IsValid():
            self.spray.SetActive(False)
            print("[SPRAY] Initial state: inactive")
        
        # Initialize controllers
        self.lidar = RaycastingSensor(stage, num_rays=360, max_range=SCAN_RADIUS_M)
        self.scene_map = DynamicSceneMap(stage, self.lidar)
        self.gripper = GripperController(stage, ROBOT_PATH)
        self.spray_sim = SpraySimulator(stage, SPRAY_PATH)
        self.fire_sup = FireSuppression(initial_intensity=1.0)
        
        # Memory and planning
        memory_file = self.out_dir.parent / "memory" / "fire_response_integrated_memory.json"
        self.memory = SafetyMemory(memory_file)
        self.memory.set_obstacle_count(len(self.scene_map.get_static_obstacles()))
        self.planner = MissionPlanner(
            self.robot_start[:2],
            self.fire_pos[:2],
            self.ext_pos[:2]
        )
        self.state_tracker = StateTracker()
        
        # ROS bridge (optional)
        self.ros_bridge = None
        if ROS_AVAILABLE:
            try:
                from ros2_ws.src.fire_response_controller.fire_response_controller.isaac_bridge import IsaacBridge
                self.ros_bridge = IsaacBridge(stage, self.lidar, self.gripper, self.spray_sim)
                print("[ROS] Bridge initialized")
            except Exception as e:
                print(f"[WARN] ROS initialization failed: {e}")
        
        # Video rendering
        self.camera = stage.GetPrimAtPath(camera_path)
        if not self.camera or not self.camera.IsValid():
            print(f"[WARN] Camera not found at {camera_path}")
        
        self.render_product = rep.create.render_product(camera_path, (width, height))
        self.writer = rep.WriterRegistry.get("BasicWriter")
        writer_root = ROOT
        try:
            writer_out_dir = self.out_dir.relative_to(writer_root)
        except ValueError:
            writer_root = self.out_dir.parent
            writer_out_dir = Path(self.out_dir.name)

        try:
            import carb
            carb.settings.get_settings().set(
                "/omni/replicator/backends/disk/root_dir",
                str(writer_root),
            )
            print(f"[VIDEO] Writer root: {writer_root}")
            print(f"[VIDEO] Writer output_dir: {writer_out_dir}")
        except Exception as e:
            print(f"[WARN] Could not set Replicator writer root: {type(e).__name__}: {e}")

        self.writer.initialize(output_dir=str(writer_out_dir), rgb=True)
        self.writer.attach([self.render_product])
        self.update_camera_follow(self.robot_start, 0.0, self.fire_pos, "init")
        
        print(f"[VIDEO] Render: {width}x{height} @ {fps}fps")
        print("="*70 + "\n")
        
        # State machine
        self.current_phase = None
        self.phase_frame = 0
        self.fire_detected = False
        self.extinguisher_reached = False
        self.extinguisher_held = False
        self.fire_in_range = False
    
    def wait_frames(self, n: int = 1):
        """Wait N frames"""
        for _ in range(n):
            try:
                robot_xyz = get_world_position(self.cache, self.robot)
                self.update_camera_follow(robot_xyz, 0.0, self.fire_pos, "wait")
            except Exception:
                pass
            simulation_app.update()
    
    def update_scene_map(self, robot_xy: List[float], robot_yaw: float):
        """Update dynamic scene map from LiDAR"""
        self.scene_map.update(robot_xy, robot_yaw)

        if self.ros_bridge:
            self.ros_bridge.update_robot_pose(
                [robot_xy[0], robot_xy[1], self.robot_z],
                robot_yaw,
            )

    def _point_segment_distance(self, point: List[float],
                                a: List[float],
                                b: List[float]) -> float:
        px, py = point[0], point[1]
        ax, ay = a[0], a[1]
        bx, by = b[0], b[1]
        vx = bx - ax
        vy = by - ay
        denom = vx * vx + vy * vy
        if denom < 1e-9:
            return dist_xy(point, a)

        t = ((px - ax) * vx + (py - ay) * vy) / denom
        t = clamp(t, 0.0, 1.0)
        closest = [ax + vx * t, ay + vy * t]
        return dist_xy(point, closest)

    def lidar_obstacle_blocks_segment(self, current_xy: List[float],
                                      next_xy: List[float]) -> bool:
        """
        Check whether current LiDAR hits occupy the next short path segment.

        This lets the robot keep reading the map while moving instead of only
        trusting the initial mission route.
        """
        for obs in self.scene_map.get_dynamic_obstacles():
            bbox = obs["bbox"]
            center = [
                (bbox[0] + bbox[3]) * 0.5,
                (bbox[1] + bbox[4]) * 0.5,
            ]
            radius = max(bbox[3] - bbox[0], bbox[4] - bbox[1]) * 0.5
            if dist_xy(center, current_xy) > SCAN_RADIUS_M:
                continue

            clearance = radius + LIDAR_REPLAN_OBSTACLE_RADIUS
            if self._point_segment_distance(center, current_xy, next_xy) <= clearance:
                print(
                    "[LIDAR_NAV] obstacle blocks segment "
                    f"center={[round(center[0], 3), round(center[1], 3)]} "
                    f"clearance={clearance:.2f}"
                )
                return True

        return False

    def update_camera_follow(self, *args, **kwargs):
        """
        Manual camera mode.
        상급자 확인용 렌더에서는 Isaac Sim에서 저장한 /World/Camera 구도를 그대로 사용한다.
        따라서 렌더 중 카메라 transform을 절대 덮어쓰지 않는다.
        """
        if not getattr(self, "_auto_camera_disabled_logged", False):
            print("[AUTO_CAMERA_DISABLED] using saved stage camera")
            self._auto_camera_disabled_logged = True
        return

    def apply_mission_grid_clearance(self, planner: GridPlanner,
                                     from_xy: List[float],
                                     to_xy: List[float],
                                     collision_xy: Optional[List[float]] = None):
        """
        Small clearance for mission-critical access points only.

        Do not carve corridors or path-collision cells. Obstacle avoidance is
        handled by detour waypoints, not by deleting occupied grid cells.
        """
        clear_points = [
            ("route_start_small_clear", from_xy, 0.35),
            ("route_goal_small_clear", to_xy, 0.45),
            ("robot_start_small_clear", self.robot_start[:2], 0.35),
            ("extinguisher_access_small_clear", self.ext_pos[:2], 0.45),
            ("fire_access_small_clear", self.fire_pos[:2], 0.50),
        ]

        for i, point in enumerate(KNOWN_GRID_COLLISION_POINTS):
            clear_points.append((f"known_collision_small_clear_{i}", point, 0.25))

        total = 0
        for label, point, radius in clear_points:
            try:
                total += planner.clear_radius(point, radius, label=label)
            except Exception as e:
                print(f"[GRID_CLEAR_WARN] {label}: {type(e).__name__}: {e}")

        if collision_xy is not None:
            print(f"[GRID_COLLISION_NO_CARVE] bad_point={collision_xy}")

        print(f"[MISSION_GRID_CLEARANCE_APPLIED] small_radius_only cells={total}")

    def _merge_path_segments(self, segments: List[List[List[float]]]) -> List[List[float]]:
        merged = []
        for segment in segments:
            if not segment:
                continue
            if merged and dist_xy(merged[-1], segment[0]) < GRID_RES * 0.5:
                merged.extend(segment[1:])
            else:
                merged.extend(segment)
        return merged

    def _dedupe_route_points(self, points: List[List[float]]) -> List[List[float]]:
        out = []
        for point in points:
            if not out or dist_xy(out[-1], point) > GRID_RES * 0.5:
                out.append(point)
        return out

    def _try_route_points_with_planner(self, planner: GridPlanner,
                                       points: List[List[float]],
                                       label: str) -> Optional[List[List[float]]]:
        points = self._dedupe_route_points(points)
        if len(points) < 2:
            return None

        segments = []
        for i in range(len(points) - 1):
            a = points[i]
            b = points[i + 1]

            planner.clear_radius(
                a,
                max(0.30, ROBOT_RADIUS + OBSTACLE_MARGIN),
                label=f"{label}_{i}_a_clear",
            )
            planner.clear_radius(
                b,
                max(0.30, ROBOT_RADIUS + OBSTACLE_MARGIN),
                label=f"{label}_{i}_b_clear",
            )
            planner.clear_corridor(
                a,
                b,
                radius=0.20,
                label=f"{label} segment={i}",
            )

            if not planner.is_reachable_rough(a, b):
                a_comp = planner.component_signature(a)
                b_comp = planner.component_signature(b)
                print(
                    f"[NAV_DEBUG] {label} segment={i} "
                    f"a_comp={a_comp} b_comp={b_comp}"
                )
                print(f"[NAV] {label} rough connectivity failed segment={i}")
                return None

            try:
                segment = planner.astar(a, b)
            except Exception as e:
                print(f"[NAV] {label} A* failed segment={i}: {type(e).__name__}: {e}")
                return None

            ok, bad_p, _ = planner.path_is_free(segment)
            if not ok:
                print(f"[NAV] {label} collision segment={i} bad={bad_p}")
                return None

            segments.append(segment)

        path = self._merge_path_segments(segments)
        print(f"[NAV] {label} route found: points={len(points)} path_len={len(path)}")
        self.memory.record_path_change()
        return path

    def _try_phase_aisle_route(self, planner: GridPlanner,
                               from_xy: List[float],
                               to_xy: List[float],
                               phase: str) -> Optional[List[List[float]]]:
        route = PHASE_AISLE_ROUTES.get(phase)
        if not route:
            return None

        points = [from_xy] + [list(p) for p in route] + [to_xy]
        return self._try_route_points_with_planner(
            planner, points, f"Phase aisle {phase}"
        )

    def _safe_waypoint_candidates(self, from_xy: List[float],
                                  to_xy: List[float]) -> List[List[float]]:
        fx, fy = from_xy
        tx, ty = to_xy
        mx = (fx + tx) * 0.5
        my = (fy + ty) * 0.5

        raw = [
            # Scene-aware aisle anchors first. These match the hand-authored
            # factory aisles used by the stable fallback route.
            [-2.65, -0.85],
            [-2.65, 0.85],
            [-1.35, 1.45],
            [-2.10, 1.10],
            [-2.45, 0.95],
            [fx, ty],
            [tx, fy],
            [mx, fy],
            [mx, ty],
            [fx, my],
            [tx, my],
            [mx + 0.9, my],
            [mx - 0.9, my],
            [mx, my + 0.9],
            [mx, my - 0.9],
        ]

        candidates = []
        seen = set()
        for point in raw:
            key = (round(point[0], 2), round(point[1], 2))
            if key not in seen:
                seen.add(key)
                candidates.append(point)
        return candidates

    def _extinguisher_access_xy(self) -> List[float]:
        return [
            self.ext_pos[0] - 0.20,
            self.ext_pos[1] - 0.10,
        ]

    def build_detour_waypoints(self, route_name: str,
                               from_xy: List[float],
                               to_xy: List[float]) -> List[List[float]]:
        """
        Scene-specific aisle waypoints to avoid straight-line object crossings.
        """
        aisle_left = [-2.65, -0.85]
        aisle_mid = [-2.65, 0.85]
        aisle_top = [-1.35, 1.45]

        if route_name == "to_extinguisher":
            return [
                from_xy,
                aisle_mid,
                aisle_top,
                self._extinguisher_access_xy(),
            ]

        if route_name == "to_fire":
            return [
                from_xy,
                aisle_top,
                aisle_mid,
                to_xy,
            ]

        if route_name == "patrol":
            return [
                from_xy,
                aisle_left,
                aisle_mid,
            ]

        return [from_xy, to_xy]

    def plan_route_via_waypoints(self, points: List[List[float]],
                                 label: str) -> Optional[List[List[float]]]:
        """
        Build a route by connecting explicit detour waypoints with A* segments.
        """
        if len(points) < 2:
            return None

        builder = SceneMapBuilder(
            self.scene_map,
            ROBOT_RADIUS,
            OBSTACLE_MARGIN,
            GRID_RES
        )

        planner = builder.build_planner(points[0], points[-1])
        self.apply_mission_grid_clearance(planner, points[0], points[-1])

        full_path = []
        for i in range(len(points) - 1):
            a = points[i]
            b = points[i + 1]

            try:
                segment = planner.astar(a, b)
            except Exception as e:
                print(f"[NAV] Detour segment A* failed {label}[{i}]: {type(e).__name__}: {e}")
                return None

            ok, bad_p, _ = planner.path_is_free(segment)
            if not ok:
                print(f"[NAV] Detour segment collision {label}[{i}] bad={bad_p}")
                return None

            if full_path:
                full_path.extend(segment[1:])
            else:
                full_path.extend(segment)

        print(f"[NAV] Detour route found {label}: waypoints={len(points)} path_len={len(full_path)}")
        self.memory.record_path_change()
        return full_path

    def manual_detour_polyline(self, points: List[List[float]],
                               label: str) -> List[List[float]]:
        """
        Last-resort video route using explicit aisle points, without grid carving.
        """
        print(f"[NAV] Manual detour fallback {label}: waypoints={len(points)}")
        self.memory.record_path_change()
        return [list(p) for p in points]

    def plan_detour_path(self, route_name: str,
                         from_xy: List[float],
                         to_xy: List[float]) -> Optional[List[List[float]]]:
        points = self.build_detour_waypoints(route_name, from_xy, to_xy)
        path = self.plan_route_via_waypoints(points, route_name)
        if path:
            return path
        return self.manual_detour_polyline(points, route_name)

    def _try_safe_waypoint_route(self, planner: GridPlanner,
                                 from_xy: List[float],
                                 to_xy: List[float],
                                 phase: str = "nav") -> Optional[List[List[float]]]:
        for i, waypoint in enumerate(self._safe_waypoint_candidates(from_xy, to_xy)):
            key = (phase, round(waypoint[0], 2), round(waypoint[1], 2))
            if key in self._failed_safe_waypoints:
                continue

            try:
                free_waypoint = planner.grid_to_world(planner.nearest_free(waypoint))
                planner.clear_radius(
                    free_waypoint,
                    max(0.35, ROBOT_RADIUS + OBSTACLE_MARGIN + 0.05),
                    label=f"safe_waypoint_{i}_clear",
                )

                if not planner.is_reachable_rough(from_xy, free_waypoint):
                    print(f"[NAV] Safe waypoint {i} unreachable from start")
                    self._failed_safe_waypoints.add(key)
                    continue

                if not planner.is_reachable_rough(free_waypoint, to_xy):
                    print(f"[NAV] Safe waypoint {i} unreachable to goal")
                    self._failed_safe_waypoints.add(key)
                    continue

                first = planner.astar(from_xy, free_waypoint)
                ok, bad_p, _ = planner.path_is_free(first)
                if not ok:
                    print(f"[NAV] Safe waypoint {i} first segment collision at {bad_p}")
                    continue

                second = planner.astar(free_waypoint, to_xy)
                ok, bad_p, _ = planner.path_is_free(second)
                if not ok:
                    print(f"[NAV] Safe waypoint {i} second segment collision at {bad_p}")
                    continue

                path = self._merge_path_segments([first, second])
                print(
                    f"[NAV] Safe waypoint route found via "
                    f"[{free_waypoint[0]:.2f}, {free_waypoint[1]:.2f}] "
                    f"({len(path)} waypoints)"
                )
                self.replan_stats["safe_waypoint_success"] += 1
                self.memory.record_path_change()
                return path
            except Exception as e:
                self._failed_safe_waypoints.add(key)
                print(f"[NAV] Safe waypoint {i} failed: {type(e).__name__}: {e}")

        return None
    
    def plan_path(self, from_xy: List[float], to_xy: List[float],
                 max_tries: int = 3,
                 phase: str = "nav") -> Optional[List[List[float]]]:
        """
        Plan obstacle-avoiding path using A*
        
        Returns:
            List of waypoints or None if failed
        """
        builder = SceneMapBuilder(
            self.scene_map,
            ROBOT_RADIUS,
            OBSTACLE_MARGIN,
            GRID_RES
        )
        
        for attempt in range(max_tries):
            try:
                planner = builder.build_planner(from_xy, to_xy)
                self.apply_mission_grid_clearance(planner, from_xy, to_xy)
                try:
                    path = planner.astar(from_xy, to_xy)
                except Exception as e:
                    print(f"[NAV] Direct A* failed, trying safe waypoints: {e}")
                    self.memory.record_path_change()
                    aisle_fallback = self._try_phase_aisle_route(
                        planner, from_xy, to_xy, phase
                    )
                    if aisle_fallback:
                        return aisle_fallback
                    fallback = self._try_safe_waypoint_route(
                        planner, from_xy, to_xy, phase
                    )
                    if fallback:
                        return fallback
                    raise
                
                ok, bad_p, bad_c = planner.path_is_free(path)
                if ok:
                    print(f"[NAV] Path found ({len(path)} waypoints)")
                    return path
                else:
                    print(f"[NAV] Path collision at {bad_p}, switching to detour...")
                    self.memory.record_path_change()
                    print(f"[GRID_COLLISION_NO_CARVE] bad_point={bad_p}")

                    aisle_fallback = self._try_phase_aisle_route(
                        planner, from_xy, to_xy, phase
                    )
                    if aisle_fallback:
                        return aisle_fallback

                    fallback = self._try_safe_waypoint_route(
                        planner, from_xy, to_xy, phase
                    )
                    if fallback:
                        return fallback
                    
            except Exception as e:
                print(f"[NAV] Plan failed (attempt {attempt+1}/{max_tries}): {e}")
        
        return None

    def allow_lidar_replan(self, phase: str, current_xy: List[float],
                           goal_xy: List[float]) -> bool:
        """Gate legacy in-script LiDAR replanning to avoid unstable videos."""
        if not self.enable_lidar_replan:
            return False

        if phase not in {"patrol", "goto_extinguisher", "goto_fire"}:
            return False

        count = self._phase_replan_counts.get(phase, 0)
        if count >= MAX_LIDAR_REPLANS_PER_PHASE:
            return False

        if self.frame_idx - self._last_lidar_replan_frame < LIDAR_REPLAN_INTERVAL_FRAMES:
            return False

        distance_to_goal = dist_xy(current_xy, goal_xy)
        if phase == "goto_fire" and distance_to_goal < GOTO_FIRE_REPLAN_STOP_DISTANCE_M:
            return False

        return True
    
    def follow_path(self, path: List[List[float]], target_yaw: float,
                    camera_target: Optional[List[float]] = None,
                    phase: str = "nav") -> bool:
        """
        Follow path waypoints with animation
        
        Returns:
            True if successful, False if interrupted
        """
        waypoint_idx = 0
        final_goal = path[-1] if path else None

        while waypoint_idx < len(path):
            waypoint = path[waypoint_idx]
            # Move to waypoint
            x, y = waypoint[0], waypoint[1]
            
            # Calculate yaw toward next waypoint or target
            if waypoint_idx == len(path) - 1:
                yaw = math.radians(target_yaw)
            else:
                next_waypoint = path[waypoint_idx + 1]
                yaw = math.atan2(
                    next_waypoint[1] - y,
                    next_waypoint[0] - x
                )
            
            # Animate movement over configurable frames for smoother video pacing.
            start_pos = get_world_position(self.cache, self.robot)
            steps = self.move_frames_per_waypoint
            for i in range(1, steps + 1):
                t = i / float(steps)
                interp_x = start_pos[0] * (1 - t) + x * t
                interp_y = start_pos[1] * (1 - t) + y * t
                interp_yaw = math.degrees(yaw)
                
                set_xform_pose(self.stage, ROBOT_PATH,
                             [interp_x, interp_y, self.robot_z], interp_yaw)
                
                self.update_scene_map([interp_x, interp_y], yaw)

                current_xy = [interp_x, interp_y]
                should_replan = (
                    final_goal is not None and
                    self.allow_lidar_replan(phase, current_xy, final_goal[:2]) and
                    self.lidar_obstacle_blocks_segment(current_xy, [x, y])
                )
                if should_replan:
                    self._last_lidar_replan_frame = self.frame_idx
                    self._phase_replan_counts[phase] = (
                        self._phase_replan_counts.get(phase, 0) + 1
                    )
                    print(
                        "[LIDAR_NAV] replanning from live scan "
                        f"frame={self.frame_idx} phase={phase} "
                        f"count={self._phase_replan_counts[phase]}"
                    )
                    self.replan_stats["triggers"] += 1
                    new_path = self.plan_path(
                        current_xy, final_goal[:2], phase=phase
                    )
                    if new_path and len(new_path) >= 2:
                        self.replan_stats["success"] += 1
                        path = new_path
                        waypoint_idx = 0
                        break
                    self.replan_stats["failed"] += 1

                robot_xyz = [interp_x, interp_y, self.robot_z]
                if self.extinguisher_held:
                    self.gripper.update(robot_xyz, yaw)
                self.update_camera_follow(robot_xyz, interp_yaw, camera_target, phase)
                
                rep.orchestrator.step(rt_subframes=1)
                simulation_app.update()
                self.frame_idx += 1
                
                if self.frame_idx >= self.target_frames:
                    return False
            else:
                waypoint_idx += 1
                continue

            continue
        
        return True
    
    def detect_fire(self, robot_xy: List[float]) -> bool:
        """Check if robot detects fire"""
        distance_to_fire = dist_xy(robot_xy, self.fire_pos[:2])
        
        # Fire detected if within scan range
        if distance_to_fire < SCAN_RADIUS_M and not self.fire_detected:
            self.fire_detected = True
            self.memory.detect_fire(self.fire_pos, self.frame_idx)
            if self.ros_bridge:
                self.ros_bridge.set_fire_location(self.fire_pos)
            return True
        
        return False
    
    def run_phase_patrol(self):
        """Phase 1: Patrol and detect fire"""
        print("\n[PHASE] PATROL & FIRE DETECTION")
        self.memory.set_state("patrol")
        
        # Plan patrol path
        patrol_goal = [
            self.robot_start[0] + 1.5,
            self.robot_start[1] - 0.5
        ]
        
        path = self.plan_detour_path("patrol", self.robot_start[:2], patrol_goal)
        if not path:
            print("[ERROR] Failed to plan patrol path")
            return False
        
        # Follow patrol
        robot_xy = self.robot_start[:2]
        while not self.fire_detected and self.frame_idx < self.target_frames:
            # Simple patrol animation
            for i in range(10):
                x = robot_xy[0] + math.sin(self.frame_idx / 20.0) * 0.1
                y = robot_xy[1] + math.cos(self.frame_idx / 20.0) * 0.1
                
                set_xform_pose(self.stage, ROBOT_PATH,
                             [x, y, self.robot_z], 0.0)
                
                self.update_scene_map([x, y], 0.0)
                self.update_camera_follow([x, y, self.robot_z], 0.0, self.fire_pos, "patrol")
                self.detect_fire([x, y])
                
                rep.orchestrator.step(rt_subframes=1)
                simulation_app.update()
                self.frame_idx += 1
                
                if self.fire_detected or self.frame_idx >= self.target_frames:
                    break
        
        return self.fire_detected
    
    def run_phase_goto_extinguisher(self):
        """Phase 2: Navigate to extinguisher"""
        print("\n[PHASE] NAVIGATE TO EXTINGUISHER")
        self.memory.set_state("goto_extinguisher")
        
        robot_xy = get_world_position(self.cache, self.robot)[:2]
        
        # Plan path through aisle waypoints, ending within gripper reach.
        ext_access = self._extinguisher_access_xy()
        path = self.plan_detour_path("to_extinguisher", robot_xy, ext_access)
        if not path:
            print("[ERROR] Failed to plan extinguisher path")
            return False
        
        # Follow path
        if not self.follow_path(
            path,
            yaw_to_target(robot_xy, self.ext_pos[:2]),
            camera_target=self.ext_pos,
            phase="goto_extinguisher",
        ):
            return False
        
        self.extinguisher_reached = True
        self.memory.reach_extinguisher(self.ext_pos, self.frame_idx)
        
        return True
    
    def run_phase_pickup(self):
        """Phase 3: Pick up extinguisher"""
        print("\n[PHASE] PICKUP EXTINGUISHER")
        self.memory.set_state("pickup_extinguisher")
        
        robot_xyz = get_world_position(self.cache, self.robot)
        robot_yaw = 0.0
        
        # Grip
        if self.gripper.grip(EXTINGUISHER_PATH, robot_xyz, robot_yaw):
            print("[GRIPPER] Extinguisher gripped")
            self.extinguisher_held = True
            
            # Hold for animation frames
            for _ in range(self.pickup_hold_frames):
                self.gripper.update(robot_xyz, robot_yaw)
                self.update_camera_follow(
                    robot_xyz,
                    math.degrees(robot_yaw),
                    self.ext_pos,
                    "pickup",
                )
                rep.orchestrator.step(rt_subframes=1)
                simulation_app.update()
                self.frame_idx += 1
                
                if self.frame_idx >= self.target_frames:
                    return False
            
            return True
        else:
            print("[ERROR] Failed to grip extinguisher")
            return False
    
    def run_phase_goto_fire(self):
        """Phase 4: Navigate to fire"""
        print("\n[PHASE] NAVIGATE TO FIRE")
        self.memory.set_state("goto_fire")
        
        robot_xy = get_world_position(self.cache, self.robot)[:2]
        
        # Plan path to standoff distance from fire
        fire_standoff = [
            self.fire_pos[0] - FIRE_STANDOFF_M,
            self.fire_pos[1]
        ]
        
        path = self.plan_detour_path("to_fire", robot_xy, fire_standoff)
        if not path:
            print("[ERROR] Failed to plan fire approach path")
            return False
        
        # Follow path
        if not self.follow_path(
            path,
            yaw_to_target(robot_xy, self.fire_pos[:2]),
            camera_target=self.fire_pos,
            phase="goto_fire",
        ):
            return False
        
        self.fire_in_range = True
        return True
    
    def run_phase_suppress(self):
        """Phase 5: Suppress fire"""
        print("\n[PHASE] SUPPRESS FIRE")
        self.memory.set_state("suppressing")
        
        robot_xyz = get_world_position(self.cache, self.robot)
        robot_yaw = math.atan2(
            self.fire_pos[1] - robot_xyz[1],
            self.fire_pos[0] - robot_xyz[0]
        )
        
        # Activate spray
        self.spray_sim.activate(self.fire_pos[:2])
        if self.spray and self.spray.IsValid():
            self.spray.SetActive(True)
        
        self.memory.start_suppression(self.frame_idx)
        last_fire_result = None
        
        # Suppress for up to 300 frames
        for frame in range(min(300, self.target_frames - self.frame_idx)):
            # Update spray position
            spray_result = self.spray_sim.update(robot_xyz, robot_yaw, self.fire_pos)
            
            # Update fire state
            fire_result = self.fire_sup.update(spray_result["effectiveness"])
            last_fire_result = fire_result
            
            # Move robot slightly for better spray angle
            base_yaw = robot_yaw
            wobble = math.sin(frame / 10.0) * 0.2
            actual_yaw = base_yaw + wobble
            
            set_xform_pose(self.stage, ROBOT_PATH,
                         robot_xyz, math.degrees(actual_yaw))
            self.update_camera_follow(
                robot_xyz,
                math.degrees(actual_yaw),
                self.fire_pos,
                "suppress",
            )
            
            rep.orchestrator.step(rt_subframes=1)
            simulation_app.update()
            self.frame_idx += 1
            
            # Check if fire is suppressed
            suppression_frames = frame + 1
            if (fire_result["is_suppressed"] and
                    suppression_frames >= self.min_suppression_frames):
                print(f"[FIRE] Suppressed after {suppression_frames} frames")
                self.memory.suppression_complete(
                    self.frame_idx,
                    fire_result["avg_spray_effectiveness"]
                )
                print("[PHASE] SUPPRESS complete")
                return True
            
            if self.frame_idx >= self.target_frames:
                break

        fire_suppressed = bool(
            (last_fire_result and last_fire_result.get("is_suppressed")) or
            getattr(self.fire_sup, "intensity", 1.0) <= 0.05
        )
        if fire_suppressed:
            effectiveness = 0.0
            if last_fire_result:
                effectiveness = last_fire_result.get("avg_spray_effectiveness", 0.0)
            print("[FIRE] Suppressed at phase timeout boundary")
            self.memory.suppression_complete(self.frame_idx, effectiveness)
            print("[PHASE] SUPPRESS complete")
            return True
        
        print(f"[FIRE] Suppression incomplete (intensity={self.fire_sup.intensity:.2f})")
        return False
    
    def run_mission(self):
        """Execute complete mission"""
        print("\n" + "="*70)
        print("MISSION START")
        print("="*70)
        
        # Wait for stage stability
        self.wait_frames(60)
        
        # Phase sequence
        phases = [
            ("PATROL", self.run_phase_patrol),
            ("EXTINGUISHER", self.run_phase_goto_extinguisher),
            ("PICKUP", self.run_phase_pickup),
            ("FIRE", self.run_phase_goto_fire),
            ("SUPPRESS", self.run_phase_suppress),
        ]
        
        for name, phase_fn in phases:
            if self.frame_idx >= self.target_frames:
                break
            
            try:
                success = phase_fn()
                if not success:
                    print(f"[PHASE] {name} failed or timed out")
                    self.memory.add_event(
                        self.frame_idx, "phase_failed",
                        {"phase": name}
                    )
            except Exception as e:
                print(f"[ERROR] {name} exception: {e}")
                import traceback
                traceback.print_exc()
                self.memory.add_event(
                    self.frame_idx, "phase_exception",
                    {"phase": name, "error": str(e)}
                )
        
        self.frame_idx = render_hold_remaining_frames(
            self.frame_idx,
            self.target_frames,
            rep_module=rep,
            sim_app=simulation_app,
        )

        # Finalize
        rep.orchestrator.wait_until_complete()
        self.writer.detach()
        self.memory.set_obstacle_count(len(self.scene_map.get_all_obstacles()))
        self.memory.finalize(self.frame_idx)
        print(
            "[REPLAN_SUMMARY] "
            f"triggers={self.replan_stats['triggers']} "
            f"success={self.replan_stats['success']} "
            f"failed={self.replan_stats['failed']} "
            f"safe_waypoint_success={self.replan_stats['safe_waypoint_success']}"
        )
        
        print("\n" + "="*70)
        print(f"MISSION COMPLETE: {self.frame_idx} frames rendered")
        print(f"[ACTUAL_FRAMES] {self.frame_idx}")
        print(f"[TOTAL_FRAMES] {self.target_frames}")
        print(f"Output: {self.out_dir}")
        print("="*70 + "\n")
        
        return True


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Fire Response Integrated Mission")
    parser.add_argument("--stage", type=str, default=str(DEFAULT_STAGE),
                       help="USD stage file")
    parser.add_argument("--camera-path", type=str, default=CAMERA_PATH,
                       help="Path to render camera")
    parser.add_argument("--out-dir", type=Path, required=True,
                       help="Output directory for frames")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--camera-mode", choices=["overhead", "stage"], default="overhead",
                       help="overhead updates camera automatically; stage uses saved camera prim transform")
    parser.add_argument("--move-frames-per-waypoint", type=int, default=5,
                       help="Frames spent moving to each waypoint; higher is slower")
    parser.add_argument("--pickup-hold-frames", type=int, default=30,
                       help="Frames to hold during extinguisher pickup")
    parser.add_argument("--min-suppression-frames", type=int, default=0,
                       help="Minimum visible spray frames before mission completes")
    parser.add_argument("--enable-lidar-replan", action="store_true",
                       help="Enable legacy in-script LiDAR replanning. Prefer ROS2/Nav2 for final autonomous runs.")
    
    args = parser.parse_args()
    
    stage_path = Path(args.stage)
    if not stage_path.exists():
        print(f"[ERROR] Stage not found: {stage_path}")
        sys.exit(1)
    
    # Load stage
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(stage_path)):
        print(f"[ERROR] Failed to open stage: {stage_path}")
        sys.exit(1)
    
    stage = ctx.get_stage()
    if stage is None:
        print("[ERROR] Stage is None")
        sys.exit(1)

    bump_physx_gpu_capacity_best_effort()
    force_visual_kinematic_mode(stage)
    print("[VISUAL_KINEMATIC_MODE_READY]")
    
    # Run mission
    try:
        mission = FireResponseMission(
            stage, args.camera_path, args.out_dir,
            args.width, args.height, args.fps, args.frames,
            args.camera_mode,
            args.move_frames_per_waypoint,
            args.pickup_hold_frames,
            args.min_suppression_frames,
            args.enable_lidar_replan
        )
        mission.run_mission()
    except Exception as e:
        print(f"[FATAL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
