import math
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720,
})

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.sensors.camera import Camera
from isaacsim.core.utils.rotations import euler_angles_to_quat


PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
RGB_DIR = PROJECT_ROOT / "outputs" / "rgb"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
STAGE_OUT = PROJECT_ROOT / "outputs" / "factory_mobile_humanoid_stage.usda"

RGB_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


class MobileHumanoidRig:
    def __init__(self, world: World):
        self.world = world
        self.pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        self.parts = {
            "base": {
                "offset": np.array([0.0, 0.0, 0.20]),
                "scale": np.array([0.50, 0.38, 0.18]),
                "color": np.array([0.05, 0.12, 0.22]),
            },
            "torso": {
                "offset": np.array([0.0, 0.0, 0.68]),
                "scale": np.array([0.30, 0.24, 0.55]),
                "color": np.array([0.18, 0.18, 0.20]),
            },
            "head": {
                "offset": np.array([0.0, 0.0, 1.18]),
                "scale": np.array([0.23, 0.18, 0.18]),
                "color": np.array([0.02, 0.02, 0.02]),
            },
            "left_arm": {
                "offset": np.array([0.0, 0.35, 0.80]),
                "scale": np.array([0.09, 0.12, 0.42]),
                "color": np.array([0.10, 0.10, 0.12]),
            },
            "right_arm": {
                "offset": np.array([0.0, -0.35, 0.80]),
                "scale": np.array([0.09, 0.12, 0.42]),
                "color": np.array([0.10, 0.10, 0.12]),
            },
            "camera_block": {
                "offset": np.array([0.24, 0.0, 1.20]),
                "scale": np.array([0.08, 0.08, 0.06]),
                "color": np.array([0.0, 0.65, 1.0]),
            },
        }

        self.objects = {}

        for name, spec in self.parts.items():
            obj = world.scene.add(
                FixedCuboid(
                    prim_path=f"/World/Robot/{name}",
                    name=f"robot_{name}",
                    position=spec["offset"],
                    scale=spec["scale"],
                    color=spec["color"],
                )
            )
            self.objects[name] = obj

    def set_pose(self, x: float, y: float, yaw: float):
        self.pose[:] = [x, y, yaw]
        rot = euler_angles_to_quat(np.array([0.0, 0.0, yaw]))

        for name, spec in self.parts.items():
            offset = spec["offset"].copy()

            ox, oy = offset[0], offset[1]
            rx = ox * math.cos(yaw) - oy * math.sin(yaw)
            ry = ox * math.sin(yaw) + oy * math.cos(yaw)

            pos = np.array([x + rx, y + ry, offset[2]])
            self.objects[name].set_world_pose(position=pos, orientation=rot)

    def get_camera_pose(self):
        x, y, yaw = self.pose

        cam_forward = 0.55
        cam_height = 1.35

        cam_x = x + cam_forward * math.cos(yaw)
        cam_y = y + cam_forward * math.sin(yaw)
        cam_z = cam_height

        cam_pos = np.array([cam_x, cam_y, cam_z])

        # 데모용 전방 하향 시점.
        # 실제 ROS optical frame 연동 시 별도 변환 필요.
        cam_rot = euler_angles_to_quat(
            np.array([math.radians(70), 0.0, yaw - math.pi / 2])
        )

        return cam_pos, cam_rot


def add_factory_world(world: World):
    world.scene.add_default_ground_plane()

    world.scene.add(
        FixedCuboid(
            prim_path="/World/Factory/Floor",
            name="factory_floor",
            position=np.array([0.0, 0.0, -0.025]),
            scale=np.array([12.0, 8.0, 0.05]),
            color=np.array([0.82, 0.82, 0.78]),
        )
    )

    wall_specs = [
        ("wall_north", [0.0, 4.0, 1.0], [12.0, 0.08, 2.0]),
        ("wall_south", [0.0, -4.0, 1.0], [12.0, 0.08, 2.0]),
        ("wall_east", [6.0, 0.0, 1.0], [0.08, 8.0, 2.0]),
        ("wall_west", [-6.0, 0.0, 1.0], [0.08, 8.0, 2.0]),
    ]

    for name, pos, scale in wall_specs:
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/Factory/{name}",
                name=name,
                position=np.array(pos),
                scale=np.array(scale),
                color=np.array([0.55, 0.55, 0.55]),
            )
        )

    rack_positions = [
        (-3.5, 1.8), (-2.2, 1.8), (-0.9, 1.8), (0.4, 1.8), (1.7, 1.8), (3.0, 1.8),
        (-3.5, -1.8), (-2.2, -1.8), (-0.9, -1.8), (0.4, -1.8), (1.7, -1.8), (3.0, -1.8),
    ]

    for i, (x, y) in enumerate(rack_positions):
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/Factory/Rack_{i:02d}",
                name=f"rack_{i:02d}",
                position=np.array([x, y, 0.75]),
                scale=np.array([0.8, 0.35, 1.5]),
                color=np.array([0.22, 0.28, 0.36]),
            )
        )

    box_positions = [(-4.0, 0.2), (-2.8, -0.2), (2.6, 0.3), (4.0, -0.3)]

    for i, (x, y) in enumerate(box_positions):
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/Factory/Box_{i:02d}",
                name=f"box_{i:02d}",
                position=np.array([x, y, 0.20]),
                scale=np.array([0.35, 0.35, 0.35]),
                color=np.array([0.0, 0.35, 0.90]),
            )
        )

    world.scene.add(
        FixedCuboid(
            prim_path="/World/Factory/Conveyor",
            name="conveyor",
            position=np.array([0.0, 3.0, 0.35]),
            scale=np.array([5.0, 0.5, 0.35]),
            color=np.array([0.08, 0.08, 0.08]),
        )
    )

    world.scene.add(
        FixedCuboid(
            prim_path="/World/Factory/SafetyZone",
            name="safety_zone",
            position=np.array([3.5, 0.0, 0.015]),
            scale=np.array([1.2, 1.2, 0.03]),
            color=np.array([0.95, 0.85, 0.05]),
        )
    )

    world.scene.add(
        FixedCuboid(
            prim_path="/World/Factory/WorkerDummy",
            name="worker_dummy",
            position=np.array([3.2, 0.6, 0.85]),
            scale=np.array([0.35, 0.25, 1.7]),
            color=np.array([0.95, 0.45, 0.1]),
        )
    )

    world.scene.add(
        FixedCuboid(
            prim_path="/World/Factory/FallenObject",
            name="fallen_object",
            position=np.array([0.8, -0.25, 0.08]),
            scale=np.array([0.45, 0.25, 0.15]),
            color=np.array([0.75, 0.05, 0.05]),
        )
    )


def interpolate_path(points, steps_per_segment=80):
    poses = []

    for i in range(len(points) - 1):
        x0, y0, yaw0 = points[i]
        x1, y1, yaw1 = points[i + 1]

        for s in range(steps_per_segment):
            t = s / steps_per_segment

            x = x0 * (1 - t) + x1 * t
            y = y0 * (1 - t) + y1 * t
            yaw = yaw0 * (1 - t) + yaw1 * t

            poses.append((x, y, yaw))

    return poses


def save_rgb(rgb, path: Path):
    if rgb is None:
        return False

    arr = np.asarray(rgb)

    if arr.ndim != 3:
        return False

    if arr.shape[-1] == 4:
        arr = arr[:, :, :3]

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return True


def main():
    print("[INFO] Creating World")
    world = World(stage_units_in_meters=1.0)

    print("[INFO] Creating factory stage")
    add_factory_world(world)

    print("[INFO] Creating mobile humanoid robot")
    robot = MobileHumanoidRig(world)

    print("[INFO] Creating head camera")
    camera = Camera(
        prim_path="/World/Robot/HeadCamera",
        name="head_camera",
        position=np.array([0.0, 0.0, 1.35]),
        frequency=20,
        resolution=(1280, 720),
    )
    world.scene.add(camera)

    world.reset()
    camera.initialize()

    patrol_path = [
        (-4.5, -0.4, 0.0),
        (-2.0, -0.4, 0.0),
        (0.0, -0.4, 0.0),
        (2.0, -0.4, 0.0),
        (3.5, -0.2, math.radians(45)),
        (3.5, 1.2, math.radians(90)),
        (1.5, 1.2, math.radians(180)),
        (-1.5, 1.2, math.radians(180)),
        (-4.0, 0.5, math.radians(210)),
    ]

    poses = interpolate_path(patrol_path, steps_per_segment=60)
    log_path = LOG_DIR / "camera_pose.csv"

    print("[INFO] Warm-up rendering")
    for _ in range(60):
        world.step(render=True)

    print("[INFO] Starting simulation loop")

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame",
            "robot_x",
            "robot_y",
            "robot_yaw_rad",
            "cam_x",
            "cam_y",
            "cam_z",
        ])

        saved = 0

        for idx, (x, y, yaw) in enumerate(poses):
            robot.set_pose(x, y, yaw)

            cam_pos, cam_rot = robot.get_camera_pose()
            camera.set_world_pose(position=cam_pos, orientation=cam_rot)

            world.step(render=True)

            if idx % 3 == 0:
                rgb = camera.get_rgb()
                out_path = RGB_DIR / f"frame_{saved:05d}.png"

                ok = save_rgb(rgb, out_path)

                if ok:
                    writer.writerow([
                        saved,
                        x,
                        y,
                        yaw,
                        cam_pos[0],
                        cam_pos[1],
                        cam_pos[2],
                    ])
                    print(f"[SAVE] {out_path}")
                    saved += 1
                else:
                    print(f"[WARN] RGB frame not ready at step={idx}")

    print("[INFO] Exporting USD stage")
    world.stage.Export(str(STAGE_OUT))

    print("[DONE] Simulation finished")
    print(f"[DONE] RGB frames: {RGB_DIR}")
    print(f"[DONE] Pose log: {log_path}")
    print(f"[DONE] Stage file: {STAGE_OUT}")

    simulation_app.close()


if __name__ == "__main__":
    main()
