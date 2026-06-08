"""
A* Grid-based Path Planner

Converts obstacles to grid and finds collision-free paths
"""

import math
import heapq
from collections import deque
from typing import List, Tuple, Optional


class GridPlanner:
    """
    2D grid-based A* path planner
    
    Converts continuous obstacles (bounding boxes) to grid occupied cells,
    then uses A* to find shortest free path
    """
    
    def __init__(self, min_x: float, max_x: float, min_y: float, max_y: float,
                 res: float, obstacles: List[dict],
                 robot_radius: float = 0.2, obstacle_margin: float = 0.1):
        """
        Args:
            min_x, max_x, min_y, max_y: Planning bounds
            res: Grid resolution (m per cell)
            obstacles: List of {"bbox": [min_x, min_y, min_z, max_x, max_y, max_z]}
            robot_radius: Robot radius (will inflate obstacles by this)
            obstacle_margin: Additional safety margin
        """
        self.min_x = min_x
        self.max_x = max_x
        self.min_y = min_y
        self.max_y = max_y
        self.res = res
        
        self.nx = int(math.ceil((max_x - min_x) / res)) + 1
        self.ny = int(math.ceil((max_y - min_y) / res)) + 1
        self.blocked = set()
        
        # Inflate obstacles for robot size
        inflate = robot_radius + obstacle_margin
        
        for obs in obstacles:
            b = obs["bbox"]
            x0, y0 = b[0] - inflate, b[1] - inflate
            x1, y1 = b[3] + inflate, b[4] + inflate
            
            ix0, iy0 = self.world_to_grid([x0, y0])
            ix1, iy1 = self.world_to_grid([x1, y1])
            
            for ix in range(max(0, min(ix0, ix1)), min(self.nx, max(ix0, ix1) + 1)):
                for iy in range(max(0, min(iy0, iy1)), min(self.ny, max(iy0, iy1) + 1)):
                    self.blocked.add((ix, iy))
        
        print(f"[GRID] {self.nx}x{self.ny} grid, {len(self.blocked)} blocked cells, "
              f"res={res}m, bounds=[{min_x:.1f},{max_x:.1f}]x[{min_y:.1f},{max_y:.1f}]")
    
    def world_to_grid(self, p: List[float]) -> Tuple[int, int]:
        """Convert world coordinates to grid cell"""
        ix = int(round((p[0] - self.min_x) / self.res))
        iy = int(round((p[1] - self.min_y) / self.res))
        return ix, iy
    
    def grid_to_world(self, c: Tuple[int, int]) -> List[float]:
        """Convert grid cell to world coordinates"""
        return [
            self.min_x + c[0] * self.res,
            self.min_y + c[1] * self.res,
        ]
    
    def in_bounds(self, c: Tuple[int, int]) -> bool:
        """Check if cell is in bounds"""
        return 0 <= c[0] < self.nx and 0 <= c[1] < self.ny
    
    def is_free(self, c: Tuple[int, int]) -> bool:
        """Check if cell is free"""
        return self.in_bounds(c) and c not in self.blocked
    
    def nearest_free(self, p: List[float], max_r: int = 45) -> Tuple[int, int]:
        """Find nearest free cell to position p with max search radius"""
        c0 = self.world_to_grid(p)
        
        if self.is_free(c0):
            return c0
        
        sx, sy = c0
        
        for r in range(1, max_r + 1):
            candidates = []
            
            # Spiral outward
            for dx in range(-r, r + 1):
                candidates.append((sx + dx, sy - r))
                candidates.append((sx + dx, sy + r))
            
            for dy in range(-r + 1, r):
                candidates.append((sx - r, sy + dy))
                candidates.append((sx + r, sy + dy))
            
            # Sort by distance
            candidates.sort(key=lambda c: (c[0] - sx) ** 2 + (c[1] - sy) ** 2)
            
            for c in candidates:
                if self.is_free(c):
                    return c
        
        raise RuntimeError(f"No free cell near {p}")

    def is_reachable_rough(self, start_p: List[float], goal_p: List[float],
                           max_visited: Optional[int] = None) -> bool:
        """
        Fast free-space component check before running A*.

        This avoids spending time on waypoint candidates that are free cells but
        separated from the start or goal by occupied grid regions.
        """
        try:
            start = self.nearest_free(start_p)
            goal = self.nearest_free(goal_p)
        except RuntimeError:
            return False

        if start == goal:
            return True

        if max_visited is None:
            max_visited = self.nx * self.ny

        neighbors = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ]
        queue = deque([start])
        visited = {start}

        while queue and len(visited) <= max_visited:
            current = queue.popleft()
            for dx, dy in neighbors:
                neighbor = (current[0] + dx, current[1] + dy)
                if neighbor in visited or not self.is_free(neighbor):
                    continue
                if neighbor == goal:
                    return True
                visited.add(neighbor)
                queue.append(neighbor)

        return False

    def component_signature(self, p: List[float],
                            max_visited: Optional[int] = None) -> Tuple[int, int, int]:
        """
        Return a stable-ish component signature for debug logs.

        Returns (root_ix, root_iy, size). (-1, -1, 0) means blocked or out of
        bounds. The root cell is the lexicographically smallest cell visited by
        BFS, which is useful enough to compare components in logs.
        """
        try:
            start = self.nearest_free(p)
        except RuntimeError:
            return (-1, -1, 0)

        if max_visited is None:
            max_visited = self.nx * self.ny

        neighbors = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ]
        queue = deque([start])
        visited = {start}
        root = start

        while queue and len(visited) <= max_visited:
            current = queue.popleft()
            if current < root:
                root = current
            for dx, dy in neighbors:
                neighbor = (current[0] + dx, current[1] + dy)
                if neighbor in visited or not self.is_free(neighbor):
                    continue
                visited.add(neighbor)
                queue.append(neighbor)

        return (root[0], root[1], len(visited))
    
    def astar(self, start_p: List[float], goal_p: List[float]) -> List[List[float]]:
        """
        A* path planning
        
        Args:
            start_p: [x, y] start position
            goal_p: [x, y] goal position
            
        Returns:
            List of [x, y] waypoints from start to goal
            
        Raises:
            RuntimeError if no path found
        """
        start = self.nearest_free(start_p)
        goal = self.nearest_free(goal_p)
        
        # 8-connectivity neighbors (4 cardinal + 4 diagonal)
        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
        ]
        
        def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
            """Euclidean distance heuristic"""
            return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
        
        open_heap = [(0.0, start)]
        came_from = {}
        g_score = {start: 0.0}
        visited = set()
        
        while open_heap:
            _, current = heapq.heappop(open_heap)
            
            if current in visited:
                continue
            
            visited.add(current)
            
            if current == goal:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                
                # Convert to world coords and simplify
                points = [self.grid_to_world(c) for c in path]
                points = simplify_path(points)
                
                return points
            
            # Expand neighbors
            for dx, dy, cost in neighbors:
                neighbor = (current[0] + dx, current[1] + dy)
                
                if not self.is_free(neighbor):
                    continue
                
                tentative_g = g_score[current] + cost
                
                if tentative_g < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(open_heap, (f_score, neighbor))
        
        raise RuntimeError(f"A* failed: no path from {start_p} to {goal_p}")
    
    def path_is_free(self, points: List[List[float]], step: float = 0.05) \
                    -> Tuple[bool, Optional[List[float]], Optional[Tuple[int, int]]]:
        """
        Check if path is collision-free
        
        Args:
            points: List of waypoints
            step: Verification resolution
            
        Returns:
            (is_free, collision_point, collision_cell) or (True, None, None)
        """
        def dist_xy(a, b):
            return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
        
        for i in range(len(points) - 1):
            a = points[i]
            b = points[i + 1]
            d = dist_xy(a, b)
            n = max(2, int(d / step))
            
            for k in range(n + 1):
                t = k / float(n)
                p = [
                    a[0] * (1 - t) + b[0] * t,
                    a[1] * (1 - t) + b[1] * t,
                ]
                c = self.world_to_grid(p)
                if not self.is_free(c):
                    return False, p, c
        
        return True, None, None
    
    def clear_radius(self, center: List[float], radius: float,
                    label: Optional[str] = None) -> int:
        """
        Clear blocked cells in circular region (goal zone carving)

        Useful for preventing goals from being unreachable
        """
        cx, cy = center
        r_cells = int(math.ceil(radius / self.res)) + 1

        cx_grid, cy_grid = self.world_to_grid(center)

        cleared = 0
        for ix in range(max(0, cx_grid - r_cells), min(self.nx, cx_grid + r_cells + 1)):
            for iy in range(max(0, cy_grid - r_cells), min(self.ny, cy_grid + r_cells + 1)):
                cell_center = self.grid_to_world((ix, iy))
                cell_dist = math.sqrt((cell_center[0] - cx) ** 2 + (cell_center[1] - cy) ** 2)

                if cell_dist <= radius:
                    was_blocked = (ix, iy) in self.blocked
                    self.blocked.discard((ix, iy))
                    if was_blocked:
                        cleared += 1

        if label:
            print(
                f"[GRID_CLEAR_RADIUS] {label} center=[{cx:.3f}, {cy:.3f}] "
                f"radius={radius:.2f} cells={cleared}"
            )

        return cleared

    def clear_corridor(self, a_xy: List[float], b_xy: List[float],
                       radius: float = 0.28,
                       label: Optional[str] = None) -> int:
        """
        Clear a narrow planning corridor between two world-space points.

        This only modifies the occupancy grid, not the USD stage geometry.
        """
        if a_xy is None or b_xy is None:
            return 0

        ax, ay = float(a_xy[0]), float(a_xy[1])
        bx, by = float(b_xy[0]), float(b_xy[1])
        distance = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
        step = max(self.res, radius * 0.5)
        n = max(1, int(math.ceil(distance / step)))

        cleared = 0
        for i in range(n + 1):
            t = i / float(n)
            p = [
                ax * (1 - t) + bx * t,
                ay * (1 - t) + by * t,
            ]
            cleared += self.clear_radius(p, radius)

        if label:
            print(
                f"[GRID_CLEAR_CORRIDOR] {label} "
                f"from=[{ax:.3f}, {ay:.3f}] to=[{bx:.3f}, {by:.3f}] "
                f"radius={radius:.2f} cells={cleared}"
            )

        return cleared


def simplify_path(points: List[List[float]]) -> List[List[float]]:
    """
    Simplify path by removing collinear waypoints
    
    Reduces number of waypoints while maintaining path shape
    """
    if len(points) <= 2:
        return points
    
    out = [points[0]]
    last_dir = None
    
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        
        # Quantize direction (8-connectedness)
        d = (
            1 if dx > 1e-6 else (-1 if dx < -1e-6 else 0),
            1 if dy > 1e-6 else (-1 if dy < -1e-6 else 0),
        )
        
        if last_dir is None:
            last_dir = d
        elif d != last_dir:
            out.append(points[i - 1])
            last_dir = d
    
    out.append(points[-1])
    return out


def sample_polyline(points: List[List[float]], n_frames: int) \
                   -> List[Tuple[float, float, float]]:
    """
    Sample path polyline into N poses for animation
    
    Returns:
        List of (x, y, yaw) tuples
    """
    def dist_xy(a, b):
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
    
    def yaw_to_target(src_xy, dst_xy):
        return math.degrees(math.atan2(dst_xy[1] - src_xy[1], dst_xy[0] - src_xy[0]))
    
    if len(points) < 2:
        return [(points[0][0], points[0][1], 0.0)] * n_frames
    
    # Build segment list with durations
    segs = []
    total = 0.0
    
    for i in range(len(points) - 1):
        a = points[i]
        b = points[i + 1]
        l = dist_xy(a, b)
        segs.append((a, b, l))
        total += l
    
    if total < 1e-6:
        x, y = points[0]
        return [(x, y, 0.0)] * n_frames
    
    # Sample positions
    poses = []
    
    for f in range(n_frames):
        s = total * (f / max(1, n_frames - 1))
        acc = 0.0
        
        for a, b, l in segs:
            if acc + l >= s:
                t = (s - acc) / max(l, 1e-6)
                x = a[0] * (1 - t) + b[0] * t
                y = a[1] * (1 - t) + b[1] * t
                yaw = yaw_to_target(a, b)
                poses.append((x, y, yaw))
                break
            acc += l
        else:
            a, b, _ = segs[-1]
            poses.append((b[0], b[1], yaw_to_target(a, b)))
    
    return poses
