"""
costmap.py — Static Global C-Space Grid, LiDAR-Only Local Dynamic Costmap,
and Real-Time LiDAR Occupancy Grid Mapping (Course Chapter 3.1 / BTH4).

- GlobalCostmap: Static restaurant layout with C-space circular inflation.
- LocalCostmap: Updated STRICTLY from noisy LiDAR hit points (N, 2) with
  temporal decay (TTL) + 2-frame EMA cluster velocity tracker.
- LidarOccupancyGrid: Bayesian Log-Odds Occupancy Grid updated exclusively
  from LiDAR rays via Bresenham line tracing:
      l(m_i) = log(P(m_i) / (1 - P(m_i)))  <=>  P(m_i) = 1 - 1 / (1 + exp(l))
      free cells along ray[:-1]: l += l_free
      hit endpoint cell:         l += l_occ
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import numpy as np

import config as cfg


@dataclass
class TrackedLidarCluster:
    """Dynamic obstacle cluster estimated EXCLUSIVELY from consecutive LiDAR scans."""

    cx: float
    cy: float
    vx: float
    vy: float
    radius: float
    age_ticks: int


def _circular_kernel_offsets(radius_cells: int) -> np.ndarray:
    """Return integer (dr, dc) offsets within Euclidean circle of radius_cells."""
    r = int(max(0, radius_cells))
    offsets = []
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if dr * dr + dc * dc <= r * r:
                offsets.append((dr, dc))
    return np.array(offsets, dtype=np.int32)


def _inflate_binary_grid(grid: np.ndarray, radius_cells: int) -> np.ndarray:
    """Dilate a boolean occupancy grid by a circular structuring element."""
    if radius_cells <= 0 or not np.any(grid):
        return grid.copy()
    h, w = grid.shape
    inflated = grid.copy()
    offsets = _circular_kernel_offsets(radius_cells)
    occ_r, occ_c = np.where(grid)
    for dr, dc in offsets:
        nr = occ_r + dr
        nc = occ_c + dc
        valid = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
        inflated[nr[valid], nc[valid]] = True
    return inflated


def bresenham_line(r0: int, c0: int, r1: int, c1: int) -> List[Tuple[int, int]]:
    """Standard integer Bresenham line algorithm matching course `OccupancyGrid.py`."""
    cells: List[Tuple[int, int]] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return cells


class LidarOccupancyGrid:
    """
    Real-time 2D Occupancy Grid built EXCLUSIVELY from LiDAR scans
    using Bayesian Log-Odds update + Bresenham ray casting (Course Ch. 3.1 / BTH4).
    """

    def __init__(
        self,
        width_m: float = cfg.MAP_WIDTH,
        height_m: float = cfg.MAP_HEIGHT,
        resolution: float = cfg.OCC_GRID_RES,
        l_occ: float = cfg.OCC_LOG_ODDS_OCC,
        l_free: float = cfg.OCC_LOG_ODDS_FREE,
        l_min: float = cfg.OCC_LOG_ODDS_MIN,
        l_max: float = cfg.OCC_LOG_ODDS_MAX,
    ) -> None:
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.resolution = float(resolution)
        self.l_occ = float(l_occ)
        self.l_free = float(l_free)
        self.l_min = float(l_min)
        self.l_max = float(l_max)

        self.cols = int(math.ceil(self.width_m / self.resolution))
        self.rows = int(math.ceil(self.height_m / self.resolution))
        # l_0 = 0.0 <=> P = 0.5 (unknown)
        self.log_odds = np.zeros((self.rows, self.cols), dtype=np.float32)

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        c = int(math.floor(x / self.resolution))
        r = int(math.floor(y / self.resolution))
        return max(0, min(self.rows - 1, r)), max(0, min(self.cols - 1, c))

    def update(
        self,
        robot_x: float,
        robot_y: float,
        ray_endpoints: np.ndarray,
        hit_mask: np.ndarray,
    ) -> None:
        """
        Update occupancy log-odds from all LiDAR beams originating at (robot_x, robot_y).
        - Hit rays: carve free cells along ray[:-1], mark endpoint ray[-1] occupied.
        - Free (max-range) rays: carve all cells along ray free.
        """
        if ray_endpoints is None or len(ray_endpoints) == 0:
            return
        r0, c0 = self.world_to_grid(robot_x, robot_y)
        rows, cols = self.rows, self.cols
        lo = self.log_odds
        l_free = self.l_free
        l_occ = self.l_occ
        inv_res = 1.0 / self.resolution

        # Vectorized endpoint grid indices + fast in-place integer Bresenham (zero per-ray list allocs)
        c1_arr = np.clip(np.floor(ray_endpoints[:, 0] * inv_res).astype(np.int32), 0, cols - 1)
        r1_arr = np.clip(np.floor(ray_endpoints[:, 1] * inv_res).astype(np.int32), 0, rows - 1)
        hit_list = hit_mask.tolist()
        r1_list = r1_arr.tolist()
        c1_list = c1_arr.tolist()

        for i in range(len(r1_list)):
            r1 = r1_list[i]
            c1 = c1_list[i]
            dr = abs(r1 - r0)
            dc = abs(c1 - c0)
            sr = 1 if r0 < r1 else -1
            sc = 1 if c0 < c1 else -1
            err = dr - dc
            r, c = r0, c0
            is_hit = hit_list[i]
            while r != r1 or c != c1:
                lo[r, c] += l_free
                e2 = err + err
                if e2 > -dc:
                    err -= dc
                    r += sr
                if e2 < dr:
                    err += dr
                    c += sc
            lo[r1, c1] += l_occ if is_hit else l_free

        np.clip(lo, self.l_min, self.l_max, out=lo)

    def update_from_odometry(
        self,
        odom_x: float,
        odom_y: float,
        odom_theta: float,
        angles_rel: np.ndarray,
        ranges: np.ndarray,
        hit_mask: np.ndarray,
    ) -> None:
        """
        Build Occupancy Grid strictly from Wheel-Encoder Odometry pose (x_hat, y_hat, theta_hat)
        and robot-frame polar LiDAR measurements (angles_rel, ranges) — Course Ch. 3.1 / BTH4!
        """
        if ranges is None or len(ranges) == 0:
            return
        ang_w = odom_theta + angles_rel
        end_x = odom_x + ranges * np.cos(ang_w)
        end_y = odom_y + ranges * np.sin(ang_w)
        endpoints = np.column_stack((end_x, end_y))
        self.update(odom_x, odom_y, endpoints, hit_mask)

    def get_probability_map(self) -> np.ndarray:
        """Convert log-odds matrix to occupancy probability P(m_i) = 1 - 1/(1 + exp(l))."""
        return 1.0 - 1.0 / (1.0 + np.exp(self.log_odds))

    def get_explored_cells(self) -> int:
        return int(np.count_nonzero(np.abs(self.log_odds) > 0.25))

    def get_explored_ratio(self) -> float:
        """Fraction of total grid cells whose occupancy probability has been updated away from 0.5."""
        return float(self.get_explored_cells()) / float(self.rows * self.cols)

    def get_scannable_coverage_pct(self, ref_cells: int = cfg.MAPPING_SCANNABLE_CELLS_REF) -> float:
        """Percentage of all physically reachable/visible restaurant cells successfully mapped (0..100%)."""
        return float(min(100.0, 100.0 * self.get_explored_cells() / max(1, int(ref_cells))))

    def reset(self) -> None:
        self.log_odds.fill(0.0)


class GlobalCostmap:
    """Static 2D occupancy grid with C-space obstacle inflation for A* & Dijkstra."""

    def __init__(
        self,
        width_m: float,
        height_m: float,
        static_aabbs: np.ndarray,
        resolution: float = cfg.GRID_RESOLUTION,
        inflation_radius: float = cfg.ROBOT_RADIUS + cfg.STATIC_INFLATION_MARGIN,
    ) -> None:
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.resolution = float(resolution)
        self.inflation_radius = float(inflation_radius)

        self.cols = int(math.ceil(self.width_m / self.resolution))
        self.rows = int(math.ceil(self.height_m / self.resolution))

        self.raw_grid = np.zeros((self.rows, self.cols), dtype=bool)
        xs = (np.arange(self.cols, dtype=np.float64) + 0.5) * self.resolution
        ys = (np.arange(self.rows, dtype=np.float64) + 0.5) * self.resolution
        gx, gy = np.meshgrid(xs, ys)

        # Exact Euclidean cell-center-to-AABB C-space inflation (0.50 m, no cell-rounding bloat!)
        # Keep 1-cell dilated raw_static_margin_grid so noisy static corner hits never leak into dyn_hits.
        self.inflated_grid = np.zeros((self.rows, self.cols), dtype=bool)
        rad2 = self.inflation_radius * self.inflation_radius
        for xmin, ymin, xmax, ymax in static_aabbs:
            c0 = max(0, int(math.floor(xmin / self.resolution)))
            c1 = min(self.cols - 1, int(math.floor((xmax - 1e-9) / self.resolution)))
            r0 = max(0, int(math.floor(ymin / self.resolution)))
            r1 = min(self.rows - 1, int(math.floor((ymax - 1e-9) / self.resolution)))
            if r0 <= r1 and c0 <= c1:
                self.raw_grid[r0 : r1 + 1, c0 : c1 + 1] = True
            dx = gx - np.clip(gx, xmin, xmax)
            dy = gy - np.clip(gy, ymin, ymax)
            self.inflated_grid |= (dx * dx + dy * dy) <= rad2
        self.raw_static_margin_grid = _inflate_binary_grid(self.raw_grid, 1)

        # Soft corridor-centering cost multiplier (>= 1.0 everywhere -> preserves A* heuristic admissibility!)
        # Gently steers both A* and Dijkstra toward corridor centerlines instead of grazing 0.50m walls/stools.
        ring1 = _inflate_binary_grid(self.inflated_grid, 1) & (~self.inflated_grid)
        ring2 = _inflate_binary_grid(self.inflated_grid, 2) & (~self.inflated_grid) & (~ring1)
        self.traversal_cost = np.ones((self.rows, self.cols), dtype=np.float64)
        self.traversal_cost[ring1] = 1.0 + cfg.COSTMAP_SOFT_WALL_PENALTY_1
        self.traversal_cost[ring2] = 1.0 + cfg.COSTMAP_SOFT_WALL_PENALTY_2
        self.inflated_flat: List[bool] = self.inflated_grid.ravel().tolist()
        self.traversal_cost_flat: List[float] = self.traversal_cost.ravel().tolist()

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        c = int(math.floor(x / self.resolution))
        r = int(math.floor(y / self.resolution))
        return max(0, min(self.rows - 1, r)), max(0, min(self.cols - 1, c))

    def grid_to_world(self, row: int, col: int) -> Tuple[float, float]:
        return float((col + 0.5) * self.resolution), float((row + 0.5) * self.resolution)

    def is_free(
        self,
        row: int,
        col: int,
        extra_blocked: Optional[np.ndarray] = None,
    ) -> bool:
        if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
            return False
        if self.inflated_grid[row, col]:
            return False
        if extra_blocked is not None and extra_blocked[row, col]:
            return False
        return True

    def nearest_free_cell(
        self,
        row: int,
        col: int,
        extra_blocked: Optional[np.ndarray] = None,
        max_radius: int = cfg.COSTMAP_SNAP_MAX_RADIUS,
    ) -> Optional[Tuple[int, int]]:
        """Snap a slightly occluded start/goal cell to the closest Euclidean free cell."""
        if self.is_free(row, col, extra_blocked):
            return (row, col)
        best: Optional[Tuple[int, int]] = None
        best_d2 = float("inf")
        for rad in range(1, max_radius + 1):
            if best is not None and (rad * rad) >= best_d2:
                break
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if max(abs(dr), abs(dc)) != rad:
                        continue
                    nr, nc = row + dr, col + dc
                    if self.is_free(nr, nc, extra_blocked):
                        d2 = dr * dr + dc * dc
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (nr, nc)
        return best


class LocalCostmap:
    """
    Dynamic Local Costmap constructed EXCLUSIVELY from LiDAR hit points.
    Tracks decaying dynamic hits for Re-planning and estimates moving cluster
    velocities via 2-frame EMA tracking (zero ground-truth access).
    """

    def __init__(
        self,
        global_costmap: GlobalCostmap,
        ttl: float = cfg.LOCAL_COSTMAP_TTL,
        inflation_radius: float = cfg.ROBOT_RADIUS + cfg.LOCAL_INFLATION_MARGIN,
    ) -> None:
        self.global_costmap = global_costmap
        self.rows = global_costmap.rows
        self.cols = global_costmap.cols
        self.resolution = global_costmap.resolution
        self.ttl = float(ttl)
        self.inflation_cells = int(math.ceil(inflation_radius / self.resolution))

        self._last_hit_time = np.full((self.rows, self.cols), -1e9, dtype=np.float64)
        self._persist_hits = np.zeros((self.rows, self.cols), dtype=np.int16)
        self._persist_decay_tick: int = 0
        self._latest_hits: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._static_hits: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._tracked_clusters: List[TrackedLidarCluster] = []
        self._sim_time: float = 0.0

    def update_from_lidar(
        self,
        hit_points_world: np.ndarray,
        sim_time: float,
        robot_xy: Optional[Tuple[float, float]] = None,
    ) -> None:
        """Ingest ONLY noisy LiDAR hit points (N, 2) at current sim_time."""
        dt = sim_time - self._sim_time
        if dt < 0.0:
            self._last_hit_time.fill(-1e9)
            self._tracked_clusters.clear()
            dt = cfg.DT
        self._sim_time = float(sim_time)
        self._latest_hits = (
            hit_points_world.copy()
            if hit_points_world is not None and len(hit_points_world) > 0
            else np.empty((0, 2), dtype=np.float64)
        )
        if self._latest_hits.size == 0:
            self._static_hits = np.empty((0, 2), dtype=np.float64)
            self._tracked_clusters.clear()
            return

        cols = np.floor(self._latest_hits[:, 0] / self.resolution).astype(np.int32)
        rows = np.floor(self._latest_hits[:, 1] / self.resolution).astype(np.int32)
        valid = (rows >= 0) & (rows < self.rows) & (cols >= 0) & (cols < self.cols)
        self._persist_decay_tick += 1
        if (self._persist_decay_tick & 3) == 0:
            stale = (self._sim_time - self._last_hit_time) > 0.40
            self._persist_hits[stale] = 0
        rv = rows[valid]
        cv = cols[valid]
        self._last_hit_time[rv, cv] = self._sim_time
        self._persist_hits[rv, cv] = np.minimum(self._persist_hits[rv, cv] + 1, 100)

        is_static = np.ones(len(self._latest_hits), dtype=bool)
        is_static[valid] = self.global_costmap.raw_static_margin_grid[rows[valid], cols[valid]]
        self._static_hits = self._latest_hits[is_static]
        dyn_hits = self._latest_hits[~is_static]
        self._update_dynamic_clusters(dyn_hits, max(dt, 1e-3), robot_xy)

    def _update_dynamic_clusters(
        self,
        dyn_hits: np.ndarray,
        dt: float,
        robot_xy: Optional[Tuple[float, float]],
    ) -> None:
        """Cluster dynamic LiDAR hits and estimate velocity via 2-frame EMA tracking."""
        if len(dyn_hits) == 0:
            self._tracked_clusters.clear()
            return

        n = len(dyn_hits)
        hx = dyn_hits[:, 0]
        hy = dyn_hits[:, 1]
        d2_mat = (hx[:, None] - hx[None, :]) ** 2 + (hy[:, None] - hy[None, :]) ** 2
        link_d2 = cfg.LIDAR_CLUSTER_LINK_DIST ** 2
        max_seed_d2 = (cfg.LIDAR_CLUSTER_MAX_SPREAD * 1.35) ** 2
        adj_mask = d2_mat <= link_d2
        seed_mask = d2_mat <= max_seed_d2

        visited = np.zeros(n, dtype=bool)
        raw_clusters: List[Tuple[float, float, float]] = []

        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True
            allowed = seed_mask[i]
            queue = [i]
            members = [i]
            while queue:
                cur = queue.pop()
                nbrs = np.flatnonzero((~visited) & adj_mask[cur] & allowed)
                if nbrs.size:
                    visited[nbrs] = True
                    nlist = nbrs.tolist()
                    queue.extend(nlist)
                    members.extend(nlist)

            px_m = hx[members]
            py_m = hy[members]
            cx = float(np.mean(px_m))
            cy = float(np.mean(py_m))
            spread = float(np.max(np.hypot(px_m - cx, py_m - cy))) if len(members) > 1 else 0.0

            if robot_xy is not None:
                rx, ry = robot_xy
                rd = math.hypot(cx - rx, cy - ry)
                if rd > 1e-4:
                    cx += (cx - rx) / rd * cfg.LIDAR_CLUSTER_DEPTH_OFFSET
                    cy += (cy - ry) / rd * cfg.LIDAR_CLUSTER_DEPTH_OFFSET

            radius = min(cfg.LIDAR_CLUSTER_MAX_SPREAD, max(cfg.LIDAR_CLUSTER_MIN_RADIUS, spread + 0.04))
            raw_clusters.append((cx, cy, radius))

        new_tracked: List[TrackedLidarCluster] = []
        used_prev = set()
        for cx, cy, radius in raw_clusters:
            best_j = -1
            best_d = cfg.LIDAR_CLUSTER_MATCH_DIST
            for j, prev in enumerate(self._tracked_clusters):
                if j in used_prev:
                    continue
                d = math.hypot(cx - prev.cx, cy - prev.cy)
                if d < best_d:
                    best_d = d
                    best_j = j

            if best_j >= 0:
                used_prev.add(best_j)
                prev = self._tracked_clusters[best_j]
                inst_vx = (cx - prev.cx) / dt
                inst_vy = (cy - prev.cy) / dt
                spd = math.hypot(inst_vx, inst_vy)
                if spd > cfg.LIDAR_CLUSTER_MAX_SPEED:
                    scale = cfg.LIDAR_CLUSTER_MAX_SPEED / spd
                    inst_vx *= scale
                    inst_vy *= scale
                a = cfg.LIDAR_CLUSTER_VEL_ALPHA
                vx = (1.0 - a) * prev.vx + a * inst_vx
                vy = (1.0 - a) * prev.vy + a * inst_vy
                new_tracked.append(TrackedLidarCluster(cx, cy, vx, vy, radius, prev.age_ticks + 1))
            else:
                new_tracked.append(TrackedLidarCluster(cx, cy, 0.0, 0.0, radius, 1))

        self._tracked_clusters = new_tracked

    def get_lidar_obstacle_points(self) -> np.ndarray:
        return self._latest_hits

    def get_static_lidar_points(self) -> np.ndarray:
        return self._static_hits

    def get_tracked_dynamic_clusters(self) -> List[TrackedLidarCluster]:
        return list(self._tracked_clusters)

    def get_inflated_dynamic_grid(
        self,
        exclude_near_xy: Optional[Tuple[float, float]] = None,
        persistent_only: bool = False,
    ) -> np.ndarray:
        """Build inflated boolean grid of active non-static LiDAR detections for Re-planning."""
        age = self._sim_time - self._last_hit_time
        if persistent_only:
            active = (age >= 0.0) & (age <= cfg.LOCAL_CONGESTION_FRESH_TTL) & (
                self._persist_hits >= cfg.LOCAL_PERSISTENT_BLOCK_TICKS
            )
            inf_cells = max(1, self.inflation_cells - 1)
        else:
            active = (age >= 0.0) & (age <= self.ttl)
            inf_cells = self.inflation_cells
        dynamic_only = active & (~self.global_costmap.raw_static_margin_grid)
        inflated = _inflate_binary_grid(dynamic_only, inf_cells)

        if exclude_near_xy is not None:
            rr, rc = self.global_costmap.world_to_grid(exclude_near_xy[0], exclude_near_xy[1])
            pad = cfg.LOCAL_ROBOT_CLEAR_CELLS
            inflated[max(0, rr - pad) : min(self.rows, rr + pad + 1), max(0, rc - pad) : min(self.cols, rc + pad + 1)] = False
        return inflated

    def get_congestion_cost_grid(self, exclude_near_xy: Optional[Tuple[float, float]] = None) -> np.ndarray:
        """
        Build a soft LiDAR-only congestion traversal penalty grid (>= 0.0 everywhere, preserving
        A* heuristic admissibility!) so Re-planning routes around crowded corridors onto empty
        parallel aisles instead of sealing all aisles with ghost walls!
        """
        age = self._sim_time - self._last_hit_time
        non_static = ~self.global_costmap.raw_static_margin_grid
        fresh = (age >= 0.0) & (age <= cfg.LOCAL_CONGESTION_FRESH_TTL) & non_static
        fading = (age > cfg.LOCAL_CONGESTION_FRESH_TTL) & (age <= cfg.LOCAL_CONGESTION_FADE_TTL) & non_static

        cost = np.zeros((self.rows, self.cols), dtype=np.float64)
        if np.any(fading):
            fade_inf = _inflate_binary_grid(fading, max(1, self.inflation_cells - 1))
            cost[fade_inf] = cfg.LOCAL_CONGESTION_FADE_COST
        if np.any(fresh):
            fresh_core = _inflate_binary_grid(fresh, max(1, self.inflation_cells - 1))
            fresh_halo = _inflate_binary_grid(fresh, self.inflation_cells)
            cost[fresh_halo] = np.maximum(cost[fresh_halo], cfg.LOCAL_CONGESTION_FRESH_COST * 0.45)
            cost[fresh_core] = cfg.LOCAL_CONGESTION_FRESH_COST

        if exclude_near_xy is not None:
            rr, rc = self.global_costmap.world_to_grid(exclude_near_xy[0], exclude_near_xy[1])
            pad = cfg.LOCAL_ROBOT_CLEAR_CELLS
            cost[max(0, rr - pad) : min(self.rows, rr + pad + 1), max(0, rc - pad) : min(self.cols, rc + pad + 1)] = 0.0
        return cost

    def reset(self) -> None:
        self._last_hit_time.fill(-1e9)
        self._persist_hits.fill(0)
        self._latest_hits = np.empty((0, 2), dtype=np.float64)
        self._static_hits = np.empty((0, 2), dtype=np.float64)
        self._tracked_clusters.clear()
        self._sim_time = 0.0
