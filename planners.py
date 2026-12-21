"""
planners.py — Global Planners (A*, Dijkstra), Sliding Lookahead, Vectorized DWA,
and Integrated Global-Local Navigator with Automatic Re-planning (> 2 s).

STRICT SENSOR ISOLATION:
  This module NEVER imports `environment.py` or reads ground-truth pedestrian
  positions. All local dynamic obstacle avoidance, closing-rate estimation,
  and re-planning rely EXCLUSIVELY on noisy LiDAR hit points.

COURSE FORMULA FIDELITY:
  - A*:       f(n) = g(n) + h(n), 8-connected grid, admissible Euclidean h(n)
  - Dijkstra: f(n) = g(n) (h(n) = 0), 8-connected uniform-cost search
  - DWA:      V_d = V_s intersect [v +/- a_max*dt, w +/- dw_max*dt] (exact 1-step DT)
              G(v, w) = alpha*heading(v, w) + beta*dist(v, w) + gamma*vel(v, w)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import heapq
import math
import time
import numpy as np

import config as cfg
from costmap import GlobalCostmap, LocalCostmap, TrackedLidarCluster
from kinematics import normalize_angle
from kinematics_omni import FRONT_OFFSET


# 8-connected neighbor moves: (dr, dc, step_cost)
_NEIGHBORS_8: Tuple[Tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0)),
)


@dataclass
class GlobalPlanResult:
    algorithm: str
    path: List[Tuple[float, float]]
    nodes_expanded: int
    planning_time_ms: float
    success: bool
    explored: Optional[np.ndarray] = None   # (rows, cols) bool: các ô đã duyệt (để hiển thị A* vs Dijkstra)


class GridSearchPlanner:
    """Base 8-connected C-space grid planner (flat 1D arrays + soft corridor centering + LOS smoothing)."""

    algorithm_name: str = "BASE"
    use_heuristic: bool = False

    def __init__(self, costmap: GlobalCostmap) -> None:
        self.costmap = costmap

    def _heuristic(self, r: int, c: int, gr: int, gc: int) -> float:
        raise NotImplementedError

    @staticmethod
    def _los_clear(
        r0: int,
        c0: int,
        r1: int,
        c1: int,
        cols: int,
        blocked_flat: List[bool],
        cost_flat: List[float],
        max_cost: float,
    ) -> bool:
        """Exact Bresenham Line-of-Sight check on C-space preventing wall grazing or corner cuts."""
        dr = abs(r1 - r0)
        dc = abs(c1 - c0)
        sr = 1 if r0 < r1 else -1
        sc = 1 if c0 < c1 else -1
        err = dr - dc
        r, c = r0, c0
        while True:
            idx = r * cols + c
            if blocked_flat[idx] or cost_flat[idx] > max_cost:
                return False
            if r == r1 and c == c1:
                return True
            prev_r, prev_c = r, c
            e2 = err + err
            if e2 > -dc:
                err -= dc
                r += sr
            if e2 < dr:
                err += dr
                c += sc
            # Diagonal step anti-corner-cutting check
            if r != prev_r and c != prev_c:
                if blocked_flat[r * cols + prev_c] or blocked_flat[prev_r * cols + c]:
                    return False

    def _smooth_path_cells(
        self,
        cells: List[Tuple[int, int]],
        blocked_flat: List[bool],
        cost_flat: List[float],
        cols: int,
    ) -> List[Tuple[int, int]]:
        """Deterministic Line-of-Sight shortcutting (<=5 cells/segment) to remove 8-connected zig-zags."""
        n = len(cells)
        if n <= 2:
            return cells
        smoothed: List[Tuple[int, int]] = [cells[0]]
        i = 0
        while i < n - 1:
            r0, c0 = cells[i]
            c0_cost = cost_flat[r0 * cols + c0]
            max_j = min(n - 1, i + 5)
            chosen = i + 1
            for j in range(max_j, i + 1, -1):
                r1, c1 = cells[j]
                allowed_cost = max(c0_cost, cost_flat[r1 * cols + c1]) + 0.05
                if self._los_clear(r0, c0, r1, c1, cols, blocked_flat, cost_flat, allowed_cost):
                    chosen = j
                    break
            smoothed.append(cells[chosen])
            i = chosen
        return smoothed

    def plan(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        extra_blocked: Optional[np.ndarray] = None,
        extra_cost: Optional[np.ndarray] = None,
    ) -> GlobalPlanResult:
        t0 = time.perf_counter()

        sr, sc = self.costmap.world_to_grid(start_xy[0], start_xy[1])
        gr, gc = self.costmap.world_to_grid(goal_xy[0], goal_xy[1])

        start_cell = self.costmap.nearest_free_cell(sr, sc, extra_blocked=extra_blocked)
        goal_cell = self.costmap.nearest_free_cell(gr, gc, extra_blocked=extra_blocked)

        if start_cell is None or goal_cell is None:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return GlobalPlanResult(self.algorithm_name, [], 0, dt_ms, False)

        sr, sc = start_cell
        gr, gc = goal_cell

        if (sr, sc) == (gr, gc):
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return GlobalPlanResult(
                self.algorithm_name,
                [self.costmap.grid_to_world(gr, gc)],
                1,
                dt_ms,
                True,
            )

        rows, cols = self.costmap.rows, self.costmap.cols
        size = rows * cols
        if extra_blocked is None:
            blocked_flat = self.costmap.inflated_flat
        else:
            blocked_flat = (self.costmap.inflated_grid | extra_blocked).ravel().tolist()
        if extra_cost is None:
            cost_flat = self.costmap.traversal_cost_flat
        else:
            # Extra dynamic congestion cost >= 0.0 everywhere -> preserves A* heuristic admissibility!
            cost_flat = (self.costmap.traversal_cost + np.maximum(extra_cost, 0.0)).ravel().tolist()

        inf = float("inf")
        g_score = [inf] * size
        parent = [-1] * size
        closed = bytearray(size)

        start_idx = sr * cols + sc
        goal_idx = gr * cols + gc
        g_score[start_idx] = 0.0

        use_h = self.use_heuristic
        hypot = math.hypot
        heappush = heapq.heappush
        heappop = heapq.heappop

        h0 = hypot(gr - sr, gc - sc) if use_h else 0.0
        open_heap: List[Tuple[float, float, int]] = [(h0, 0.0, start_idx)]
        nodes_expanded = 0

        while open_heap:
            _, cur_g, idx = heappop(open_heap)
            if closed[idx]:
                continue
            closed[idx] = 1
            nodes_expanded += 1

            if idx == goal_idx:
                path_cells: List[Tuple[int, int]] = []
                cur = idx
                while cur != -1:
                    path_cells.append((cur // cols, cur % cols))
                    cur = parent[cur]
                path_cells.reverse()
                path_cells = self._smooth_path_cells(path_cells, blocked_flat, cost_flat, cols)
                raw_world = [self.costmap.grid_to_world(pr, pc) for pr, pc in path_cells]
                # Preserve exact goal position ONLY when the clicked cell itself was directly free
                raw_gr, raw_gc = self.costmap.world_to_grid(goal_xy[0], goal_xy[1])
                if self.costmap.is_free(raw_gr, raw_gc, extra_blocked=extra_blocked):
                    raw_world[-1] = (float(goal_xy[0]), float(goal_xy[1]))
                # Densify smoothed LOS polyline every ~0.25m so LookaheadTracker slides with zero vertex jumps!
                world_path: List[Tuple[float, float]] = [raw_world[0]]
                for k_seg in range(len(raw_world) - 1):
                    x0, y0 = raw_world[k_seg]
                    x1, y1 = raw_world[k_seg + 1]
                    seg_d = math.hypot(x1 - x0, y1 - y0)
                    n_sub = max(1, int(math.ceil(seg_d / 0.25)))
                    for s_i in range(1, n_sub + 1):
                        u = s_i / n_sub
                        world_path.append((x0 + u * (x1 - x0), y0 + u * (y1 - y0)))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                explored = np.frombuffer(bytes(closed), dtype=np.uint8).reshape(rows, cols).astype(bool)
                return GlobalPlanResult(self.algorithm_name, world_path, nodes_expanded, dt_ms, True, explored)

            r = idx // cols
            c = idx - r * cols
            for dr, dc, step_cost in _NEIGHBORS_8:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                    continue
                nidx = nr * cols + nc
                if blocked_flat[nidx] or closed[nidx]:
                    continue
                # Prevent diagonal corner cutting around walls/tables
                if dr != 0 and dc != 0:
                    if blocked_flat[nr * cols + c] or blocked_flat[r * cols + nc]:
                        continue
                # Soft corridor-centering edge weight (>= step_cost -> preserves A* heuristic admissibility!)
                tentative_g = cur_g + step_cost * cost_flat[nidx]
                if tentative_g < g_score[nidx]:
                    g_score[nidx] = tentative_g
                    parent[nidx] = idx
                    f_val = tentative_g + (hypot(gr - nr, gc - nc) if use_h else 0.0)
                    heappush(open_heap, (f_val, tentative_g, nidx))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return GlobalPlanResult(self.algorithm_name, [], nodes_expanded, dt_ms, False)


class AStarPlanner(GridSearchPlanner):
    """A* Global Planner: f(n) = g(n) + h(n) with admissible Euclidean heuristic."""

    algorithm_name: str = "A*"
    use_heuristic: bool = True

    def _heuristic(self, r: int, c: int, gr: int, gc: int) -> float:
        return math.hypot(gr - r, gc - c)


class DijkstraPlanner(GridSearchPlanner):
    """Dijkstra Global Planner: Uniform-cost search (h(n) = 0)."""

    algorithm_name: str = "Dijkstra"
    use_heuristic: bool = False

    def _heuristic(self, r: int, c: int, gr: int, gc: int) -> float:
        return 0.0


class LookaheadTracker:
    """
    Computes a sliding Lookahead (carrot) point at arc-length `lookahead_dist`
    ahead of the robot along the current global path polyline.
    """

    def __init__(self, lookahead_dist: float = cfg.LOOKAHEAD_DIST) -> None:
        self.lookahead_dist = float(lookahead_dist)
        self.path: List[Tuple[float, float]] = []
        self.closest_idx: int = 0

    def set_path(self, path: List[Tuple[float, float]]) -> None:
        self.path = list(path)
        self.closest_idx = 0

    def get_lookahead_point(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        if not self.path:
            return None
        if len(self.path) == 1:
            return self.path[0]

        n = len(self.path)
        search_start = max(0, self.closest_idx - cfg.LOOKAHEAD_SEARCH_BACK)
        search_end = min(n, self.closest_idx + cfg.LOOKAHEAD_SEARCH_AHEAD)
        best_i = self.closest_idx
        best_d2 = float("inf")
        for i in range(search_start, search_end):
            px, py = self.path[i]
            d2 = (px - x) ** 2 + (py - y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        if best_d2 > (self.lookahead_dist * 1.5) ** 2:
            for i in range(n):
                px, py = self.path[i]
                d2 = (px - x) ** 2 + (py - y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_i = i
        self.closest_idx = best_i

        accum = 0.0
        for i in range(self.closest_idx, n - 1):
            x0, y0 = self.path[i]
            x1, y1 = self.path[i + 1]
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if accum + seg_len >= self.lookahead_dist and seg_len > 1e-6:
                ratio = (self.lookahead_dist - accum) / seg_len
                return (x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0))
            accum += seg_len

        return self.path[-1]


@dataclass
class DWADecision:
    v_cmd: float
    omega_cmd: float
    best_trajectory: np.ndarray     # (H+1, 2) world points
    blocked: bool                   # True if robot is stalled / in recovery
    min_lidar_clearance: float      # Min clearance (m) along chosen trajectory


class DWAPlanner:
    """
    Vectorized Dynamic Window Approach (DWA) Local Planner.
    Computes obstacle clearance & closing-rate detection EXCLUSIVELY from LiDAR hits.

    Exact 1-step Dynamic Window:
        V_d = V_s intersect [v +/- a_max * dt, w +/- dw_max * dt]
    Fixed-scale Normalized Objective (Chapter 2.2):
        G(v, w) = alpha * heading(v, w) + beta * dist(v, w) + gamma * vel(v, w)
    """

    def __init__(
        self,
        dt: float = cfg.DT,
        predict_time: float = cfg.DWA_PREDICT_TIME,
        sim_dt: float = cfg.DWA_SIM_DT,
        robot_radius: float = cfg.ROBOT_RADIUS,
        safety_margin: float = cfg.DWA_SAFETY_MARGIN,
        wheelbase: float = cfg.ROBOT_WHEELBASE,
    ) -> None:
        self.dt = float(dt)
        self.predict_time = float(predict_time)
        self.sim_dt = float(sim_dt)
        self.horizon_steps = max(3, int(round(self.predict_time / self.sim_dt)))
        # Precompute strided rollout indices for static walls (step 1 + every stride + final -> 0 wall tunneling, 2x faster!)
        chk = list(range(0, self.horizon_steps, max(1, cfg.DWA_ROLLOUT_CHECK_STRIDE)))
        if (self.horizon_steps - 1) not in chk:
            chk.append(self.horizon_steps - 1)
        self._check_idx = np.array(chk, dtype=np.int32)
        self._full_times = np.arange(1, self.horizon_steps + 1, dtype=np.float64) * self.sim_dt

        self.robot_radius = float(robot_radius)
        self.safety_margin = float(safety_margin)
        self.wheelbase = float(wheelbase)

        self.v_max = cfg.ROBOT_MAX_SPEED
        self.v_min = cfg.ROBOT_MIN_SPEED
        self.w_max = cfg.ROBOT_MAX_YAW_RATE
        self.a_max = cfg.ROBOT_MAX_ACCEL
        self.dw_max = cfg.ROBOT_MAX_DYAW_RATE

        self.alpha = cfg.DWA_WEIGHT_HEADING
        self.beta = cfg.DWA_WEIGHT_CLEARANCE
        self.gamma = cfg.DWA_WEIGHT_VELOCITY
        self.clearance_cap = cfg.DWA_CLEARANCE_CAP

        # LiDAR-only internal state (closing-rate filter & recovery turn hysteresis)
        self._prev_frontal_min: Optional[float] = None
        self._closing_hold_ticks: int = 0
        self._recovery_turn_dir: Optional[float] = None
        self.last_candidates: np.ndarray = np.empty((0, 0, 2), dtype=np.float64)

    def reset_state(self) -> None:
        self._prev_frontal_min = None
        self._closing_hold_ticks = 0
        self._recovery_turn_dir = None

    def compute_dynamic_window(self, v_cur: float, w_cur: float) -> Tuple[float, float, float, float]:
        """Exact 1-step dynamic window V_d = V_s intersect [v +/- a_max*dt, w +/- dw_max*dt]."""
        v_lo = max(self.v_min, v_cur - self.a_max * self.dt)
        v_hi = min(self.v_max, v_cur + self.a_max * self.dt)
        w_lo = max(-self.w_max, w_cur - self.dw_max * self.dt)
        w_hi = min(self.w_max, w_cur + self.dw_max * self.dt)
        return (v_lo, v_hi, w_lo, w_hi)

    def _rollout_trajectories(
        self,
        x: float,
        y: float,
        theta: float,
        v_grid: np.ndarray,
        w_grid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Vectorized differential-drive rollout for K candidate (v, w) pairs.
        Uses `sim_dt == DT` so simulated kinematics match execution identically.
        """
        k = len(v_grid)
        h = self.horizon_steps
        trajs = np.empty((k, h + 1, 2), dtype=np.float64)
        cur_x = np.full(k, x, dtype=np.float64)
        cur_y = np.full(k, y, dtype=np.float64)
        cur_th = np.full(k, theta, dtype=np.float64)
        trajs[:, 0, 0] = cur_x
        trajs[:, 0, 1] = cur_y

        v_dt = v_grid * self.sim_dt
        w_dt = w_grid * self.sim_dt
        for step in range(1, h + 1):
            cur_x = cur_x + v_dt * np.cos(cur_th)
            cur_y = cur_y + v_dt * np.sin(cur_th)
            cur_th = cur_th + w_dt
            trajs[:, step, 0] = cur_x
            trajs[:, step, 1] = cur_y

        cur_th = (cur_th + math.pi) % (2.0 * math.pi) - math.pi
        return trajs, cur_th

    def _detect_frontal_state(
        self,
        x: float,
        y: float,
        theta: float,
        v_cur: float,
        local_obs: np.ndarray,
        dynamic_clusters: Optional[List[TrackedLidarCluster]] = None,
    ) -> Tuple[bool, bool]:
        """
        Purely from LiDAR data (static hits + tracked dynamic LiDAR clusters), detect:
          - frontal_obs: any LiDAR obstacle inside frontal cone within DWA_FRONTAL_DIST
          - closing_obs: obstacle closing toward robot (from cluster velocity or range delta)
        """
        pts_list = []
        rad_list = []
        if len(local_obs) > 0:
            pts_list.append(local_obs)
            rad_list.append(np.zeros(len(local_obs), dtype=np.float64))
        closing_cluster = False
        if dynamic_clusters:
            cl_pts = []
            cl_rads = []
            fov_rad = math.radians(cfg.DWA_FRONTAL_FOV_DEG)
            for cl in dynamic_clusters:
                dx = cl.cx - x
                dy = cl.cy - y
                dist = math.hypot(dx, dy)
                if dist < cfg.DWA_FRONTAL_DIST + cl.radius:
                    cl_pts.append([cl.cx, cl.cy])
                    cl_rads.append(cl.radius)
                    ang = normalize_angle(math.atan2(dy, dx) - theta)
                    if abs(ang) < fov_rad and cl.age_ticks >= cfg.LIDAR_CLUSTER_MIN_TRACK_TICKS:
                        # Radial closing speed of cluster along line-of-sight toward robot
                        radial_closing = -(cl.vx * dx + cl.vy * dy) / max(dist, 1e-6)
                        if radial_closing > cfg.DWA_CLOSING_VEL_THRESH:
                            closing_cluster = True
            if cl_pts:
                pts_list.append(np.array(cl_pts, dtype=np.float64))
                rad_list.append(np.array(cl_rads, dtype=np.float64))

        if not pts_list:
            self._prev_frontal_min = None
            self._closing_hold_ticks = max(0, self._closing_hold_ticks - 1)
            return False, (self._closing_hold_ticks > 0)

        all_pts = np.vstack(pts_list)
        all_rads = np.concatenate(rad_list)
        dx_o = all_pts[:, 0] - x
        dy_o = all_pts[:, 1] - y
        ang_o = (np.arctan2(dy_o, dx_o) - theta + math.pi) % (2.0 * math.pi) - math.pi
        dist_o = np.maximum(0.0, np.hypot(dx_o, dy_o) - all_rads)

        fov_rad = math.radians(cfg.DWA_FRONTAL_FOV_DEG)
        frontal_mask = (np.abs(ang_o) < fov_rad) & (dist_o < cfg.DWA_FRONTAL_DIST)
        if not np.any(frontal_mask):
            self._prev_frontal_min = None
            self._closing_hold_ticks = max(0, self._closing_hold_ticks - 1)
            return False, closing_cluster

        frontal_min = float(np.min(dist_o[frontal_mask]))
        closing_now = closing_cluster
        if self._prev_frontal_min is not None:
            closing_rate = (self._prev_frontal_min - frontal_min) / max(self.dt, 1e-6)
            if closing_rate > (max(0.0, v_cur) + cfg.DWA_CLOSING_VEL_THRESH):
                closing_now = True
        self._prev_frontal_min = frontal_min
        if closing_now:
            self._closing_hold_ticks = 10
        else:
            self._closing_hold_ticks = max(0, self._closing_hold_ticks - 1)
        return True, (closing_now or self._closing_hold_ticks > 0)

    def compute_velocity(
        self,
        pose: Tuple[float, float, float],
        vel: Tuple[float, float],
        lookahead_xy: Tuple[float, float],
        final_goal_xy: Tuple[float, float],
        lidar_hits_world: np.ndarray,
        dynamic_clusters: Optional[List[TrackedLidarCluster]] = None,
        v_max_override: Optional[float] = None,
    ) -> DWADecision:
        """Select optimal (v, omega) strictly inside V_d using ONLY LiDAR data."""
        x, y, theta = pose
        self.last_candidates = np.empty((0, 0, 2), dtype=np.float64)
        v_cur, w_cur = vel
        lx, ly = lookahead_xy
        gx, gy = final_goal_xy

        v_lo, v_hi, w_lo, w_hi = self.compute_dynamic_window(v_cur, w_cur)

        dist_to_final = math.hypot(gx - x, gy - y)
        if dist_to_final <= cfg.GOAL_TOLERANCE:
            v_stop = float(np.clip(0.0, v_lo, v_hi))
            w_stop = float(np.clip(0.0, w_lo, w_hi))
            stay = np.tile(np.array([x, y]), (self.horizon_steps + 1, 1))
            self._recovery_turn_dir = None
            return DWADecision(v_stop, w_stop, stay, False, self.clearance_cap)

        eff_v_max = self.v_max if v_max_override is None else min(self.v_max, v_max_override)
        if dist_to_final < cfg.GOAL_SLOWDOWN_DIST:
            eff_v_max = min(eff_v_max, max(cfg.GOAL_SLOWDOWN_MIN_V, dist_to_final * 0.95))

        # When yielding/holding (v_max_override <= 0.01), decelerate cleanly to 0.0 — never reverse blindly!
        holding = v_max_override is not None and v_max_override <= 0.01
        if holding:
            v_hold = float(np.clip(0.0, v_lo, v_hi))
            vs = np.array([v_hold], dtype=np.float64)
        else:
            sample_v_hi = max(v_lo, min(v_hi, eff_v_max))
            vs = np.linspace(v_lo, sample_v_hi, cfg.DWA_V_SAMPLES)
            if v_lo <= 0.0 <= sample_v_hi:
                vs = np.unique(np.append(vs, 0.0))

        ws = np.linspace(w_lo, w_hi, cfg.DWA_W_SAMPLES)
        if w_lo <= 0.0 <= w_hi:
            ws = np.unique(np.append(ws, 0.0))

        vv, ww = np.meshgrid(vs, ws, indexing="ij")
        v_flat = vv.ravel()
        w_flat = ww.ravel()

        half_l = 0.5 * self.wheelbase
        wheel_ok = (np.abs(v_flat - half_l * w_flat) <= self.v_max + 1e-6) & (
            np.abs(v_flat + half_l * w_flat) <= self.v_max + 1e-6
        )
        if np.any(wheel_ok):
            v_flat = v_flat[wheel_ok]
            w_flat = w_flat[wheel_ok]

        # Filter LiDAR hits to local relevance radius
        if lidar_hits_world is not None and len(lidar_hits_world) > 0:
            rel_r = max(self.v_max * self.predict_time + self.clearance_cap + self.robot_radius + 0.5, cfg.DWA_FRONTAL_DIST + 0.5)
            d2_robot = (lidar_hits_world[:, 0] - x) ** 2 + (lidar_hits_world[:, 1] - y) ** 2
            in_range = d2_robot <= rel_r * rel_r
            local_obs = lidar_hits_world[in_range]
            d2_local = d2_robot[in_range]
        else:
            local_obs = np.empty((0, 2), dtype=np.float64)
            d2_local = np.empty(0, dtype=np.float64)

        frontal_obs, closing_obs = self._detect_frontal_state(
            x, y, theta, v_cur, local_obs, dynamic_clusters=dynamic_clusters
        )

        trajs, theta_end = self._rollout_trajectories(x, y, theta, v_flat, w_flat)
        future_pts = trajs[:, 1:, :]  # (K, H, 2)
        check_pts = future_pts[:, self._check_idx, :]  # (K, S, 2)
        k_cnt, s_cnt, _ = check_pts.shape

        # 1. BLAS-accelerated Static + instantaneous LiDAR point clearance (0 4D tensor allocs, single sqrt!)
        if len(local_obs) > 0:
            cur_min_clr = float(math.sqrt(max(float(np.min(d2_local)), 0.0))) - self.robot_radius
            # Keep ALL hits within DWA_OBS_DEDUP_DIST (1.25 m) 100% exact; deduplicate dense far wall hits!
            if len(local_obs) > 24:
                near_m = d2_local <= (cfg.DWA_OBS_DEDUP_DIST * cfg.DWA_OBS_DEDUP_DIST)
                near_obs = local_obs[near_m]
                far_obs = local_obs[~near_m]
                if len(far_obs) > 12:
                    inv_res = 1.0 / cfg.DWA_OBS_DEDUP_RES
                    keys = (
                        np.floor(far_obs[:, 0] * inv_res).astype(np.int64) * 100003
                        + np.floor(far_obs[:, 1] * inv_res).astype(np.int64)
                    )
                    _, uidx = np.unique(keys, return_index=True)
                    far_obs = far_obs[uidx]
                if len(near_obs) > 0 and len(far_obs) > 0:
                    dwa_obs = np.vstack((near_obs, far_obs))
                else:
                    dwa_obs = near_obs if len(near_obs) > 0 else far_obs
            else:
                dwa_obs = local_obs

            # Fast L2-cache float32 squared distance (zero multi-thread BLAS overhead, zero inner sqrt, <1e-5m exact!)
            px = check_pts[:, :, 0:1].astype(np.float32)
            py = check_pts[:, :, 1:2].astype(np.float32)
            qx = dwa_obs[:, 0].astype(np.float32)[None, None, :]
            qy = dwa_obs[:, 1].astype(np.float32)[None, None, :]
            dx_s = px - qx
            dy_s = py - qy
            min_d2 = np.min(dx_s * dx_s + dy_s * dy_s, axis=(1, 2)).astype(np.float64)
            min_clr_static = np.sqrt(np.maximum(min_d2, 0.0)) - self.robot_radius
        else:
            min_clr_static = np.full(k_cnt, self.clearance_cap, dtype=np.float64)
            cur_min_clr = self.clearance_cap

        # 2. Vectorized Predictive LiDAR-tracked Dynamic Cluster clearance at FULL 0.05s resolution (zero tunneling!)
        min_clr_dyn = np.full(k_cnt, self.clearance_cap + 1.0, dtype=np.float64)
        has_moving_cluster_near = False
        if dynamic_clusters:
            rel_cl = []
            max_reach_d = self.v_max * self.predict_time + cfg.LIDAR_CLUSTER_MAX_SPEED * self.predict_time + 1.2
            for cl in dynamic_clusters:
                dist_cl = math.hypot(cl.cx - x, cl.cy - y)
                if dist_cl > max_reach_d:
                    continue
                use_vel = cl.age_ticks >= cfg.LIDAR_CLUSTER_MIN_TRACK_TICKS
                vx = cl.vx if use_vel else 0.0
                vy = cl.vy if use_vel else 0.0
                if use_vel and math.hypot(vx, vy) > 0.15 and dist_cl < 4.5:
                    has_moving_cluster_near = True
                cur_min_clr = min(cur_min_clr, dist_cl - (self.robot_radius + cl.radius))
                rel_cl.append((cl.cx, cl.cy, vx, vy, cl.radius))
            if rel_cl:
                arr = np.asarray(rel_cl, dtype=np.float32)               # (M, 5)
                t32 = self._full_times.astype(np.float32)                # (H,)
                pred_x = arr[:, 0][None, :] + arr[:, 2][None, :] * t32[:, None]  # (H, M)
                pred_y = arr[:, 1][None, :] + arr[:, 3][None, :] * t32[:, None]  # (H, M)
                cx32 = future_pts[:, :, 0:1].astype(np.float32)          # (K, H, 1)
                cy32 = future_pts[:, :, 1:2].astype(np.float32)          # (K, H, 1)
                dx_c = cx32 - pred_x[None, :, :]                         # (K, H, M)
                dy_c = cy32 - pred_y[None, :, :]                         # (K, H, M)
                min_d2_km = np.min(dx_c * dx_c + dy_c * dy_c, axis=1).astype(np.float64)  # (K, M)
                clr_km = np.sqrt(np.maximum(min_d2_km, 0.0)) - (self.robot_radius + arr[:, 4].astype(np.float64)[None, :])
                min_clr_dyn = np.min(clr_km, axis=1)

        # Admissibility: require standard margin on static hits AND wider margin on moving clusters!
        valid_mask = (min_clr_static >= self.safety_margin) & (
            min_clr_dyn >= (cfg.DWA_DYNAMIC_SAFETY_MARGIN if has_moving_cluster_near else self.safety_margin)
        )

        # Fallback tier 1: relax dynamic margin down to standard safety_margin
        if not np.any(valid_mask):
            min_clr_combined = np.minimum(min_clr_static, min_clr_dyn)
            valid_mask = min_clr_combined >= self.safety_margin
        else:
            min_clr_combined = np.minimum(min_clr_static, min_clr_dyn)

        # Fallback tier 2: allow collision-free trajectories above soft margin (and if already
        # intruded below soft margin, require trajectories that actively widen clearance).
        if not np.any(valid_mask):
            if cur_min_clr >= cfg.DWA_SOFT_MARGIN:
                valid_mask = min_clr_combined >= cfg.DWA_SOFT_MARGIN
            else:
                valid_mask = (min_clr_combined >= cfg.DWA_SOFT_MARGIN) | (min_clr_combined > cur_min_clr + 0.01)

        if not np.any(valid_mask):
            return self._safe_recovery_command(
                pose, (v_lo, v_hi, w_lo, w_hi), lookahead_xy, local_obs, dynamic_clusters, cur_min_clr + self.robot_radius,
                v_max_cap=eff_v_max,
            )

        self._recovery_turn_dir = None

        v_val = v_flat[valid_mask]
        w_val = w_flat[valid_mask]
        trajs_val = trajs[valid_mask]
        th_val = theta_end[valid_mask]
        clr_val = min_clr_combined[valid_mask]

        # 1. Fixed-scale Heading Score in [0, 1]
        d_cur = math.hypot(lx - x, ly - y)
        end_x = trajs_val[:, -1, 0]
        end_y = trajs_val[:, -1, 1]
        d_end = np.hypot(lx - end_x, ly - end_y)
        prog_scale = max(0.50, eff_v_max * self.predict_time)
        prog_score = np.clip(0.5 + (d_cur - d_end) / prog_scale, 0.0, 1.0)

        des_ang = np.arctan2(ly - end_y, lx - end_x)
        ang_err = np.abs((des_ang - th_val + math.pi) % (2.0 * math.pi) - math.pi)
        align_score = (math.pi - ang_err) / math.pi

        init_ang_err = abs(normalize_angle(math.atan2(ly - y, lx - x) - theta))
        if init_ang_err > math.radians(cfg.DWA_ALIGN_TURN_DEG):
            heading_score = 0.25 * prog_score + 0.75 * align_score
        else:
            heading_score = 0.70 * prog_score + 0.30 * align_score

        # 2. Smooth Quadratic Clearance Cushion in [0, 1]
        cap_eff = cfg.DWA_CLEARANCE_CAP_CLOSING if (has_moving_cluster_near or closing_obs) else self.clearance_cap
        deficit = np.clip((cap_eff - clr_val) / max(cap_eff, 1e-6), 0.0, 1.0)
        dist_score = 1.0 - (deficit * deficit)

        # 3. Velocity Score normalized in [0, 1]
        vel_score = np.where(
            v_val >= 0.0,
            np.clip(v_val / max(eff_v_max, 1e-6), 0.0, 1.0),
            -0.30 * np.abs(v_val) / max(abs(self.v_min), 1e-6),
        )
        if init_ang_err > math.radians(cfg.DWA_ALIGN_TURN_DEG):
            vel_score = vel_score * 0.25

        # 4. Bounded Right-Hand Passing Rule — active ONLY while frontal cone is occupied
        right_score = 0.0
        right_weight = 0.0
        if frontal_obs and dist_to_final > 0.9:
            dir_x = (lx - x) / max(d_cur, 1e-6)
            dir_y = (ly - y) / max(d_cur, 1e-6)
            lat_right = (end_x - x) * dir_y - (end_y - y) * dir_x
            fwd_proj = (end_x - x) * dir_x + (end_y - y) * dir_y
            right_score = np.where(
                fwd_proj > 0.0,
                np.clip(lat_right / cfg.DWA_PASS_MAX_OFFSET_M, -0.5, 1.0),
                -0.5,
            )
            right_weight = cfg.DWA_RIGHT_BIAS_CLOSING if (closing_obs or has_moving_cluster_near) else cfg.DWA_RIGHT_BIAS

        dock_factor = 0.45 if (dist_to_final < 0.9 and not has_moving_cluster_near) else 1.0
        beta_eff = self.beta * dock_factor * (1.40 if has_moving_cluster_near else 1.0)
        # Smooth steering during normal cruising & static corridors; zero damping during urgent moving-obstacle avoidance!
        smooth_w = 0.0 if (has_moving_cluster_near or closing_obs) else cfg.DWA_WEIGHT_OMEGA_SMOOTH
        smooth_score = (1.0 - np.abs(w_val - w_cur) / max(2.0 * self.w_max, 1e-6)) if smooth_w > 0.0 else 0.0

        total_score = (
            self.alpha * heading_score
            + beta_eff * dist_score
            + self.gamma * vel_score
            + smooth_w * smooth_score
            + right_weight * right_score
        )

        best_idx = int(np.argmax(total_score))
        # Lưu một phần quỹ đạo ứng viên hợp lệ để vẽ "quạt" DWA trên giao diện
        stride = max(1, len(trajs_val) // 24)
        self.last_candidates = trajs_val[::stride]
        best_v = float(v_val[best_idx])
        best_w = float(w_val[best_idx])
        best_traj = trajs_val[best_idx]
        best_clr = float(clr_val[best_idx])

        stalled = (best_v < 0.05) and (init_ang_err < math.radians(40.0)) and (dist_to_final > 0.6)
        return DWADecision(best_v, best_w, best_traj, stalled, best_clr)

    def _safe_recovery_command(
        self,
        pose: Tuple[float, float, float],
        dw: Tuple[float, float, float, float],
        lookahead_xy: Tuple[float, float],
        local_obs: np.ndarray,
        dynamic_clusters: Optional[List[TrackedLidarCluster]],
        cur_min_dist: float,
        v_max_cap: Optional[float] = None,
    ) -> DWADecision:
        """
        Rate-limited reactive recovery strictly inside V_d with turn-direction hysteresis.
        Uses ONLY LiDAR data: only reverses when backing moves AWAY from the closest
        obstacle and rear LiDAR sector is clear.
        """
        x, y, theta = pose
        v_lo, v_hi, w_lo, w_hi = dw
        lx, ly = lookahead_xy
        stay = np.tile(np.array([x, y]), (self.horizon_steps + 1, 1))

        pts_list = []
        rad_list = []
        if len(local_obs) > 0:
            pts_list.append(local_obs)
            rad_list.append(np.zeros(len(local_obs), dtype=np.float64))
        if dynamic_clusters:
            pts_list.append(np.array([[cl.cx, cl.cy] for cl in dynamic_clusters], dtype=np.float64))
            rad_list.append(np.array([cl.radius for cl in dynamic_clusters], dtype=np.float64))

        if not pts_list:
            ang_err = normalize_angle(math.atan2(ly - y, lx - x) - theta)
            v_cmd = float(np.clip(0.0, v_lo, v_hi))
            w_cmd = float(np.clip(1.6 * ang_err, w_lo, w_hi))
            return DWADecision(v_cmd, w_cmd, stay, True, self.clearance_cap)

        all_obs = np.vstack(pts_list)
        all_rads = np.concatenate(rad_list)
        dx_o = all_obs[:, 0] - x
        dy_o = all_obs[:, 1] - y
        ang_rel = (np.arctan2(dy_o, dx_o) - theta + math.pi) % (2.0 * math.pi) - math.pi
        dist_o = np.maximum(0.0, np.hypot(dx_o, dy_o) - all_rads)

        nearest_idx = int(np.argmin(dist_o))
        nearest_ang = float(ang_rel[nearest_idx])

        # Exact robot-frame R_R swept-body corridor clearance (catches fender/corner obstacles at 45-85 deg!)
        lx_o = dist_o * np.cos(ang_rel)
        ly_o = dist_o * np.sin(ang_rel)
        front_corridor = (lx_o > -0.05) & (lx_o < (self.robot_radius + 0.50)) & (np.abs(ly_o) < (self.robot_radius + 0.14))
        rear_corridor = (lx_o < 0.05) & (lx_o > -(self.robot_radius + cfg.DWA_REAR_SAFE_CLEAR + 0.10)) & (np.abs(ly_o) < (self.robot_radius + 0.12))
        front_clear = not np.any(front_corridor)
        rear_clear = not np.any(rear_corridor)

        # Check purely from tracked LiDAR clusters if a moving obstacle is closing in front
        closing_front = False
        closing_front_min = 9.9
        closing_front_ang = 0.0
        if dynamic_clusters:
            for cl in dynamic_clusters:
                if cl.age_ticks < cfg.LIDAR_CLUSTER_MIN_TRACK_TICKS:
                    continue
                cdx = cl.cx - x
                cdy = cl.cy - y
                cdist = math.hypot(cdx, cdy)
                cang = normalize_angle(math.atan2(cdy, cdx) - theta)
                radial_closing = -(cl.vx * cdx + cl.vy * cdy) / max(cdist, 1e-6)
                surf_d = max(0.0, cdist - cl.radius)
                if abs(cang) < math.radians(55.0) and radial_closing > 0.15 and surf_d < 2.40:
                    closing_front = True
                    if surf_d < closing_front_min:
                        closing_front_min = surf_d
                        closing_front_ang = cang
                    if abs(cang) < math.radians(38.0):
                        front_clear = False

        # Physically sound LiDAR-only escape strictly inside V_d:
        # 1) Closing dynamic obstacle in frontal cone -> pivot consistently away (and step out once nose clears!)
        # 2) Closest obstacle directly ahead (<50 deg) -> back up away if rear swept corridor is clear
        # 3) Closest obstacle off-nose / side / behind (>=50 deg) & front swept corridor clear -> drive FORWARD away!
        # 4) Otherwise -> stop & rotate smoothly toward the freer side
        if closing_front:
            if self._recovery_turn_dir is None:
                if abs(closing_front_ang) > math.radians(10.0):
                    # Turn decisively away from the closing cluster's bearing
                    self._recovery_turn_dir = -1.0 if closing_front_ang > 0.0 else 1.0
                else:
                    left_mask = (ang_rel > 0.0) & (ang_rel < math.radians(120.0))
                    right_mask = (ang_rel < 0.0) & (ang_rel > -math.radians(120.0))
                    left_min = float(np.min(dist_o[left_mask])) if np.any(left_mask) else 9.9
                    right_min = float(np.min(dist_o[right_mask])) if np.any(right_mask) else 9.9
                    self._recovery_turn_dir = 1.0 if (left_min > right_min + 0.20) else -1.0
            if front_clear and abs(closing_front_ang) >= math.radians(38.0):
                v_target = min(self.v_max, 0.85)
            elif rear_clear and closing_front_min < 1.05:
                v_target = cfg.DWA_RECOVERY_REVERSE_V
            else:
                v_target = 0.0
            w_target = self._recovery_turn_dir * cfg.DWA_RECOVERY_TURN_W
        elif abs(nearest_ang) < math.radians(50.0) and rear_clear:
            v_target = cfg.DWA_RECOVERY_REVERSE_V
            w_target = -0.8 if nearest_ang >= 0.0 else 0.8
        elif abs(nearest_ang) >= math.radians(50.0) and front_clear:
            v_target = min(self.v_max, 1.0)
            w_target = -0.6 if nearest_ang > 0.0 else 0.6
        else:
            v_target = 0.0
            if self._recovery_turn_dir is None:
                left_mask = (ang_rel > 0.0) & (ang_rel < math.radians(120.0))
                right_mask = (ang_rel < 0.0) & (ang_rel > -math.radians(120.0))
                left_min = float(np.min(dist_o[left_mask])) if np.any(left_mask) else 9.9
                right_min = float(np.min(dist_o[right_mask])) if np.any(right_mask) else 9.9
                self._recovery_turn_dir = 1.0 if (left_min > right_min + 0.25) else -1.0
            w_target = self._recovery_turn_dir * cfg.DWA_RECOVERY_TURN_W

        # Respect V2V yield/hold speed cap strictly inside recovery too!
        if v_max_cap is not None and v_target > v_max_cap:
            v_target = max(0.0, v_max_cap)

        # Strictly clamp recovery commands inside the 1-step dynamic window V_d
        v_cmd = float(np.clip(v_target, v_lo, v_hi))
        w_cmd = float(np.clip(w_target, w_lo, w_hi))
        return DWADecision(v_cmd, w_cmd, stay, True, max(0.0, cur_min_dist - self.robot_radius))


@dataclass
class OmniDWADecision:
    vx_cmd: float                   # vận tốc mong muốn trong hệ thế giới (m/s)
    vy_cmd: float
    omega_cmd: float                # rad/s
    best_trajectory: np.ndarray     # (H+1, 2) điểm thế giới
    blocked: bool                   # True nếu robot đang kẹt / phải né khẩn cấp
    min_lidar_clearance: float      # khoảng hở nhỏ nhất dọc quỹ đạo đã chọn (m)


class OmniDWAPlanner:
    """
    DWA cho robot omni 3 bánh (holonomic), chỉ dùng dữ liệu LiDAR.

    Robot omni tịnh tiến và quay độc lập, nên:
      - Cửa sổ động (1 bước):  V_d = { v : |v - v_hiện_tại| <= a_max·dt,  |v| <= v_max }
        lấy mẫu lưới (v_x, v_y) trong cửa sổ; quỹ đạo dự đoán là đường thẳng p(t) = p + v·t.
      - Hàm mục tiêu: G(v) = α·hướng(v) + β·khoảng_hở(v) + γ·tốc_độ(v) (+ phạt đổi vận tốc, ưu tiên né bên phải).
      - Hướng mũi robot điều khiển riêng: ω = K·(góc mong muốn - góc mũi), giới hạn trong [ω ± dω_max·dt].
    """

    def __init__(
        self,
        dt: float = cfg.DT,
        predict_time: float = cfg.DWA_PREDICT_TIME,
        sim_dt: float = cfg.DWA_SIM_DT,
        robot_radius: float = cfg.ROBOT_RADIUS,
        safety_margin: float = cfg.DWA_SAFETY_MARGIN,
    ) -> None:
        self.dt = float(dt)
        self.predict_time = float(predict_time)
        self.sim_dt = float(sim_dt)
        self.horizon_steps = max(3, int(round(self.predict_time / self.sim_dt)))
        chk = list(range(0, self.horizon_steps, max(1, cfg.DWA_ROLLOUT_CHECK_STRIDE)))
        if (self.horizon_steps - 1) not in chk:
            chk.append(self.horizon_steps - 1)
        self._check_idx = np.array(chk, dtype=np.int32)
        self._full_times = np.arange(1, self.horizon_steps + 1, dtype=np.float64) * self.sim_dt
        self._all_times = np.arange(0, self.horizon_steps + 1, dtype=np.float64) * self.sim_dt

        self.robot_radius = float(robot_radius)
        self.safety_margin = float(safety_margin)
        self.v_max = cfg.ROBOT_MAX_SPEED
        self.w_max = cfg.ROBOT_MAX_YAW_RATE
        self.a_max = cfg.ROBOT_MAX_ACCEL
        self.dw_max = cfg.ROBOT_MAX_DYAW_RATE

        self.alpha = cfg.DWA_WEIGHT_HEADING
        self.beta = cfg.DWA_WEIGHT_CLEARANCE
        self.gamma = cfg.DWA_WEIGHT_VELOCITY
        self.clearance_cap = cfg.DWA_CLEARANCE_CAP

        self._prev_frontal_min: Optional[float] = None
        self._closing_hold_ticks: int = 0
        self._recovery_side: Optional[float] = None
        self.last_candidates: np.ndarray = np.empty((0, 0, 2), dtype=np.float64)

    def reset_state(self) -> None:
        self._prev_frontal_min = None
        self._closing_hold_ticks = 0
        self._recovery_side = None

    # ------------------------------------------------------------------
    def _limit_velocity(self, vel: Tuple[float, float, float], vx: float, vy: float) -> Tuple[float, float]:
        """Đưa (vx, vy) mong muốn vào cửa sổ động của bước kế tiếp."""
        cvx, cvy = vel[0], vel[1]
        dvx, dvy = vx - cvx, vy - cvy
        dv = math.hypot(dvx, dvy)
        lim = self.a_max * self.dt
        if dv > lim:
            vx, vy = cvx + dvx * lim / dv, cvy + dvy * lim / dv
        sp = math.hypot(vx, vy)
        if sp > self.v_max:
            vx, vy = vx * self.v_max / sp, vy * self.v_max / sp
        return vx, vy

    def heading_command(self, front_angle: float, desired_angle: Optional[float], w_cur: float) -> float:
        """Bộ điều khiển P cho hướng mũi robot, giới hạn |ω| <= ω_max và |Δω| <= dω_max·dt."""
        if desired_angle is None:
            w_t = 0.0
        else:
            w_t = cfg.DWA_HEADING_GAIN * normalize_angle(desired_angle - front_angle)
        w_t = float(np.clip(w_t, -self.w_max, self.w_max))
        dw = self.dw_max * self.dt
        return float(np.clip(w_t, w_cur - dw, w_cur + dw))

    def brake_command(self, pose: Tuple[float, float, float], vel: Tuple[float, float, float]) -> Tuple[float, float, float]:
        vx, vy = self._limit_velocity(vel, 0.0, 0.0)
        w = self.heading_command(normalize_angle(pose[2] + FRONT_OFFSET), None, vel[2])
        return vx, vy, w

    def _desired_front(self, vx: float, vy: float, x: float, y: float, lx: float, ly: float) -> Optional[float]:
        """Mũi robot nhìn theo hướng đang đi; chậm quá thì nhìn về điểm lookahead."""
        if math.hypot(vx, vy) > 0.15:
            return math.atan2(vy, vx)
        if math.hypot(lx - x, ly - y) > 0.4:
            return math.atan2(ly - y, lx - x)
        return None

    # ------------------------------------------------------------------
    def _sample_window(self, vel: Tuple[float, float, float], v_cap: float, holding: bool) -> np.ndarray:
        """Mẫu (vx, vy) trong cửa sổ động: hình tròn tâm v_hiện_tại, bán kính a_max·dt, cắt bởi |v| <= v_cap."""
        cvx, cvy = vel[0], vel[1]
        lim = self.a_max * self.dt
        n = cfg.DWA_VEL_SAMPLES
        g = np.linspace(-lim, lim, n)
        gx, gy = np.meshgrid(cvx + g, cvy + g, indexing="ij")
        cand = np.column_stack((gx.ravel(), gy.ravel()))
        inside = np.hypot(cand[:, 0] - cvx, cand[:, 1] - cvy) <= lim + 1e-9
        cand = cand[inside]
        # Mẫu "phanh gấp" luôn có trong tập ứng viên
        brake = np.array([self._limit_velocity(vel, 0.0, 0.0)])
        cand = np.vstack((cand, brake))
        sp = np.hypot(cand[:, 0], cand[:, 1])
        cap = 0.0 if holding else v_cap
        ok = sp <= cap + 1e-6
        if np.any(ok):
            return cand[ok]
        # Đang nhanh hơn giới hạn: chỉ giữ các mẫu chậm nhất (đang giảm tốc)
        return cand[sp <= sp.min() + 1e-6]

    def _detect_frontal_state(
        self,
        x: float,
        y: float,
        front: float,
        speed: float,
        local_obs: np.ndarray,
        dynamic_clusters: Optional[List[TrackedLidarCluster]] = None,
    ) -> Tuple[bool, bool]:
        """
        Chỉ từ LiDAR: có vật cản trong nón phía trước (theo hướng đi) không, và có vật cản đang lao tới không.
        """
        fov_rad = math.radians(cfg.DWA_FRONTAL_FOV_DEG)
        pts_list = []
        rad_list = []
        if len(local_obs) > 0:
            pts_list.append(local_obs)
            rad_list.append(np.zeros(len(local_obs), dtype=np.float64))
        closing_cluster = False
        if dynamic_clusters:
            cl_pts, cl_rads = [], []
            for cl in dynamic_clusters:
                dx, dy = cl.cx - x, cl.cy - y
                dist = math.hypot(dx, dy)
                if dist < cfg.DWA_FRONTAL_DIST + cl.radius:
                    cl_pts.append([cl.cx, cl.cy])
                    cl_rads.append(cl.radius)
                    ang = normalize_angle(math.atan2(dy, dx) - front)
                    if abs(ang) < fov_rad and cl.age_ticks >= cfg.LIDAR_CLUSTER_MIN_TRACK_TICKS:
                        radial_closing = -(cl.vx * dx + cl.vy * dy) / max(dist, 1e-6)
                        if radial_closing > cfg.DWA_CLOSING_VEL_THRESH:
                            closing_cluster = True
            if cl_pts:
                pts_list.append(np.array(cl_pts, dtype=np.float64))
                rad_list.append(np.array(cl_rads, dtype=np.float64))

        if not pts_list:
            self._prev_frontal_min = None
            self._closing_hold_ticks = max(0, self._closing_hold_ticks - 1)
            return False, (self._closing_hold_ticks > 0)

        all_pts = np.vstack(pts_list)
        all_rads = np.concatenate(rad_list)
        dx_o = all_pts[:, 0] - x
        dy_o = all_pts[:, 1] - y
        ang_o = (np.arctan2(dy_o, dx_o) - front + math.pi) % (2.0 * math.pi) - math.pi
        dist_o = np.maximum(0.0, np.hypot(dx_o, dy_o) - all_rads)
        frontal_mask = (np.abs(ang_o) < fov_rad) & (dist_o < cfg.DWA_FRONTAL_DIST)
        if not np.any(frontal_mask):
            self._prev_frontal_min = None
            self._closing_hold_ticks = max(0, self._closing_hold_ticks - 1)
            return False, closing_cluster

        frontal_min = float(np.min(dist_o[frontal_mask]))
        closing_now = closing_cluster
        if self._prev_frontal_min is not None:
            closing_rate = (self._prev_frontal_min - frontal_min) / max(self.dt, 1e-6)
            if closing_rate > (speed + cfg.DWA_CLOSING_VEL_THRESH):
                closing_now = True
        self._prev_frontal_min = frontal_min
        if closing_now:
            self._closing_hold_ticks = 10
        else:
            self._closing_hold_ticks = max(0, self._closing_hold_ticks - 1)
        return True, (closing_now or self._closing_hold_ticks > 0)

    # ------------------------------------------------------------------
    def compute_velocity(
        self,
        pose: Tuple[float, float, float],
        vel: Tuple[float, float, float],
        lookahead_xy: Tuple[float, float],
        final_goal_xy: Tuple[float, float],
        lidar_hits_world: np.ndarray,
        dynamic_clusters: Optional[List[TrackedLidarCluster]] = None,
        v_max_override: Optional[float] = None,
    ) -> OmniDWADecision:
        """Chọn (vx, vy) tốt nhất trong cửa sổ động và ω cho hướng mũi robot. Chỉ dùng LiDAR."""
        x, y, theta = pose
        front_now = normalize_angle(theta + FRONT_OFFSET)
        self.last_candidates = np.empty((0, 0, 2), dtype=np.float64)
        cvx, cvy, w_cur = vel
        speed = math.hypot(cvx, cvy)
        lx, ly = lookahead_xy
        gx, gy = final_goal_xy

        dist_to_final = math.hypot(gx - x, gy - y)
        if dist_to_final <= cfg.GOAL_TOLERANCE:
            bvx, bvy, bw = self.brake_command(pose, vel)
            stay = np.tile(np.array([x, y]), (self.horizon_steps + 1, 1))
            self._recovery_side = None
            return OmniDWADecision(bvx, bvy, bw, stay, False, self.clearance_cap)

        eff_v_max = self.v_max if v_max_override is None else min(self.v_max, v_max_override)
        if dist_to_final < cfg.GOAL_SLOWDOWN_DIST:
            eff_v_max = min(eff_v_max, max(cfg.GOAL_SLOWDOWN_MIN_V, dist_to_final * 0.95))
        holding = v_max_override is not None and v_max_override <= 0.01

        samples = self._sample_window(vel, eff_v_max, holding)
        vx_flat = samples[:, 0]
        vy_flat = samples[:, 1]

        # Lọc điểm LiDAR trong bán kính liên quan
        if lidar_hits_world is not None and len(lidar_hits_world) > 0:
            rel_r = max(self.v_max * self.predict_time + self.clearance_cap + self.robot_radius + 0.5, cfg.DWA_FRONTAL_DIST + 0.5)
            d2_robot = (lidar_hits_world[:, 0] - x) ** 2 + (lidar_hits_world[:, 1] - y) ** 2
            in_range = d2_robot <= rel_r * rel_r
            local_obs = lidar_hits_world[in_range]
            d2_local = d2_robot[in_range]
        else:
            local_obs = np.empty((0, 2), dtype=np.float64)
            d2_local = np.empty(0, dtype=np.float64)

        d_cur = math.hypot(lx - x, ly - y)
        move_dir = math.atan2(cvy, cvx) if speed > 0.10 else math.atan2(ly - y, lx - x)
        frontal_obs, closing_obs = self._detect_frontal_state(x, y, move_dir, speed, local_obs, dynamic_clusters)

        # Quỹ đạo thẳng: p(t) = p + v·t  -> (K, H+1, 2)
        t_all = self._all_times
        trajs = np.empty((len(vx_flat), self.horizon_steps + 1, 2), dtype=np.float64)
        trajs[:, :, 0] = x + vx_flat[:, None] * t_all[None, :]
        trajs[:, :, 1] = y + vy_flat[:, None] * t_all[None, :]
        future_pts = trajs[:, 1:, :]
        check_pts = future_pts[:, self._check_idx, :]
        k_cnt = len(vx_flat)

        # 1. Khoảng hở tới điểm LiDAR tĩnh
        if len(local_obs) > 0:
            cur_min_clr = float(math.sqrt(max(float(np.min(d2_local)), 0.0))) - self.robot_radius
            if len(local_obs) > 24:
                near_m = d2_local <= (cfg.DWA_OBS_DEDUP_DIST * cfg.DWA_OBS_DEDUP_DIST)
                near_obs = local_obs[near_m]
                far_obs = local_obs[~near_m]
                if len(far_obs) > 12:
                    inv_res = 1.0 / cfg.DWA_OBS_DEDUP_RES
                    keys = (
                        np.floor(far_obs[:, 0] * inv_res).astype(np.int64) * 100003
                        + np.floor(far_obs[:, 1] * inv_res).astype(np.int64)
                    )
                    _, uidx = np.unique(keys, return_index=True)
                    far_obs = far_obs[uidx]
                if len(near_obs) > 0 and len(far_obs) > 0:
                    dwa_obs = np.vstack((near_obs, far_obs))
                else:
                    dwa_obs = near_obs if len(near_obs) > 0 else far_obs
            else:
                dwa_obs = local_obs
            px = check_pts[:, :, 0:1].astype(np.float32)
            py = check_pts[:, :, 1:2].astype(np.float32)
            qx = dwa_obs[:, 0].astype(np.float32)[None, None, :]
            qy = dwa_obs[:, 1].astype(np.float32)[None, None, :]
            dx_s = px - qx
            dy_s = py - qy
            min_d2 = np.min(dx_s * dx_s + dy_s * dy_s, axis=(1, 2)).astype(np.float64)
            min_clr_static = np.sqrt(np.maximum(min_d2, 0.0)) - self.robot_radius
        else:
            min_clr_static = np.full(k_cnt, self.clearance_cap, dtype=np.float64)
            cur_min_clr = self.clearance_cap

        # 2. Khoảng hở tới vật cản động (cụm LiDAR có vận tốc ước lượng), dự đoán theo thời gian
        min_clr_dyn = np.full(k_cnt, self.clearance_cap + 1.0, dtype=np.float64)
        has_moving_cluster_near = False
        if dynamic_clusters:
            rel_cl = []
            max_reach_d = self.v_max * self.predict_time + cfg.LIDAR_CLUSTER_MAX_SPEED * self.predict_time + 1.2
            for cl in dynamic_clusters:
                dist_cl = math.hypot(cl.cx - x, cl.cy - y)
                if dist_cl > max_reach_d:
                    continue
                use_vel = cl.age_ticks >= cfg.LIDAR_CLUSTER_MIN_TRACK_TICKS
                cvx_c = cl.vx if use_vel else 0.0
                cvy_c = cl.vy if use_vel else 0.0
                if use_vel and math.hypot(cvx_c, cvy_c) > 0.15 and dist_cl < 4.5:
                    has_moving_cluster_near = True
                cur_min_clr = min(cur_min_clr, dist_cl - (self.robot_radius + cl.radius))
                rel_cl.append((cl.cx, cl.cy, cvx_c, cvy_c, cl.radius))
            if rel_cl:
                arr = np.asarray(rel_cl, dtype=np.float32)
                t32 = self._full_times.astype(np.float32)
                pred_x = arr[:, 0][None, :] + arr[:, 2][None, :] * t32[:, None]
                pred_y = arr[:, 1][None, :] + arr[:, 3][None, :] * t32[:, None]
                cx32 = future_pts[:, :, 0:1].astype(np.float32)
                cy32 = future_pts[:, :, 1:2].astype(np.float32)
                dx_c = cx32 - pred_x[None, :, :]
                dy_c = cy32 - pred_y[None, :, :]
                min_d2_km = np.min(dx_c * dx_c + dy_c * dy_c, axis=1).astype(np.float64)
                clr_km = np.sqrt(np.maximum(min_d2_km, 0.0)) - (self.robot_radius + arr[:, 4].astype(np.float64)[None, :])
                min_clr_dyn = np.min(clr_km, axis=1)

        min_clr_combined = np.minimum(min_clr_static, min_clr_dyn)
        valid_mask = (min_clr_static >= self.safety_margin) & (
            min_clr_dyn >= (cfg.DWA_DYNAMIC_SAFETY_MARGIN if has_moving_cluster_near else self.safety_margin)
        )
        if not np.any(valid_mask):
            valid_mask = min_clr_combined >= self.safety_margin
        if not np.any(valid_mask):
            if cur_min_clr >= cfg.DWA_SOFT_MARGIN:
                valid_mask = min_clr_combined >= cfg.DWA_SOFT_MARGIN
            else:
                valid_mask = (min_clr_combined >= cfg.DWA_SOFT_MARGIN) | (min_clr_combined > cur_min_clr + 0.01)

        if not np.any(valid_mask):
            return self._safe_recovery_command(
                pose, vel, lookahead_xy, local_obs, dynamic_clusters, cur_min_clr + self.robot_radius, eff_v_max,
            )
        self._recovery_side = None

        vx_val = vx_flat[valid_mask]
        vy_val = vy_flat[valid_mask]
        trajs_val = trajs[valid_mask]
        clr_val = min_clr_combined[valid_mask]
        sp_val = np.hypot(vx_val, vy_val)

        # 1. Điểm hướng: tiến gần lookahead + vận tốc cùng hướng tới lookahead
        end_x = trajs_val[:, -1, 0]
        end_y = trajs_val[:, -1, 1]
        d_end = np.hypot(lx - end_x, ly - end_y)
        prog_scale = max(0.50, eff_v_max * self.predict_time)
        prog_score = np.clip(0.5 + (d_cur - d_end) / prog_scale, 0.0, 1.0)
        if d_cur > 1e-6:
            ux, uy = (lx - x) / d_cur, (ly - y) / d_cur
            cos_al = (vx_val * ux + vy_val * uy) / np.maximum(sp_val, 1e-6)
            align_score = np.where(sp_val > 1e-3, 0.5 * (1.0 + cos_al), 0.5)
        else:
            align_score = np.full(len(vx_val), 0.5)
        heading_score = 0.70 * prog_score + 0.30 * align_score

        # 2. Khoảng hở (đệm bậc hai)
        cap_eff = cfg.DWA_CLEARANCE_CAP_CLOSING if (has_moving_cluster_near or closing_obs) else self.clearance_cap
        deficit = np.clip((cap_eff - clr_val) / max(cap_eff, 1e-6), 0.0, 1.0)
        dist_score = 1.0 - deficit * deficit

        # 3. Tốc độ
        vel_score = np.clip(sp_val / max(eff_v_max, 1e-6), 0.0, 1.0)

        # 4. Ưu tiên né bên phải khi phía trước có vật cản
        right_score = 0.0
        right_weight = 0.0
        if frontal_obs and dist_to_final > 0.9 and d_cur > 1e-6:
            dir_x, dir_y = (lx - x) / d_cur, (ly - y) / d_cur
            lat_right = (end_x - x) * dir_y - (end_y - y) * dir_x
            fwd_proj = (end_x - x) * dir_x + (end_y - y) * dir_y
            right_score = np.where(fwd_proj > 0.0, np.clip(lat_right / cfg.DWA_PASS_MAX_OFFSET_M, -0.5, 1.0), -0.5)
            right_weight = cfg.DWA_RIGHT_BIAS_CLOSING if (closing_obs or has_moving_cluster_near) else cfg.DWA_RIGHT_BIAS

        dock_factor = 0.45 if (dist_to_final < 0.9 and not has_moving_cluster_near) else 1.0
        beta_eff = self.beta * dock_factor * (1.40 if has_moving_cluster_near else 1.0)
        smooth_w = 0.0 if (has_moving_cluster_near or closing_obs) else cfg.DWA_WEIGHT_SMOOTH
        smooth_score = (1.0 - np.hypot(vx_val - cvx, vy_val - cvy) / max(2.0 * self.v_max, 1e-6)) if smooth_w > 0.0 else 0.0

        total_score = (
            self.alpha * heading_score
            + beta_eff * dist_score
            + self.gamma * vel_score
            + smooth_w * smooth_score
            + right_weight * right_score
        )
        best_idx = int(np.argmax(total_score))
        stride = max(1, len(trajs_val) // 24)
        self.last_candidates = trajs_val[::stride]
        bvx = float(vx_val[best_idx])
        bvy = float(vy_val[best_idx])
        best_w = self.heading_command(front_now, self._desired_front(bvx, bvy, x, y, lx, ly), w_cur)
        stalled = (math.hypot(bvx, bvy) < 0.05) and (dist_to_final > 0.6)
        return OmniDWADecision(bvx, bvy, best_w, trajs_val[best_idx], stalled, float(clr_val[best_idx]))

    def _safe_recovery_command(
        self,
        pose: Tuple[float, float, float],
        vel: Tuple[float, float, float],
        lookahead_xy: Tuple[float, float],
        local_obs: np.ndarray,
        dynamic_clusters: Optional[List[TrackedLidarCluster]],
        cur_min_dist: float,
        v_max_cap: float,
    ) -> OmniDWADecision:
        """
        Không còn quỹ đạo an toàn: robot omni lùi/né thẳng ra khỏi vật cản gần nhất (không cần quay đầu).
        Thử lần lượt các hướng thoát quanh hướng "ngược vật cản", chọn hướng đầu tiên có hành lang trống.
        """
        x, y, theta = pose
        lx, ly = lookahead_xy
        stay = np.tile(np.array([x, y]), (self.horizon_steps + 1, 1))
        front_now = normalize_angle(theta + FRONT_OFFSET)

        pts_list, rad_list = [], []
        if len(local_obs) > 0:
            pts_list.append(local_obs)
            rad_list.append(np.zeros(len(local_obs), dtype=np.float64))
        closing_dir: Optional[float] = None
        if dynamic_clusters:
            pts_list.append(np.array([[cl.cx, cl.cy] for cl in dynamic_clusters], dtype=np.float64))
            rad_list.append(np.array([cl.radius for cl in dynamic_clusters], dtype=np.float64))
            best_d = 9.9
            for cl in dynamic_clusters:
                if cl.age_ticks < cfg.LIDAR_CLUSTER_MIN_TRACK_TICKS:
                    continue
                cdx, cdy = cl.cx - x, cl.cy - y
                cdist = math.hypot(cdx, cdy)
                radial_closing = -(cl.vx * cdx + cl.vy * cdy) / max(cdist, 1e-6)
                if radial_closing > 0.15 and cdist - cl.radius < min(best_d, 2.4):
                    best_d = cdist - cl.radius
                    closing_dir = math.atan2(cdy, cdx)

        if not pts_list:
            vx, vy = self._limit_velocity(vel, 0.0, 0.0)
            w = self.heading_command(front_now, math.atan2(ly - y, lx - x), vel[2])
            return OmniDWADecision(vx, vy, w, stay, True, self.clearance_cap)

        all_obs = np.vstack(pts_list)
        all_rads = np.concatenate(rad_list)
        dx_o = all_obs[:, 0] - x
        dy_o = all_obs[:, 1] - y
        dist_o = np.maximum(0.0, np.hypot(dx_o, dy_o) - all_rads)
        nearest = int(np.argmin(dist_o))
        away = math.atan2(-dy_o[nearest], -dx_o[nearest])

        if closing_dir is not None:
            # Người / robot lao tới: bước ngang (vuông góc hướng tới của nó), giữ nguyên một phía
            if self._recovery_side is None:
                goal_side = normalize_angle(math.atan2(ly - y, lx - x) - closing_dir)
                self._recovery_side = -1.0 if goal_side <= 0.0 else 1.0
            base = normalize_angle(closing_dir + self._recovery_side * math.pi / 2.0)
            offsets = (0.0, self._recovery_side * 0.5, -self._recovery_side * 0.5, math.pi / 2.0 * self._recovery_side)
        else:
            base = away
            offsets = (0.0, 0.5, -0.5, 1.0, -1.0)

        reach = self.robot_radius + 0.45
        half_w = self.robot_radius + 0.08
        chosen: Optional[float] = None
        for off in offsets:
            ang = normalize_angle(base + off)
            ca, sa = math.cos(ang), math.sin(ang)
            fwd = dx_o * ca + dy_o * sa
            lat = np.abs(-dx_o * sa + dy_o * ca)
            blocked = np.any((fwd > 0.0) & (fwd < reach + all_rads) & (lat < half_w + all_rads))
            if not blocked:
                chosen = ang
                break

        if chosen is None:
            vx_t, vy_t = 0.0, 0.0
        else:
            sp = min(cfg.DWA_RECOVERY_SPEED, max(0.0, v_max_cap)) if v_max_cap > 0.01 else 0.0
            vx_t, vy_t = sp * math.cos(chosen), sp * math.sin(chosen)
        vx, vy = self._limit_velocity(vel, vx_t, vy_t)
        w = self.heading_command(front_now, None, vel[2])
        return OmniDWADecision(vx, vy, w, stay, True, max(0.0, cur_min_dist - self.robot_radius))


@dataclass
class NavigationStepInfo:
    vx_cmd: float           # lệnh vận tốc trong hệ thế giới (cả hai loại robot)
    vy_cmd: float
    omega_cmd: float
    reached: bool
    lookahead: Optional[Tuple[float, float]]
    best_trajectory: Optional[np.ndarray]
    replanned: bool
    blocked: bool
    status_text: str


class GlobalLocalNavigator:
    """
    Combines switchable A* / Dijkstra global planner, sliding Lookahead tracker,
    LiDAR-only DWA local planner, and automatic Re-planning if blocked > 2.0 s.
    """

    def __init__(
        self,
        global_costmap: GlobalCostmap,
        algorithm: str = "A*",
        robot_kind: Optional[str] = None,
    ) -> None:
        self.global_costmap = global_costmap
        self.local_costmap = LocalCostmap(global_costmap)
        self.astar = AStarPlanner(global_costmap)
        self.dijkstra = DijkstraPlanner(global_costmap)
        self.lookahead = LookaheadTracker()
        self.robot_kind = robot_kind or cfg.ROBOT_KIND
        self.dwa = OmniDWAPlanner() if self.robot_kind == "OMNI" else DWAPlanner()

        self.algorithm: str = "A*" if algorithm.upper() == "A*" else "Dijkstra"
        self.goal: Optional[Tuple[float, float]] = None
        self.current_plan: Optional[GlobalPlanResult] = None
        self.last_lookahead: Optional[Tuple[float, float]] = None
        self.last_trajectory: Optional[np.ndarray] = None
        self.last_status: str = "Idle (Click map to set goal)"

        # Stuck / blocked / oscillation monitor (triggers Re-planning after REPLAN_STUCK_TIME = 2.0 s)
        self._stuck_anchor_xy: Optional[Tuple[float, float]] = None
        self._stuck_anchor_time: float = 0.0
        self._osc_anchor_xy: Optional[Tuple[float, float]] = None
        self._osc_anchor_time: float = 0.0
        self._blocked_accum_s: float = 0.0
        self._last_sim_time: float = 0.0
        self._last_replan_time: float = -1e9
        self.replan_count: int = 0

    def set_robot_kind(self, kind: str) -> None:
        """Đổi loại robot: thay bộ DWA tương ứng (đường đi toàn cục giữ nguyên)."""
        if kind == self.robot_kind:
            return
        self.robot_kind = kind
        self.dwa = OmniDWAPlanner() if kind == "OMNI" else DWAPlanner()

    def _stop_info(self, pose, vel, reached: bool, blocked: bool) -> "NavigationStepInfo":
        """Lệnh phanh về 0 trong giới hạn gia tốc."""
        if self.robot_kind == "OMNI":
            vx, vy, w = self.dwa.brake_command(pose, vel)
        else:
            th = pose[2]
            v = vel[0] * math.cos(th) + vel[1] * math.sin(th)
            v_lo, v_hi, w_lo, w_hi = self.dwa.compute_dynamic_window(v, vel[2])
            vs = float(np.clip(0.0, v_lo, v_hi))
            w = float(np.clip(0.0, w_lo, w_hi))
            vx, vy = vs * math.cos(th), vs * math.sin(th)
        return NavigationStepInfo(vx, vy, w, reached, None, None, False, blocked, self.last_status)

    def _active_planner(self) -> GridSearchPlanner:
        return self.astar if self.algorithm == "A*" else self.dijkstra

    def set_algorithm(
        self,
        algorithm: str,
        current_pose: Optional[Tuple[float, float, float]] = None,
        sim_time: Optional[float] = None,
    ) -> None:
        new_alg = "A*" if algorithm.upper() in ("A*", "ASTAR") else "Dijkstra"
        if new_alg == self.algorithm:
            return
        self.algorithm = new_alg
        t_now = self._last_sim_time if sim_time is None else float(sim_time)
        if self.goal is not None and current_pose is not None:
            self.set_goal((current_pose[0], current_pose[1]), self.goal, sim_time=t_now)

    def toggle_algorithm(
        self,
        current_pose: Optional[Tuple[float, float, float]] = None,
        sim_time: Optional[float] = None,
    ) -> str:
        nxt = "Dijkstra" if self.algorithm == "A*" else "A*"
        self.set_algorithm(nxt, current_pose=current_pose, sim_time=sim_time)
        return self.algorithm

    def preview_plan(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        use_local_costmap: bool = False,
    ) -> GlobalPlanResult:
        """Non-destructively check whether a global path exists without mutating active goal/plan."""
        requested_goal = (float(goal_xy[0]), float(goal_xy[1]))
        extra = self.local_costmap.get_inflated_dynamic_grid(exclude_near_xy=start_xy) if use_local_costmap else None
        res = self._active_planner().plan(start_xy, requested_goal, extra_blocked=extra)
        if not res.success and use_local_costmap:
            res = self._active_planner().plan(start_xy, requested_goal, extra_blocked=None)
        return res

    def set_goal(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        sim_time: float = 0.0,
        use_local_costmap: bool = False,
    ) -> GlobalPlanResult:
        requested_goal = (float(goal_xy[0]), float(goal_xy[1]))
        if use_local_costmap:
            # Tier 1: Hard-block persistent stationary blockers + Soft LiDAR congestion penalty around active crowds!
            extra_blk = self.local_costmap.get_inflated_dynamic_grid(exclude_near_xy=start_xy, persistent_only=True)
            extra_cst = self.local_costmap.get_congestion_cost_grid(exclude_near_xy=start_xy)
            res = self._active_planner().plan(start_xy, requested_goal, extra_blocked=extra_blk, extra_cost=extra_cst)
            # Tier 2: If persistent blockers sealed the only doorway, keep soft congestion penalty so A* picks least-jammed lane!
            if not res.success:
                res = self._active_planner().plan(start_xy, requested_goal, extra_blocked=None, extra_cost=extra_cst)
            if not res.success:
                res = self._active_planner().plan(start_xy, requested_goal, extra_blocked=None, extra_cost=None)
        else:
            res = self._active_planner().plan(start_xy, requested_goal, extra_blocked=None, extra_cost=None)

        self.current_plan = res
        self.last_lookahead = None
        self.last_trajectory = None
        self._blocked_accum_s = 0.0

        if res.success and res.path:
            # Lock goal to snapped endpoint ONLY on static user clicks (keep true goal across transient dynamic replans)
            self.goal = requested_goal if use_local_costmap else res.path[-1]
            self.lookahead.set_path(res.path)
            self._stuck_anchor_xy = (float(start_xy[0]), float(start_xy[1]))
            self._stuck_anchor_time = float(sim_time)
            self._osc_anchor_xy = (float(start_xy[0]), float(start_xy[1]))
            self._osc_anchor_time = float(sim_time)
            self.last_status = f"Navigating ({self.algorithm})"
        else:
            # Clear unreachable goal so compute_control NEVER loops 20 Hz full-map search!
            self.goal = None
            self.lookahead.set_path([])
            self._stuck_anchor_xy = None
            self._osc_anchor_xy = None
            self.last_status = "No Global Path (Unreachable)"
        return res

    def clear_goal(self) -> None:
        self.goal = None
        self.current_plan = None
        self.lookahead.set_path([])
        self.last_lookahead = None
        self.last_trajectory = None
        self._stuck_anchor_xy = None
        self._osc_anchor_xy = None
        self._blocked_accum_s = 0.0

    def reset(self) -> None:
        self.clear_goal()
        self.local_costmap.reset()
        self.dwa.reset_state()
        self.replan_count = 0
        self._last_replan_time = -1e9
        self._last_sim_time = 0.0
        self.last_status = "Idle (Click map to set goal)"

    def compute_control(
        self,
        pose: Tuple[float, float, float],
        vel: Tuple[float, float, float],
        lidar_hits_world: np.ndarray,
        sim_time: float,
        v_max_override: Optional[float] = None,
        force_replan: bool = False,
    ) -> NavigationStepInfo:
        """
        Một chu kỳ điều hướng: A*/Dijkstra + lookahead + DWA.
        Đầu vào: tư thế (ước lượng), vận tốc (v_x, v_y, ω) hệ thế giới, điểm LiDAR.
        Đầu ra: lệnh (v_x, v_y, ω) hệ thế giới — robot vi sai tự chiếu lên hướng mũi.
        """
        dt_step = max(0.0, sim_time - self._last_sim_time) if sim_time >= self._last_sim_time else cfg.DT
        self._last_sim_time = float(sim_time)
        self.local_costmap.update_from_lidar(lidar_hits_world, sim_time, robot_xy=(pose[0], pose[1]))

        if self.goal is None:
            return self._stop_info(pose, vel, False, False)

        x, y, _ = pose
        dist_goal = math.hypot(self.goal[0] - x, self.goal[1] - y)
        if dist_goal <= cfg.GOAL_TOLERANCE:
            self.clear_goal()
            self.last_status = "Goal Reached!"
            return self._stop_info(pose, vel, True, False)

        # Stuck / blockage / oscillation monitor:
        # Triggers Re-planning if progress < 0.15m for >= 2.0s, DWA blocked >= 2.0s,
        # OR back-and-forth oscillation fails to reduce goal distance by >= 0.25m over 3.2s!
        replanned = False
        need_replan = bool(force_replan)
        if self._stuck_anchor_xy is None:
            self._stuck_anchor_xy = (x, y)
            self._stuck_anchor_time = sim_time
        else:
            moved = math.hypot(x - self._stuck_anchor_xy[0], y - self._stuck_anchor_xy[1])
            if moved >= cfg.REPLAN_MIN_PROGRESS:
                self._stuck_anchor_xy = (x, y)
                self._stuck_anchor_time = sim_time
                self._blocked_accum_s = 0.0
            elif (
                (sim_time - self._stuck_anchor_time) >= cfg.REPLAN_STUCK_TIME
                or self._blocked_accum_s >= cfg.REPLAN_STUCK_TIME
            ):
                need_replan = True

        if self._osc_anchor_xy is None:
            self._osc_anchor_xy = (x, y)
            self._osc_anchor_time = sim_time
        elif math.hypot(x - self._osc_anchor_xy[0], y - self._osc_anchor_xy[1]) >= cfg.REPLAN_OSCILLATION_RADIUS:
            self._osc_anchor_xy = (x, y)
            self._osc_anchor_time = sim_time
        elif (sim_time - self._osc_anchor_time) >= cfg.REPLAN_OSCILLATION_TIME:
            need_replan = True
            self._osc_anchor_xy = (x, y)
            self._osc_anchor_time = sim_time

        if need_replan and (sim_time - self._last_replan_time) >= cfg.REPLAN_COOLDOWN:
            self._last_replan_time = sim_time
            self.replan_count += 1
            res = self.set_goal((x, y), self.goal, sim_time=sim_time, use_local_costmap=True)
            replanned = res.success
            if not res.success:
                return self._stop_info(pose, vel, False, True)

        la_pt = self.lookahead.get_lookahead_point(x, y)
        if la_pt is None:
            la_pt = self.goal
        self.last_lookahead = la_pt

        if self.robot_kind == "OMNI":
            decision = self.dwa.compute_velocity(
                pose=pose,
                vel=vel,
                lookahead_xy=la_pt,
                final_goal_xy=self.goal,
                lidar_hits_world=self.local_costmap.get_static_lidar_points(),
                dynamic_clusters=self.local_costmap.get_tracked_dynamic_clusters(),
                v_max_override=v_max_override,
            )
            vx_cmd, vy_cmd = decision.vx_cmd, decision.vy_cmd
        else:
            th = pose[2]
            v_cur = vel[0] * math.cos(th) + vel[1] * math.sin(th)
            decision = self.dwa.compute_velocity(
                pose=pose,
                vel=(v_cur, vel[2]),
                lookahead_xy=la_pt,
                final_goal_xy=self.goal,
                lidar_hits_world=self.local_costmap.get_static_lidar_points(),
                dynamic_clusters=self.local_costmap.get_tracked_dynamic_clusters(),
                v_max_override=v_max_override,
            )
            vx_cmd, vy_cmd = decision.v_cmd * math.cos(th), decision.v_cmd * math.sin(th)
        self.last_trajectory = decision.best_trajectory

        if decision.blocked:
            self._blocked_accum_s += dt_step
        else:
            self._blocked_accum_s = max(0.0, self._blocked_accum_s - 0.5 * dt_step)

        self.last_status = (
            "Re-planning..." if replanned
            else ("Avoiding Obstacle" if decision.blocked else f"Navigating ({self.algorithm})")
        )
        return NavigationStepInfo(
            vx_cmd=vx_cmd,
            vy_cmd=vy_cmd,
            omega_cmd=decision.omega_cmd,
            reached=False,
            lookahead=la_pt,
            best_trajectory=decision.best_trajectory,
            replanned=replanned,
            blocked=decision.blocked,
            status_text=self.last_status,
        )
