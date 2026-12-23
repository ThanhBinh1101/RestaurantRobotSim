"""
environment.py — 26m x 20m Hoi An Restaurant World, Seated Customer Lifecycle,
Continuous Walking Staff, and Truth Collision Auditing.

TWO REALISTIC HUMAN ROLES:
  1. `CUSTOMER` (spawned via `[P]` / `[+ Them khach]` or initial diners):
     Enters from the South Entrance -> uses an internal static coarse-grid router
     to walk naturally through doorways & aisles to a free chair at ANY of the
     17 tables (B1-B12, Outdoor Patio P1-P3, VIP 1 or VIP 2) -> sits down facing
     the tabletop (`SEATED`) -> places a Hoi An menu order -> later walks back
     out via the Entrance!
  2. `STAFF_WALKER`:
     Continuous floor staff patrolling dining corridors as active dynamic obstacles.

CRITICAL SENSOR ISOLATION CONTRACT:
  - Planners (`planners.py`) and `costmap.py` NEVER import `environment.py` or
    read ground-truth pedestrian coordinates. They receive ONLY noisy LiDAR hits.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import heapq
import math
import numpy as np

import config as cfg


@dataclass
class Pedestrian:
    """Human agent in the restaurant: dining CUSTOMER or continuous STAFF_WALKER."""

    ped_id: int
    x: float
    y: float
    vx: float
    vy: float
    heading: float
    radius: float
    speed: float
    target: Tuple[float, float]
    style_idx: int

    role: str = "CUSTOMER"            # "CUSTOMER" | "STAFF_WALKER"
    state: str = "ENTERING"           # "ENTERING" | "SEATED" | "LEAVING" | "PATROL"
    assigned_table: Optional[str] = None
    assigned_seat_id: Optional[int] = None
    seat_center: Optional[Tuple[float, float]] = None
    seat_approach: Optional[Tuple[float, float]] = None
    seat_facing: float = 0.0
    waypoints: List[Tuple[float, float]] = field(default_factory=list)
    ordered_item: Optional[str] = None
    ordered_cost_vnd: int = 0
    stay_timer_s: float = 0.0
    ignore_robots: bool = False        # True ONLY for blind-pedestrian QA stress tests
    in_entrance_queue: bool = False    # True while waiting behind Security Guard velvet rope
    queue_slot_idx: int = -1           # Ordered slot index in cfg.ENTRANCE_QUEUE_SLOTS
    group_id: int = 0                  # Shared party ID (>0 for dining customers; 0 for staff)
    group_size: int = 1                # Number of guests in this dining party (all share 1 table!)
    group_member_idx: int = 0          # Order within party (0 = party leader)
    ordered_item_code: Optional[str] = None
    stall_s: float = 0.0               # Continuous stall duration (for crowd anti-standoff dispersion)
    table_center: Optional[Tuple[float, float]] = None  # Shared table center (for group peel-off)
    patrol_idx: int = -1               # Current loop node index for STAFF_WALKER perimeter patrol
    patrol_dir: int = 1                # +1 clockwise, -1 counter-clockwise
    following_group: bool = False      # True while follower is tracking group predecessor in single-file
    exit_target: Optional[Tuple[float, float]] = None  # Chosen dedicated exit door threshold (m)
    follow_suspend_s: float = 0.0      # Package A: cooldown suspending leader-following after corner/stall detour
    queue_stall_s: float = 0.0         # Package A: failsafe timer if head of queue is blocked reaching Slot 0
    waiting_for_food: bool = False     # Package 2: wait for ordered meal before starting post-meal stay countdown
    food_wait_s: float = 0.0           # Safety cap if chef gate is manually left closed forever


class _HumanAisleRouter:
    """
    Corridor-centered 8-connected A* router for walking humans (customers & floor staff):
      - Soft furniture/wall buffer penalty (+0.35 / +0.10) guides humans smoothly along wide aisle
        centerlines instead of scraping chair corners or zig-zagging.
      - Precomputed `queue_blocked` mask enforces the 1-way Entrance Queue velvet-rope barrier so
        LEAVING customers and STAFF_WALKERs cleanly use the dedicated East Exit Lane.
    """

    _DIRS_8: Tuple[Tuple[int, int, float], ...] = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356),
    )

    def __init__(
        self,
        width: float,
        height: float,
        static_aabbs: np.ndarray,
        res: float = cfg.HUMAN_ROUTER_GRID_RES,
        use_express_zones: bool = False,
    ) -> None:
        self.res = float(res)
        self.use_express_zones = bool(use_express_zones)
        self.cols = int(math.ceil(width / self.res))
        self.rows = int(math.ceil(height / self.res))
        xs = (np.arange(self.cols, dtype=np.float64) + 0.5) * self.res
        ys = (np.arange(self.rows, dtype=np.float64) + 0.5) * self.res
        gx, gy = np.meshgrid(xs, ys)
        self.blocked = np.zeros((self.rows, self.cols), dtype=bool)
        pad2 = (cfg.PEDESTRIAN_RADIUS + cfg.PEDESTRIAN_STATIC_PAD) ** 2
        for xmin, ymin, xmax, ymax in static_aabbs:
            dx = gx - np.clip(gx, xmin, xmax)
            dy = gy - np.clip(gy, ymin, ymax)
            self.blocked |= (dx * dx + dy * dy) <= pad2

        # Queue no-entry mask for LEAVING & PATROL (with 0.30m corner margin -> routes cleanly down East Exit Lane x~14.5!)
        qx0, qy0, qx1, qy1 = cfg.ENTRANCE_QUEUE_NO_ENTRY_RECT
        q_mask = (gx >= qx0 - 0.10) & (gx <= qx1 + 0.30) & (gy >= qy0) & (gy <= qy1 + 0.25)
        self.queue_blocked = self.blocked | q_mask

        # Soft corridor-centering traversal cost (>= 1.0 -> admissible A* heuristic!)
        def _dilate1(g: np.ndarray) -> np.ndarray:
            out = g.copy()
            out[1:, :] |= g[:-1, :]
            out[:-1, :] |= g[1:, :]
            out[:, 1:] |= g[:, :-1]
            out[:, :-1] |= g[:, 1:]
            return out

        r1 = _dilate1(self.blocked) & (~self.blocked)
        r2 = _dilate1(r1 | self.blocked) & (~self.blocked) & (~r1)
        cost = np.ones((self.rows, self.cols), dtype=np.float64)
        cost[r1] = 1.0 + cfg.HUMAN_ROUTER_WALL_PENALTY_1
        cost[r2] = 1.0 + cfg.HUMAN_ROUTER_WALL_PENALTY_2

        # Package A: Soft admissible Robot-Priority Express Zone costs (keeps humans out of Kitchen/Charging/Bar/B4-B5/B9-B10!)
        cost_express = cost.copy()
        for (rx0, ry0, rx1, ry1), pen in (
            (cfg.HUMAN_ROUTER_KITCHEN_APRON_RECT, cfg.HUMAN_ROUTER_KITCHEN_PENALTY),
            (cfg.HUMAN_ROUTER_CHARGING_RECT, cfg.HUMAN_ROUTER_CHARGING_PENALTY),
            (cfg.HUMAN_ROUTER_BAR_STRIP_RECT, cfg.HUMAN_ROUTER_BAR_PENALTY),
            (cfg.HUMAN_ROUTER_B4B5_GAP_RECT, cfg.HUMAN_ROUTER_B4B5_PENALTY),
            (cfg.HUMAN_ROUTER_B9B10_GAP_RECT, cfg.HUMAN_ROUTER_B9B10_PENALTY),
        ):
            z_mask = (gx >= rx0) & (gx <= rx1) & (gy >= ry0) & (gy <= ry1)
            cost_express[z_mask] += pen

        self._blocked_flat: List[bool] = self.blocked.ravel().tolist()
        self._queue_blocked_flat: List[bool] = self.queue_blocked.ravel().tolist()
        self._cost_flat: List[float] = cost.ravel().tolist()
        self._cost_express_flat: List[float] = cost_express.ravel().tolist()

    def _w2g(self, x: float, y: float) -> Tuple[int, int]:
        c = max(0, min(self.cols - 1, int(math.floor(x / self.res))))
        r = max(0, min(self.rows - 1, int(math.floor(y / self.res))))
        return r, c

    def _g2w(self, r: int, c: int) -> Tuple[float, float]:
        return (c + 0.5) * self.res, (r + 0.5) * self.res

    def _nearest_free(self, r: int, c: int, grid: Optional[np.ndarray] = None) -> Tuple[int, int]:
        blk = self.blocked if grid is None else grid
        if not blk[r, c]:
            return r, c
        for rad in range(1, 10):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols and not blk[nr, nc]:
                        return nr, nc
        return r, c

    def nearest_free_world(self, xy: Tuple[float, float]) -> Tuple[float, float]:
        r, c = self._nearest_free(*self._w2g(*xy))
        return self._g2w(r, c)

    def route(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        avoid_circles: Optional[List[Tuple[float, float, float]]] = None,
        avoid_queue_zone: bool = False,
    ) -> List[Tuple[float, float]]:
        base_grid = self.queue_blocked if avoid_queue_zone else self.blocked
        sr, sc = self._nearest_free(*self._w2g(*start_xy), grid=base_grid)
        gr, gc = self._nearest_free(*self._w2g(*goal_xy), grid=base_grid)
        if (sr, sc) == (gr, gc):
            return [goal_xy]

        rows, cols = self.rows, self.cols
        if avoid_circles:
            extra_blk = base_grid.copy()
            for ax, ay, ar in avoid_circles:
                if math.hypot(ax - start_xy[0], ay - start_xy[1]) <= ar + 0.15:
                    continue
                if math.hypot(ax - goal_xy[0], ay - goal_xy[1]) <= ar + 0.15:
                    continue
                c0 = max(0, int(math.floor((ax - ar) / self.res)))
                c1 = min(cols - 1, int(math.ceil((ax + ar) / self.res)))
                r0 = max(0, int(math.floor((ay - ar) / self.res)))
                r1 = min(rows - 1, int(math.ceil((ay + ar) / self.res)))
                ar2 = ar * ar
                for rr in range(r0, r1 + 1):
                    wy = (rr + 0.5) * self.res
                    for cc in range(c0, c1 + 1):
                        wx = (cc + 0.5) * self.res
                        if (wx - ax) ** 2 + (wy - ay) ** 2 <= ar2:
                            extra_blk[rr, cc] = True
            extra_blk[sr, sc] = False
            extra_blk[gr, gc] = False
            blocked_flat = extra_blk.ravel().tolist()
        else:
            blocked_flat = self._queue_blocked_flat if avoid_queue_zone else self._blocked_flat

        cost_flat = self._cost_express_flat if self.use_express_zones else self._cost_flat
        size = rows * cols
        inf = float("inf")
        g_score = [inf] * size
        parent = [-1] * size
        closed = bytearray(size)

        start_idx = sr * cols + sc
        goal_idx = gr * cols + gc
        g_score[start_idx] = 0.0
        hypot = math.hypot
        heappush = heapq.heappush
        heappop = heapq.heappop
        dirs = self._DIRS_8
        open_heap: List[Tuple[float, float, int]] = [(hypot(gr - sr, gc - sc), 0.0, start_idx)]
        found = False

        while open_heap:
            _, cur_g, idx = heappop(open_heap)
            if closed[idx]:
                continue
            closed[idx] = 1
            if idx == goal_idx:
                found = True
                break
            r = idx // cols
            c = idx - r * cols
            for dr, dc, step_c in dirs:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                    continue
                nidx = nr * cols + nc
                if blocked_flat[nidx] or closed[nidx]:
                    continue
                if dr != 0 and dc != 0 and (blocked_flat[nr * cols + c] or blocked_flat[r * cols + nc]):
                    continue
                ng = cur_g + step_c * cost_flat[nidx]
                if ng < g_score[nidx]:
                    g_score[nidx] = ng
                    parent[nidx] = idx
                    heappush(open_heap, (ng + hypot(gr - nr, gc - nc), ng, nidx))

        if not found:
            if avoid_circles:
                return self.route(start_xy, goal_xy, avoid_circles=None, avoid_queue_zone=avoid_queue_zone)
            if avoid_queue_zone:
                return self.route(start_xy, goal_xy, avoid_circles=None, avoid_queue_zone=False)
            return [goal_xy]

        cells: List[Tuple[int, int]] = []
        cur = goal_idx
        while cur != -1:
            cells.append((cur // cols, cur % cols))
            cur = parent[cur]
        cells.reverse()

        # Package A uses 3-cell (~0.60 m > 0.45 m reach) spacing so guests glide cleanly around doorway corners!
        step_k = 3 if self.use_express_zones else 4
        pts = [self._g2w(r, c) for r, c in cells[1::step_k]]
        pts.append(goal_xy)
        return pts


class RestaurantEnvironment:
    """Holds all Hoi An restaurant obstacles, zones, 17 tables (102 seats), and people."""

    def __init__(
        self,
        num_initial_customers: int = cfg.STAGE1_INITIAL_CUSTOMERS,
        num_initial_walkers: int = cfg.STAGE1_INITIAL_WALKERS,
        seed: Optional[int] = cfg.DEFAULT_ENV_SEED,
        initial_robot_positions: Optional[List[Tuple[float, float]]] = None,
        package_a_antijam: bool = False,
    ) -> None:
        self.width = cfg.MAP_WIDTH
        self.height = cfg.MAP_HEIGHT
        self.package_a_antijam = bool(package_a_antijam)
        self._recent_zones: List[str] = []
        self._rng = np.random.default_rng(seed)
        self._zone_rng = np.random.default_rng((seed + 9973) if seed is not None else None)

        self.walls: List[cfg.RectSpec] = cfg.build_static_walls()
        self.tables: List[cfg.TableSpec] = cfg.build_restaurant_tables()
        self.charging_docks = list(cfg.CHARGING_DOCKS)
        self.kitchen_pickup = cfg.KITCHEN_PICKUP_POINT
        self.entrance_pos = cfg.ENTRANCE_POS

        # Collect ALL solid static obstacle rectangles:
        # walls + counters + bar + bar stools + reception desk/benches + potted plants + tables + chairs
        self.static_rects: List[cfg.RectSpec] = list(self.walls)
        sr = cfg.BAR_STOOL_RADIUS
        for sx, sy in cfg.BAR_STOOL_POSITIONS:
            self.static_rects.append(cfg.RectSpec(sx - sr, sy - sr, 2.0 * sr, 2.0 * sr, "bar_stool"))
        for bx, by, bw, bh in cfg.RECEPTION_BENCHES:
            self.static_rects.append(cfg.RectSpec(bx, by, bw, bh, "bench"))
        for px, py, pr, _ in cfg.DECOR_PLANTS:
            self.static_rects.append(cfg.RectSpec(px - pr, py - pr, 2.0 * pr, 2.0 * pr, "plant"))
        for tbl in self.tables:
            tw, th = tbl.size
            cx, cy = tbl.center
            self.static_rects.append(cfg.RectSpec(cx - tw / 2.0, cy - th / 2.0, tw, th, "table"))
            self.static_rects.extend(tbl.chairs)

        self.static_aabbs: np.ndarray = np.array(
            [[r.x, r.y, r.x + r.w, r.y + r.h] for r in self.static_rects],
            dtype=np.float64,
        )
        self._human_router = _HumanAisleRouter(
            self.width, self.height, self.static_aabbs, use_express_zones=self.package_a_antijam
        )

        self._walk_waypoints: List[Tuple[float, float]] = list(cfg.PEDESTRIAN_WALK_WAYPOINTS)
        self.pedestrians: List[Pedestrian] = []
        self._occupied_seats: Set[Tuple[str, int]] = set()
        self._next_ped_id: int = 1
        self._next_group_id: int = 1
        self._group_orders_placed: Set[int] = set()
        self._group_orders_delivered: Set[int] = set()
        self.pending_customer_orders: List[Dict[str, object]] = []
        self._drained_order_idx: int = 0
        # Door-staging buffer for large VIP banquet delegations (15-20 guests) streaming cleanly into the 12-slot queue!
        self._pending_door_arrivals: List[Dict[str, object]] = []

        # Entrance Security Guard ("BAO VE") metering & group-batch admission state
        self.guard_pos: Tuple[float, float] = cfg.SECURITY_GUARD_POS
        self.guard_cooldown_s: float = 0.0
        self.guard_open_timer_s: float = 0.0
        self.guard_gate_open: bool = False
        self.guard_hold_reason: str = ""
        self.guard_admitted_count: int = 0
        self.guard_active_group_id: Optional[int] = None
        self.guard_active_group_table: Optional[str] = None
        self.user_spawn_cooldown_s: float = 0.0

        for _ in range(num_initial_walkers):
            self.spawn_continuous_walker(robot_positions=initial_robot_positions)
        for _ in range(num_initial_customers):
            self.spawn_random_customer(at_entrance=True, robot_positions=initial_robot_positions)

    def get_table_by_label(self, label: str) -> cfg.TableSpec:
        for tbl in self.tables:
            if tbl.label == label:
                return tbl
        raise KeyError(f"Unknown table label: {label}")

    def _is_point_clear_of_static(self, x: float, y: float, radius: float) -> bool:
        if x - radius < 0.0 or x + radius > self.width or y - radius < 0.0 or y + radius > self.height:
            return False
        cx = np.clip(x, self.static_aabbs[:, 0], self.static_aabbs[:, 2])
        cy = np.clip(y, self.static_aabbs[:, 1], self.static_aabbs[:, 3])
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        return bool(np.all(d2 > radius * radius))

    def _choose_exit_for_customer(
        self,
        p: Pedestrian,
        avoid_current: bool = False,
    ) -> Tuple[float, float]:
        """
        Choose the optimal least-congested dedicated exit door for a departing customer:
          - VIP 1 guests exit via their private North VIP 1 exit (`RA VIP 1`)
          - VIP 2 guests exit via their private South VIP 2 exit (`RA VIP 2`)
          - Main Dining & Patio guests pick the closest least-busy Public Exit
            (`LỐI RA 1` South, `LỐI RA 2` West, `LỐI RA 3` East Patio) so leaving traffic
            splits into 5 non-overlapping streams instead of bottlenecking the main entrance!
        """
        tbl = p.assigned_table or ""
        if tbl in ("VIP 1", "VIP 2"):
            pool = [d for d in cfg.EXIT_DOORS if d.scope == tbl]
        else:
            pool = [d for d in cfg.EXIT_DOORS if d.scope == "PUBLIC"]
        if not pool:
            return cfg.ENTRANCE_EXIT_POS

        # Count how many active LEAVING guests are already heading to each exit for dynamic load-balancing
        load_map: Dict[Tuple[float, float], int] = {d.exit_point: 0 for d in pool}
        for other in self.pedestrians:
            if other.ped_id != p.ped_id and other.state == "LEAVING" and other.exit_target in load_map:
                load_map[other.exit_target] += 1

        def _exit_score(d: cfg.ExitDoorSpec) -> float:
            dist = math.hypot(p.x - d.exit_point[0], p.y - d.exit_point[1])
            same_pen = 5.0 if (avoid_current and p.exit_target == d.exit_point and len(pool) > 1) else 0.0
            return dist + cfg.EXIT_LOAD_PENALTY_M * load_map[d.exit_point] + same_pen

        best = min(pool, key=_exit_score)
        return best.exit_point

    def _pick_random_waypoint(self, avoid_xy: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
        for _ in range(25):
            wx, wy = self._walk_waypoints[int(self._rng.integers(0, len(self._walk_waypoints)))]
            jx = wx + float(self._rng.uniform(-0.30, 0.30))
            jy = wy + float(self._rng.uniform(-0.30, 0.30))
            if not self._is_point_clear_of_static(jx, jy, cfg.PEDESTRIAN_RADIUS + cfg.PEDESTRIAN_SPAWN_CLEAR):
                continue
            if avoid_xy is not None and math.hypot(jx - avoid_xy[0], jy - avoid_xy[1]) < 2.8:
                continue
            return (jx, jy)
        return cfg.PEDESTRIAN_FALLBACK_WAYPOINT

    def set_package_a_antijam(self, enabled: bool) -> str:
        """Toggle Package A heavy-crowd anti-jam suite live (Solutions 1-5)."""
        self.package_a_antijam = bool(enabled)
        self._human_router.use_express_zones = self.package_a_antijam
        return f"Gói A Chống Kẹt (GP 1–5): {'BẬT' if self.package_a_antijam else 'TẮT'}"

    def _get_seat_approach(self, seat: cfg.SeatSpec) -> Tuple[float, float]:
        if self.package_a_antijam and seat.customer_approach != (0.0, 0.0):
            return seat.customer_approach
        return seat.approach_point

    def _is_los_clear_for_ped(self, x0: float, y0: float, x1: float, y1: float, radius: float) -> bool:
        """5-point segment line-of-sight check so group followers never pull into planter/chair corners."""
        for u in (0.20, 0.40, 0.50, 0.60, 0.80):
            if not self._is_point_clear_of_static(x0 + u * (x1 - x0), y0 + u * (y1 - y0), radius):
                return False
        return True

    def _table_congestion_score(
        self,
        tbl: cfg.TableSpec,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
    ) -> float:
        """Score a candidate table by active walking traffic, nearby robots & recent zone reuse (lower = clearer!)."""
        zone = cfg.TABLE_ZONE_MAP.get(tbl.label, "CENTER")
        same_tbl = 0
        same_zone = 0
        for p in self.pedestrians:
            if p.role != "CUSTOMER" or p.state == "SEATED":
                continue
            if p.assigned_table == tbl.label:
                same_tbl += 1
            if cfg.TABLE_ZONE_MAP.get(p.assigned_table or "", "") == zone:
                same_zone += 1
        near_robs = 0
        if robot_positions:
            cx, cy = tbl.center
            sx, sy = tbl.service_point
            for rx, ry in robot_positions:
                if math.hypot(rx - cx, ry - cy) < 2.60 or math.hypot(rx - sx, ry - sy) < 2.20:
                    near_robs += 1
        recent_hits = sum(1 for z in self._recent_zones[-3:] if z == zone)
        jitter = float(self._zone_rng.uniform(0.0, 0.45))
        return 3.0 * same_tbl + 1.4 * same_zone + 1.2 * near_robs + 0.8 * recent_hits + jitter

    def _choose_available_seat(
        self,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
    ) -> Optional[Tuple[cfg.TableSpec, cfg.SeatSpec]]:
        """Pick an available regular (non-VIP) seat — never seat 1 solo guest alone in a 20-seat VIP room!"""
        candidates: List[Tuple[cfg.TableSpec, cfg.SeatSpec]] = []
        for tbl in self.tables:
            if tbl.is_vip:
                continue
            for seat in tbl.seats:
                if (tbl.label, seat.seat_id) not in self._occupied_seats:
                    candidates.append((tbl, seat))
        if not candidates:
            return None
        if not self.package_a_antijam:
            return candidates[int(self._rng.integers(0, len(candidates)))]
        # Package A: pick a seat at the least-congested regular table zone!
        by_tbl: Dict[str, Tuple[cfg.TableSpec, List[cfg.SeatSpec]]] = {}
        for tbl, seat in candidates:
            if tbl.label not in by_tbl:
                by_tbl[tbl.label] = (tbl, [])
            by_tbl[tbl.label][1].append(seat)
        best_tbl, best_seats = min(
            by_tbl.values(),
            key=lambda pair: self._table_congestion_score(pair[0], robot_positions),
        )
        zone = cfg.TABLE_ZONE_MAP.get(best_tbl.label, "CENTER")
        self._recent_zones = (self._recent_zones + [zone])[-6:]
        return (best_tbl, best_seats[0])

    def _choose_table_for_group(
        self,
        group_size: int,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
    ) -> Optional[Tuple[cfg.TableSpec, List[cfg.SeatSpec]]]:
        """
        Find a single table with >= group_size free seats:
          - Regular groups (< VIP_MIN_GROUP_SIZE = 15): ONLY match regular tables (B1-B12, P1-P3).
          - VIP Banquet parties (>= 15 guests): ONLY match 20-seat VIP rooms (VIP 1, VIP 2)!
        """
        wants_vip = (group_size >= cfg.VIP_MIN_GROUP_SIZE)
        empty_matches: List[Tuple[cfg.TableSpec, List[cfg.SeatSpec]]] = []
        partial_matches: List[Tuple[cfg.TableSpec, List[cfg.SeatSpec]]] = []
        for tbl in self.tables:
            if tbl.is_vip != wants_vip:
                continue
            free_seats = [s for s in tbl.seats if (tbl.label, s.seat_id) not in self._occupied_seats]
            if len(free_seats) >= group_size:
                if len(free_seats) == len(tbl.seats):
                    empty_matches.append((tbl, free_seats[:group_size]))
                else:
                    partial_matches.append((tbl, free_seats[:group_size]))
        pool = empty_matches if empty_matches else partial_matches
        if not pool:
            return None
        if not self.package_a_antijam:
            return pool[int(self._rng.integers(0, len(pool)))]
        best = min(pool, key=lambda pair: self._table_congestion_score(pair[0], robot_positions))
        zone = cfg.TABLE_ZONE_MAP.get(best[0].label, "CENTER")
        self._recent_zones = (self._recent_zones + [zone])[-6:]
        return best

    def has_empty_vip_room(self) -> bool:
        """Return True if VIP 1 or VIP 2 is completely empty and ready for a 15-20 guest VIP party."""
        for tbl in self.tables:
            if tbl.is_vip:
                if all((tbl.label, s.seat_id) not in self._occupied_seats for s in tbl.seats):
                    return True
        return False

    def get_pending_door_count(self) -> int:
        return len(self._pending_door_arrivals)

    def _drain_pending_door_arrivals(
        self,
        robot_circles: Optional[List[Tuple[float, ...]]] = None,
    ) -> None:
        """Materialize staged VIP banquet members cleanly into the velvet-rope queue as slots open up."""
        if not self._pending_door_arrivals:
            return
        r = cfg.PEDESTRIAN_RADIUS
        max_q = cfg.USER_MAX_QUEUE_CUSTOMERS
        while self._pending_door_arrivals and self.get_queued_customer_count() < max_q:
            used_slots = {p.queue_slot_idx for p in self.pedestrians if p.in_entrance_queue}
            next_slot_idx = (max(used_slots) + 1) if used_slots else 0
            if next_slot_idx >= max_q:
                # Try finding any free slot at tail of 12-slot serpentine queue
                free_list = [k for k in range(max_q) if k not in used_slots]
                if not free_list:
                    break
                next_slot_idx = max(free_list)
            qx, qy = cfg.ENTRANCE_QUEUE_SLOTS[next_slot_idx]
            if robot_circles and any(
                math.hypot(qx - rc[0], qy - rc[1]) < (r + rc[2] + 0.35) for rc in robot_circles
            ):
                break
            if any(
                p.state != "SEATED" and math.hypot(qx - p.x, qy - p.y) < (2.0 * r + 0.04)
                for p in self.pedestrians
            ):
                break
            spec = self._pending_door_arrivals.pop(0)
            ped = Pedestrian(
                ped_id=self._next_ped_id,
                x=qx, y=qy,
                vx=0.0, vy=0.0, heading=math.pi / 2.0,
                radius=r, speed=float(spec["speed"]), target=(qx, qy),
                style_idx=int(spec["style_idx"]),
                role="CUSTOMER", state="ENTERING",
                assigned_table=str(spec["table_label"]),
                assigned_seat_id=int(spec["seat_id"]),
                seat_center=spec["seat_center"],
                seat_approach=spec["seat_approach"],
                seat_facing=float(spec["seat_facing"]),
                waypoints=[],
                stay_timer_s=float(spec["stay_timer_s"]),
                in_entrance_queue=True,
                queue_slot_idx=next_slot_idx,
                group_id=int(spec["group_id"]),
                group_size=int(spec["group_size"]),
                group_member_idx=int(spec["member_idx"]),
                table_center=spec["table_center"],
            )
            self._next_ped_id += 1
            self.pedestrians.append(ped)
            self._reassign_entrance_queue_slots()

    def spawn_continuous_walker(
        self,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
    ) -> Optional[Pedestrian]:
        """Spawn a calm floor-staff walker patrolling the wide-boulevard dining perimeter loop."""
        r = cfg.PEDESTRIAN_RADIUS
        loop = cfg.STAFF_PATROL_LOOP
        staff_count = sum(1 for p in self.pedestrians if p.role == "STAFF_WALKER")
        p_dir = 1 if (staff_count % 2 == 0) else -1
        start_offset = (staff_count * (len(loop) // 2)) % len(loop)

        for attempt in range(len(loop)):
            l_idx = (start_offset + attempt) % len(loop)
            sx, sy = loop[l_idx]
            if not self._is_point_clear_of_static(sx, sy, r + cfg.PEDESTRIAN_SPAWN_CLEAR):
                continue
            if robot_positions and any(
                math.hypot(sx - rx, sy - ry) < (r + cfg.ROBOT_RADIUS + cfg.PEDESTRIAN_ROBOT_SPAWN_GAP)
                for rx, ry in robot_positions
            ):
                continue
            nxt_idx = (l_idx + p_dir) % len(loop)
            goal = loop[nxt_idx]
            wps = self._human_router.route((sx, sy), goal, avoid_queue_zone=True)
            first_tgt = wps.pop(0) if wps else goal
            speed = float(self._rng.uniform(cfg.PEDESTRIAN_STAFF_SPEED_MIN, cfg.PEDESTRIAN_STAFF_SPEED_MAX))
            ang = math.atan2(first_tgt[1] - sy, first_tgt[0] - sx)
            ped = Pedestrian(
                ped_id=self._next_ped_id,
                x=sx, y=sy,
                vx=speed * math.cos(ang), vy=speed * math.sin(ang), heading=ang,
                radius=r, speed=speed, target=first_tgt, style_idx=0,
                role="STAFF_WALKER", state="PATROL", waypoints=wps,
                patrol_idx=nxt_idx, patrol_dir=p_dir,
            )
            self._next_ped_id += 1
            self.pedestrians.append(ped)
            return ped
        return None

    def get_queued_customers(self) -> List[Pedestrian]:
        """Return customers currently waiting in order behind the Entrance Security Guard."""
        queued = [p for p in self.pedestrians if p.role == "CUSTOMER" and p.in_entrance_queue]
        queued.sort(key=lambda p: (p.queue_slot_idx, p.ped_id))
        return queued

    def get_queued_customer_count(self) -> int:
        return sum(1 for p in self.pedestrians if p.role == "CUSTOMER" and p.in_entrance_queue)

    def get_queued_group_count(self) -> int:
        return len({p.group_id for p in self.pedestrians if p.role == "CUSTOMER" and p.in_entrance_queue})

    def get_active_customer_count(self) -> int:
        return sum(1 for p in self.pedestrians if p.role == "CUSTOMER") + len(self._pending_door_arrivals)

    def can_user_spawn_group(self, is_solo: bool = False) -> Tuple[bool, str]:
        """Check all anti-spam & capacity limits for user-triggered customer arrival (group or solo)."""
        if self.user_spawn_cooldown_s > 0.05:
            return False, f"Chờ {self.user_spawn_cooldown_s:.1f}s trước khi nhận thêm khách!"
        total_cust = self.get_active_customer_count()
        if total_cust >= cfg.USER_MAX_ACTIVE_CUSTOMERS:
            return False, f"Quán đã đạt giới hạn an toàn ({total_cust}/{cfg.USER_MAX_ACTIVE_CUSTOMERS} khách)!"
        q_cnt = self.get_queued_customer_count()
        if q_cnt >= cfg.USER_MAX_QUEUE_CUSTOMERS:
            return False, f"Hàng đợi cổng đã kín ({q_cnt}/{cfg.USER_MAX_QUEUE_CUSTOMERS} khách) — Chờ Bảo vệ cho vào!"
        if not is_solo:
            q_grps = self.get_queued_group_count()
            if q_grps >= cfg.USER_MAX_QUEUE_GROUPS:
                return False, f"Đang có {q_grps}/{cfg.USER_MAX_QUEUE_GROUPS} nhóm xếp hàng — Chờ lượt vào!"
        return True, ""

    def _reassign_entrance_queue_slots(self) -> None:
        """Compact queued customers cleanly forward along the 3-lane serpentine stanchions preserving group order."""
        queued = self.get_queued_customers()
        max_idx = len(cfg.ENTRANCE_QUEUE_SLOTS) - 1
        for slot_i, ped in enumerate(queued):
            old_i = ped.queue_slot_idx if ped.queue_slot_idx >= 0 else slot_i
            target_idx = min(slot_i, max_idx)
            if self.package_a_antijam:
                if ped.queue_slot_idx == slot_i and (ped.waypoints or math.hypot(ped.x - ped.target[0], ped.y - ped.target[1]) > 0.02):
                    continue
                ped.queue_slot_idx = slot_i
                # Trace exact serpentine slots from nearest physical lane slot -> target_idx (zero diagonal cutting!)
                if target_idx <= 11:
                    if ped.x > cfg.GUARD_EXIT_DIVIDER_X + 0.15:
                        # Overflow guest stepping from Reception Lounge into Lane 3 tail (slot 11) then up!
                        lounge_wps = self._human_router.route((ped.x, ped.y), cfg.ENTRANCE_QUEUE_SLOTS[11])
                        lane_wps = [cfg.ENTRANCE_QUEUE_SLOTS[k] for k in range(10, target_idx - 1, -1)]
                        path_pts = lounge_wps + lane_wps
                    else:
                        phys_i = min(
                            range(12),
                            key=lambda k: math.hypot(
                                ped.x - cfg.ENTRANCE_QUEUE_SLOTS[k][0],
                                ped.y - cfg.ENTRANCE_QUEUE_SLOTS[k][1],
                            ),
                        )
                        if phys_i > target_idx:
                            path_pts = [cfg.ENTRANCE_QUEUE_SLOTS[k] for k in range(phys_i - 1, target_idx - 1, -1)]
                        else:
                            path_pts = [cfg.ENTRANCE_QUEUE_SLOTS[target_idx]]
                    ped.target = path_pts[0]
                    ped.waypoints = path_pts[1:]
                else:
                    ped.target = cfg.ENTRANCE_QUEUE_SLOTS[target_idx]
                    ped.waypoints = []
                continue

            ped.queue_slot_idx = slot_i
            # Build exact serpentine intermediate waypoints when crossing U-turns so guests NEVER walk over velvet ropes!
            if old_i > target_idx and target_idx <= 11:
                start_k = min(old_i - 1, 11)
                path_pts = [cfg.ENTRANCE_QUEUE_SLOTS[k] for k in range(start_k, target_idx - 1, -1)]
                if path_pts:
                    ped.target = path_pts[0]
                    ped.waypoints = path_pts[1:]
                else:
                    ped.target = cfg.ENTRANCE_QUEUE_SLOTS[target_idx]
                    ped.waypoints = []
            else:
                ped.target = cfg.ENTRANCE_QUEUE_SLOTS[target_idx]
                ped.waypoints = []

    def _step_security_guard(
        self,
        dt: float,
        robot_circles: Optional[List[Tuple[float, float, float]]],
    ) -> None:
        """
        Meter entrance queue cleanly by GROUP:
          - Holds velvet barrier closed whenever a robot passes within 1.55 m of the entrance gate.
          - Package A: requires head guest to physically reach Slot 0 AND caps TOTAL free walkers
            (ENTERING + LEAVING <= GUARD_MAX_FREE_WALKERS) so aisles never flood even with 40+ diners!
          - When admitting a party (group_size >= 2), opens the gate for ALL members of that group
            to enter together in tidy single-file (0.72 s apart) heading to their shared table,
            then closes the gate for `GUARD_GROUP_INTERVAL_S` (2.4 s) before admitting the next group!
        """
        self.guard_cooldown_s = max(0.0, self.guard_cooldown_s - dt)
        self.guard_open_timer_s = max(0.0, self.guard_open_timer_s - dt)
        self.user_spawn_cooldown_s = max(0.0, self.user_spawn_cooldown_s - dt)
        self._drain_pending_door_arrivals(robot_circles)

        queued = self.get_queued_customers()
        if not queued:
            self.guard_active_group_id = None
            self.guard_active_group_table = None
            self.guard_gate_open = self.guard_open_timer_s > 0.0
            self.guard_hold_reason = ""
            return

        # Keep slots compacted cleanly in serpentine queue order (Package A only rebuilds when indices shift!)
        if (not self.package_a_antijam) or any(p.queue_slot_idx != i for i, p in enumerate(queued)):
            self._reassign_entrance_queue_slots()
        head = queued[0]
        gx, gy = cfg.GUARD_GATE_EXIT_PT

        # If currently mid-admitting a group, keep that group active until its last member passes!
        continuing_group = (
            self.guard_active_group_id is not None
            and head.group_id == self.guard_active_group_id
        )
        if self.guard_active_group_id is not None and not continuing_group:
            self.guard_active_group_id = None
            self.guard_active_group_table = None

        active_entering = sum(
            1 for p in self.pedestrians
            if p.role == "CUSTOMER" and p.state == "ENTERING" and not p.in_entrance_queue
        )
        active_free_walkers = sum(
            1 for p in self.pedestrians
            if p.role == "CUSTOMER" and p.state in ("ENTERING", "LEAVING") and not p.in_entrance_queue
        )
        entry_zone_entering = sum(
            1 for p in self.pedestrians
            if p.role == "CUSTOMER"
            and p.state in (("ENTERING", "LEAVING") if self.package_a_antijam else ("ENTERING",))
            and not p.in_entrance_queue
            and math.hypot(p.x - gx, p.y - gy) <= cfg.GUARD_ENTRY_ZONE_RADIUS
        )
        robot_near_gate = bool(
            robot_circles
            and any(math.hypot(rc[0] - gx, rc[1] - gy) < cfg.GUARD_ROBOT_CLEAR_RADIUS for rc in robot_circles)
        )
        tx, ty = cfg.GUARD_THROAT_PT
        ped_at_throat = any(
            (not p.in_entrance_queue)
            and p.state in ("ENTERING", "LEAVING")
            and math.hypot(p.x - tx, p.y - ty) < cfg.GUARD_PED_THROAT_RADIUS
            for p in self.pedestrians
        )

        if robot_near_gate:
            self.guard_hold_reason = "Nhường Robot"
            self.guard_gate_open = False
            return
        # Package A: NEVER admit head guest until they physically walk up to Slot 0 (prevents Lane-2 traps!)
        if self.package_a_antijam:
            s0x, s0y = cfg.ENTRANCE_QUEUE_SLOTS[0]
            head_dist_s0 = math.hypot(head.x - s0x, head.y - s0y)
            if head_dist_s0 > cfg.GUARD_SLOT0_READY_DIST and head.queue_stall_s < 4.5:
                self.guard_hold_reason = "Lên vạch đầu"
                self.guard_gate_open = continuing_group or (self.guard_open_timer_s > 0.0)
                return
        # Allow remaining members of an ALREADY-ADMITTED group to stay together behind their leader,
        # while wave-metering giant VIP delegations (15-20 guests) so <= VIP_HALL_WAVE_MAX_WALKERS walk at once!
        is_large_vip_party = (head.group_size >= cfg.VIP_MIN_GROUP_SIZE)
        if not continuing_group:
            if self.package_a_antijam:
                if entry_zone_entering >= cfg.GUARD_MAX_ENTRY_ZONE_WALKERS or active_free_walkers >= cfg.GUARD_MAX_FREE_WALKERS:
                    self.guard_hold_reason = "Chờ giãn sảnh"
                    self.guard_gate_open = self.guard_open_timer_s > 0.0
                    return
            elif entry_zone_entering >= cfg.GUARD_MAX_ENTRY_ZONE_WALKERS or active_entering >= cfg.GUARD_MAX_ACTIVE_ENTERING:
                self.guard_hold_reason = "Chờ giãn lối"
                self.guard_gate_open = self.guard_open_timer_s > 0.0
                return
        elif is_large_vip_party:
            if active_free_walkers >= cfg.VIP_HALL_WAVE_MAX_WALKERS or entry_zone_entering >= (cfg.GUARD_MAX_ENTRY_ZONE_WALKERS + 1):
                self.guard_hold_reason = "Điều tiết đoàn VIP"
                self.guard_gate_open = self.guard_open_timer_s > 0.0
                return
        if ped_at_throat or self.guard_cooldown_s > 0.0:
            self.guard_hold_reason = "Mời nhóm vào" if continuing_group else "Điều tiết vào"
            self.guard_gate_open = continuing_group or (self.guard_open_timer_s > 0.0)
            return

        # Admit head-of-line guest through the velvet gate!
        head.in_entrance_queue = False
        head.queue_slot_idx = -1
        head.queue_stall_s = 0.0
        goal_pt = head.seat_approach if head.seat_approach is not None else cfg.PEDESTRIAN_FALLBACK_WAYPOINT
        route = self._human_router.route(cfg.GUARD_GATE_EXIT_PT, goal_pt)
        if head.y < cfg.GUARD_GATE_EXIT_PT[1] - 0.15:
            route.insert(0, cfg.GUARD_GATE_EXIT_PT)
        head.target = route.pop(0) if route else goal_pt
        head.waypoints = route

        # Check whether more members of THIS SAME group are still right behind in the queue (or door buffer!)
        more_in_same_group = any(p.group_id == head.group_id for p in queued[1:]) or any(
            int(sp["group_id"]) == head.group_id for sp in self._pending_door_arrivals
        )
        if more_in_same_group:
            self.guard_active_group_id = head.group_id
            self.guard_active_group_table = head.assigned_table
            self.guard_cooldown_s = cfg.GUARD_GROUP_MEMBER_INTERVAL_S
        else:
            self.guard_active_group_id = None
            self.guard_active_group_table = None
            self.guard_cooldown_s = (
                cfg.GUARD_GROUP_INTERVAL_S if head.group_size >= 2 else cfg.GUARD_RELEASE_INTERVAL_S
            )

        self.guard_open_timer_s = cfg.GUARD_OPEN_ANIM_S
        self.guard_gate_open = True
        self.guard_hold_reason = ""
        self.guard_admitted_count += 1
        self._reassign_entrance_queue_slots()

    def spawn_customer_group(
        self,
        group_size: Optional[int] = None,
        at_entrance: bool = True,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
        enforce_user_limit: bool = True,
    ) -> Tuple[List[Pedestrian], str]:
        """
        Spawn a cohesive dining party (2-4 guests) who:
          1. Respect anti-spam cooldown, max queue (12), and max restaurant capacity (36).
          2. All share ONE single table with enough free seats (never split across tables!).
          3. Queue neatly side-by-side in consecutive serpentine slots behind BAO VE and enter together!
        """
        is_solo_req = (group_size == 1)
        if enforce_user_limit:
            ok, reason = self.can_user_spawn_group(is_solo=is_solo_req)
            if not ok:
                return [], reason

        total_cust = self.get_active_customer_count()
        cap_total = cfg.USER_MAX_ACTIVE_CUSTOMERS if enforce_user_limit else cfg.MAX_CUSTOMERS
        max_q = cfg.USER_MAX_QUEUE_CUSTOMERS if enforce_user_limit else len(cfg.ENTRANCE_QUEUE_SLOTS)
        q_now = self.get_queued_customer_count()
        room_left = min(cap_total - total_cust, (max_q - q_now) if at_entrance else (cap_total - total_cust))
        if room_left <= 0:
            return [], "Hàng đợi cổng vào đã đầy — Chờ Bảo vệ cho vào bớt!"

        if group_size is None:
            desired = int(cfg.CUSTOMER_GROUP_SIZE_CHOICES[int(self._rng.integers(0, len(cfg.CUSTOMER_GROUP_SIZE_CHOICES)))])
            desired = max(1, min(desired, room_left))
        else:
            desired = max(1, min(int(group_size), room_left))

        # Find a single table that fits the entire group (Package A spreads across least-crowded zones!)
        picked = None
        actual_size = desired
        if desired == 1:
            solo_pick = self._choose_available_seat(robot_positions=robot_positions)
            if solo_pick is not None:
                picked = (solo_pick[0], [solo_pick[1]])
                actual_size = 1
        else:
            for try_sz in range(desired, 0, -1):
                picked = self._choose_table_for_group(try_sz, robot_positions=robot_positions)
                if picked is not None:
                    actual_size = try_sz
                    break
        if picked is None:
            return [], "Hết bàn trống cho nhóm khách mới!"

        tbl, seats = picked
        r = cfg.PEDESTRIAN_RADIUS

        # Reserve `actual_size` consecutive slots at the back of the serpentine queue!
        spawn_slots: List[Tuple[int, Tuple[float, float]]] = []
        if at_entrance:
            used_slots = {p.queue_slot_idx for p in self.pedestrians if p.in_entrance_queue}
            start_slot = (max(used_slots) + 1) if used_slots else 0
            for s_idx in range(start_slot, min(max_q, len(cfg.ENTRANCE_QUEUE_SLOTS))):
                qx, qy = cfg.ENTRANCE_QUEUE_SLOTS[s_idx]
                if not self._is_point_clear_of_static(qx, qy, r + cfg.PEDESTRIAN_SPAWN_CLEAR):
                    continue
                if robot_positions and any(
                    math.hypot(qx - rx, qy - ry) < (r + cfg.ROBOT_RADIUS + cfg.PEDESTRIAN_ROBOT_SPAWN_GAP)
                    for rx, ry in robot_positions
                ):
                    continue
                if any(
                    p.state != "SEATED" and math.hypot(qx - p.x, qy - p.y) < (2.0 * r + 0.04)
                    for p in self.pedestrians
                ):
                    continue
                spawn_slots.append((s_idx, (qx, qy)))
                if len(spawn_slots) == actual_size:
                    break
            if len(spawn_slots) < actual_size:
                return [], f"Hàng đợi cổng chỉ còn chỗ cho {len(spawn_slots)} khách — Chờ Bảo vệ cho vào!"
        else:
            for _ in range(actual_size):
                sx, sy = self._pick_random_waypoint()
                spawn_slots.append((-1, (sx, sy)))

        gid = self._next_group_id
        self._next_group_id += 1
        # Shared party speed & synchronized stay duration so the group walks and dines together!
        if actual_size == 1:
            base_speed = float(self._rng.uniform(cfg.PEDESTRIAN_SPEED_MIN, cfg.PEDESTRIAN_SPEED_MAX))
        else:
            base_speed = float(self._rng.uniform(cfg.PEDESTRIAN_SPEED_MIN + 0.08, cfg.PEDESTRIAN_SPEED_MAX - 0.05))
        base_stay = float(self._rng.uniform(cfg.CUSTOMER_MIN_STAY_S, cfg.CUSTOMER_MAX_STAY_S))
        group_style = (gid - 1) % len(cfg.PEDESTRIAN_PALETTE)

        created: List[Pedestrian] = []
        for m_idx, ((s_idx, xy), seat) in enumerate(zip(spawn_slots, seats)):
            self._occupied_seats.add((tbl.label, seat.seat_id))
            seat_app = self._get_seat_approach(seat)
            if at_entrance:
                first_target = xy
                route: List[Tuple[float, float]] = []
                ang = math.pi / 2.0
                ivx, ivy = 0.0, 0.0
            else:
                route = self._human_router.route(xy, seat_app)
                first_target = route.pop(0) if route else seat_app
                ang = math.atan2(first_target[1] - xy[1], first_target[0] - xy[0])
                ivx, ivy = base_speed * math.cos(ang), base_speed * math.sin(ang)

            ped = Pedestrian(
                ped_id=self._next_ped_id,
                x=xy[0], y=xy[1],
                vx=ivx, vy=ivy, heading=ang,
                radius=r, speed=base_speed, target=first_target,
                style_idx=group_style,
                role="CUSTOMER", state="ENTERING",
                assigned_table=tbl.label,
                assigned_seat_id=seat.seat_id,
                seat_center=seat.seat_center,
                seat_approach=seat_app,
                seat_facing=seat.facing_rad,
                waypoints=route,
                stay_timer_s=base_stay + cfg.GROUP_STAGGER_LEAVE_S * m_idx,
                in_entrance_queue=at_entrance,
                queue_slot_idx=s_idx,
                group_id=gid,
                group_size=actual_size,
                group_member_idx=m_idx,
                table_center=tbl.center,
            )
            self._next_ped_id += 1
            self.pedestrians.append(ped)
            created.append(ped)

        if at_entrance:
            self._reassign_entrance_queue_slots()
        if enforce_user_limit:
            self.user_spawn_cooldown_s = (
                cfg.CUSTOMER_SOLO_SPAWN_COOLDOWN_S if actual_size == 1 else cfg.CUSTOMER_SPAWN_COOLDOWN_S
            )

        vip_tag = " [VIP]" if tbl.is_vip else ""
        if actual_size == 1:
            msg = f"Khách lẻ #{created[0].ped_id} (-> bàn {tbl.label}{vip_tag}) đã xếp hàng chờ Bảo vệ duyệt vào!"
        else:
            msg = f"Nhóm #{gid} ({actual_size} khách -> bàn {tbl.label}{vip_tag}) đã xếp hàng chờ Bảo vệ duyệt vào!"
        return created, msg

    def spawn_vip_group(
        self,
        group_size: Optional[int] = None,
        at_entrance: bool = True,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
        enforce_user_limit: bool = True,
    ) -> Tuple[List[Pedestrian], str]:
        """
        Spawn a realistic 15-20 guest VIP banquet party heading to an empty 20-seat VIP room (VIP 1 / VIP 2):
          - Places up to 6 leading VIP guests directly in the velvet-rope queue; remaining members wait cleanly
            at the entrance door buffer and stream into the queue as slots open (zero 12-slot overflow!).
          - Security Guard escorts the VIP party in tidy 4-5 person waves so aisles stay completely jam-free!
        """
        if enforce_user_limit:
            ok, reason = self.can_user_spawn_group(is_solo=False)
            if not ok:
                return [], reason
        if self._pending_door_arrivals:
            return [], "Đang có đoàn VIP tiến vào cổng — chờ đoàn hiện tại vào hết!"

        if group_size is None:
            desired = int(self._rng.integers(cfg.VIP_MIN_GROUP_SIZE, cfg.VIP_MAX_GROUP_SIZE + 1))
        else:
            desired = max(cfg.VIP_MIN_GROUP_SIZE, min(cfg.VIP_MAX_GROUP_SIZE, int(group_size)))

        total_cust = self.get_active_customer_count()
        cap_total = cfg.USER_MAX_ACTIVE_CUSTOMERS if enforce_user_limit else cfg.MAX_CUSTOMERS
        if total_cust + desired > cap_total:
            desired = cap_total - total_cust
            if desired < cfg.VIP_MIN_GROUP_SIZE:
                return [], f"Quán sắp đạt giới hạn ({total_cust}/{cap_total} khách) — chưa thể nhận đoàn VIP 15-20 người!"

        picked = self._choose_table_for_group(desired, robot_positions=robot_positions)
        if picked is None:
            return [], "Cả 2 phòng VIP 1 & VIP 2 hiện đều đang có khách!"

        tbl, seats = picked
        r = cfg.PEDESTRIAN_RADIUS
        max_q = cfg.USER_MAX_QUEUE_CUSTOMERS if enforce_user_limit else len(cfg.ENTRANCE_QUEUE_SLOTS)

        spawn_slots: List[Tuple[int, Tuple[float, float]]] = []
        if at_entrance:
            used_slots = {p.queue_slot_idx for p in self.pedestrians if p.in_entrance_queue}
            start_slot = (max(used_slots) + 1) if used_slots else 0
            initial_cap = min(desired, cfg.VIP_QUEUE_INITIAL_BATCH)
            for s_idx in range(start_slot, min(max_q, len(cfg.ENTRANCE_QUEUE_SLOTS))):
                qx, qy = cfg.ENTRANCE_QUEUE_SLOTS[s_idx]
                if not self._is_point_clear_of_static(qx, qy, r + cfg.PEDESTRIAN_SPAWN_CLEAR):
                    continue
                if robot_positions and any(
                    math.hypot(qx - rx, qy - ry) < (r + cfg.ROBOT_RADIUS + cfg.PEDESTRIAN_ROBOT_SPAWN_GAP)
                    for rx, ry in robot_positions
                ):
                    continue
                if any(
                    p.state != "SEATED" and math.hypot(qx - p.x, qy - p.y) < (2.0 * r + 0.04)
                    for p in self.pedestrians
                ):
                    continue
                spawn_slots.append((s_idx, (qx, qy)))
                if len(spawn_slots) >= initial_cap:
                    break
            if len(spawn_slots) < 2:
                return [], "Hàng đợi cổng gần kín — chờ Bảo vệ mở lượt trước khi đón đoàn VIP!"
        else:
            for _ in range(desired):
                sx, sy = self._pick_random_waypoint()
                spawn_slots.append((-1, (sx, sy)))

        gid = self._next_group_id
        self._next_group_id += 1
        base_speed = float(self._rng.uniform(cfg.PEDESTRIAN_SPEED_MIN + 0.12, cfg.PEDESTRIAN_SPEED_MAX))
        base_stay = float(self._rng.uniform(cfg.CUSTOMER_MIN_STAY_S + 8.0, cfg.CUSTOMER_MAX_STAY_S + 10.0))
        group_style = (gid - 1) % len(cfg.PEDESTRIAN_PALETTE)

        created: List[Pedestrian] = []
        for m_idx, seat in enumerate(seats):
            self._occupied_seats.add((tbl.label, seat.seat_id))
            seat_app = self._get_seat_approach(seat)
            stay_t = base_stay + 0.90 * (m_idx % 8)
            if m_idx < len(spawn_slots):
                s_idx, xy = spawn_slots[m_idx]
                if at_entrance:
                    first_target = xy
                    route: List[Tuple[float, float]] = []
                    ang = math.pi / 2.0
                    ivx, ivy = 0.0, 0.0
                else:
                    route = self._human_router.route(xy, seat_app)
                    first_target = route.pop(0) if route else seat_app
                    ang = math.atan2(first_target[1] - xy[1], first_target[0] - xy[0])
                    ivx, ivy = base_speed * math.cos(ang), base_speed * math.sin(ang)
                ped = Pedestrian(
                    ped_id=self._next_ped_id,
                    x=xy[0], y=xy[1],
                    vx=ivx, vy=ivy, heading=ang,
                    radius=r, speed=base_speed, target=first_target,
                    style_idx=group_style,
                    role="CUSTOMER", state="ENTERING",
                    assigned_table=tbl.label,
                    assigned_seat_id=seat.seat_id,
                    seat_center=seat.seat_center,
                    seat_approach=seat_app,
                    seat_facing=seat.facing_rad,
                    waypoints=route,
                    stay_timer_s=stay_t,
                    in_entrance_queue=at_entrance,
                    queue_slot_idx=s_idx,
                    group_id=gid,
                    group_size=desired,
                    group_member_idx=m_idx,
                    table_center=tbl.center,
                )
                self._next_ped_id += 1
                self.pedestrians.append(ped)
                created.append(ped)
            else:
                # Stage remaining VIP delegation members cleanly outside entrance door!
                self._pending_door_arrivals.append({
                    "group_id": gid,
                    "group_size": desired,
                    "member_idx": m_idx,
                    "style_idx": group_style,
                    "speed": base_speed,
                    "table_label": tbl.label,
                    "table_center": tbl.center,
                    "seat_id": seat.seat_id,
                    "seat_center": seat.seat_center,
                    "seat_approach": seat_app,
                    "seat_facing": seat.facing_rad,
                    "stay_timer_s": stay_t,
                })

        if at_entrance:
            self._reassign_entrance_queue_slots()
        if enforce_user_limit:
            self.user_spawn_cooldown_s = cfg.CUSTOMER_SPAWN_COOLDOWN_S

        return created, f"Đoàn VIP #{gid} ({desired} khách -> {tbl.label}) đang xếp hàng vào theo lượt Bảo vệ!"

    def spawn_mixed_arrival(
        self,
        at_entrance: bool = True,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
        enforce_user_limit: bool = True,
    ) -> Tuple[List[Pedestrian], str]:
        """
        Unified customer-arrival button ([+] Thêm Khách):
          - Automatically welcomes a realistic mix of:
              * 15-20 guest VIP Banquet Parties (when VIP 1 or VIP 2 is empty & no VIP wave pending)
              * 2-4 guest Regular Dining Groups (B1-B12, P1-P3)
              * 1 guest Solo Diners (B1-B12, P1-P3)
          - NEVER seats 1-4 guests alone in a 20-seat VIP room!
        """
        if enforce_user_limit:
            ok, reason = self.can_user_spawn_group(is_solo=False)
            if not ok:
                # If queue groups cap reached or only 1 slot left, check if a solo guest can still fit
                ok_s, reason_s = self.can_user_spawn_group(is_solo=True)
                if not ok_s:
                    return [], reason
                ped_s, msg_s = self.spawn_solo_customer(
                    at_entrance=at_entrance, robot_positions=robot_positions, enforce_user_limit=True
                )
                return ([ped_s] if ped_s is not None else []), msg_s

        q_free = cfg.USER_MAX_QUEUE_CUSTOMERS - self.get_queued_customer_count()
        can_vip = (
            self.has_empty_vip_room()
            and not self._pending_door_arrivals
            and q_free >= 4
            and (self.get_active_customer_count() + cfg.VIP_MIN_GROUP_SIZE) <= cfg.USER_MAX_ACTIVE_CUSTOMERS
        )
        roll = float(self._rng.random())
        if can_vip and roll < cfg.MIXED_ARRIVAL_VIP_PROB:
            res_v, msg_v = self.spawn_vip_group(
                at_entrance=at_entrance, robot_positions=robot_positions, enforce_user_limit=enforce_user_limit
            )
            if res_v:
                return res_v, msg_v

        if roll < (cfg.MIXED_ARRIVAL_VIP_PROB + cfg.MIXED_ARRIVAL_GROUP_PROB) and q_free >= 2:
            res_g, msg_g = self.spawn_customer_group(
                group_size=None, at_entrance=at_entrance, robot_positions=robot_positions, enforce_user_limit=enforce_user_limit
            )
            if res_g:
                return res_g, msg_g

        ped_s, msg_s = self.spawn_solo_customer(
            at_entrance=at_entrance, robot_positions=robot_positions, enforce_user_limit=enforce_user_limit
        )
        if ped_s is not None:
            return [ped_s], msg_s

        # Fallback: if regular tables are full while a VIP room is open, welcome a VIP banquet party!
        if can_vip:
            return self.spawn_vip_group(
                at_entrance=at_entrance, robot_positions=robot_positions, enforce_user_limit=enforce_user_limit
            )
        return [], msg_s

    def spawn_solo_customer(
        self,
        at_entrance: bool = True,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
        enforce_user_limit: bool = True,
    ) -> Tuple[Optional[Pedestrian], str]:
        """Spawn 1 random solo customer (with optional user anti-spam/capacity guardrails)."""
        created, msg = self.spawn_customer_group(
            group_size=1,
            at_entrance=at_entrance,
            robot_positions=robot_positions,
            enforce_user_limit=enforce_user_limit,
        )
        return (created[0] if created else None), msg

    def spawn_random_customer(
        self,
        at_entrance: bool = True,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
    ) -> Optional[Pedestrian]:
        """Spawn 1 solo customer into the Entrance Queue (backward-compatible API for QA suites)."""
        created, _ = self.spawn_customer_group(
            group_size=1,
            at_entrance=at_entrance,
            robot_positions=robot_positions,
            enforce_user_limit=False,
        )
        return created[0] if created else None

    def remove_customer(self) -> bool:
        for idx in range(len(self.pedestrians) - 1, -1, -1):
            p = self.pedestrians[idx]
            if p.role == "CUSTOMER":
                was_queued = p.in_entrance_queue
                gid = p.group_id
                tbl_lbl = p.assigned_table
                if p.assigned_table is not None and p.assigned_seat_id is not None:
                    self._occupied_seats.discard((p.assigned_table, p.assigned_seat_id))
                self.pedestrians.pop(idx)
                if was_queued:
                    self._reassign_entrance_queue_slots()
                # If removing a walking member leaves all remaining group mates SEATED, emit their group order!
                if gid > 0 and gid not in self._group_orders_placed:
                    mates = [m for m in self.pedestrians if m.role == "CUSTOMER" and m.group_id == gid]
                    if mates and all(m.state == "SEATED" for m in mates):
                        self._group_orders_placed.add(gid)
                        codes = [m.ordered_item_code or "M1" for m in mates]
                        first_name = mates[0].ordered_item or cfg.RESTAURANT_MENU[0].name
                        self.pending_customer_orders.append({
                            "ped_id": mates[0].ped_id,
                            "group_id": gid,
                            "table": tbl_lbl,
                            "item_code": codes[0],
                            "item_codes": codes,
                            "item": f"{first_name} (+{len(codes) - 1})" if len(codes) > 1 else first_name,
                            "cook_time_s": cfg.RESTAURANT_MENU[0].cook_time_s,
                            "price_vnd": sum(m.ordered_cost_vnd for m in mates),
                        })
                return True
        return False

    def add_scripted_pedestrian(
        self,
        start_xy: Tuple[float, float],
        target_xy: Tuple[float, float],
        speed: float = 0.75,
    ) -> Pedestrian:
        """Deterministic straight-line walking obstacle helper for headless QA edge-case tests."""
        ang = math.atan2(target_xy[1] - start_xy[1], target_xy[0] - start_xy[0])
        ped = Pedestrian(
            ped_id=self._next_ped_id,
            x=start_xy[0], y=start_xy[1],
            vx=speed * math.cos(ang), vy=speed * math.sin(ang), heading=ang,
            radius=cfg.PEDESTRIAN_RADIUS, speed=speed, target=target_xy,
            style_idx=0, role="STAFF_WALKER", state="PATROL",
            ignore_robots=True,
        )
        self._next_ped_id += 1
        self.pedestrians.append(ped)
        return ped

    def get_customer_counts(self) -> Tuple[int, int, int]:
        seated = sum(1 for p in self.pedestrians if p.role == "CUSTOMER" and p.state == "SEATED")
        walking = sum(1 for p in self.pedestrians if p.role == "CUSTOMER" and p.state != "SEATED")
        staff = sum(1 for p in self.pedestrians if p.role == "STAFF_WALKER")
        return seated, walking, staff

    def get_table_seated_count(self, label: str) -> int:
        return sum(1 for p in self.pedestrians if p.assigned_table == label and p.state == "SEATED")

    def notify_table_order_delivered(self, table_label: str) -> None:
        """Unlock post-meal dining countdown once food arrives at `table_label` (incl. late VIP wave arrivals!)."""
        post_stay = float(self._rng.uniform(cfg.CUSTOMER_POST_SERVE_MIN_STAY_S, cfg.CUSTOMER_POST_SERVE_MAX_STAY_S))
        for p in self.pedestrians:
            if p.role == "CUSTOMER" and p.assigned_table == table_label:
                if p.group_id > 0:
                    self._group_orders_delivered.add(p.group_id)
                if p.waiting_for_food:
                    p.waiting_for_food = False
                    p.food_wait_s = 0.0
                    if p.state == "SEATED":
                        p.stay_timer_s = post_stay

    def get_empty_table_labels(self) -> Set[str]:
        """Return table labels with zero active seated or entering customers (for orphan order cleanup)."""
        occupied_tbls = {
            p.assigned_table
            for p in self.pedestrians
            if p.role == "CUSTOMER" and p.state in ("SEATED", "ENTERING") and p.assigned_table is not None
        }
        return {tbl.label for tbl in self.tables if tbl.label not in occupied_tbls}

    def _seat_customer(self, p: Pedestrian) -> None:
        p.state = "SEATED"
        p.vx, p.vy = 0.0, 0.0
        p.heading = p.seat_facing
        if p.seat_center is not None:
            p.x, p.y = p.seat_center
        item = (
            cfg.RESTAURANT_MENU[6]
            if (p.group_size >= cfg.VIP_MIN_GROUP_SIZE and p.group_member_idx == 0)
            else cfg.RESTAURANT_MENU[int(self._rng.integers(0, len(cfg.RESTAURANT_MENU)))]
        )
        p.ordered_item = item.name
        p.ordered_item_code = item.code
        p.ordered_cost_vnd = item.price_vnd
        if self.package_a_antijam:
            if p.group_id in self._group_orders_delivered:
                # Banquet already arrived while this late VIP wave member was walking -> enjoy meal directly!
                p.waiting_for_food = False
                p.food_wait_s = 0.0
                p.stay_timer_s = float(self._rng.uniform(cfg.CUSTOMER_POST_SERVE_MIN_STAY_S, cfg.CUSTOMER_POST_SERVE_MAX_STAY_S))
            else:
                p.waiting_for_food = True
                p.food_wait_s = 0.0

        # Solo customer -> emit immediate 1-dish order; Multi-person group -> emit 1 consolidated group order.
        # For large VIP parties (15-20), emit 1 royal banquet order once the first wave (>=8) sits down!
        if p.group_size <= 1:
            self.pending_customer_orders.append({
                "ped_id": p.ped_id,
                "group_id": p.group_id,
                "table": p.assigned_table,
                "item_code": item.code,
                "item_codes": [item.code],
                "item": item.name,
                "cook_time_s": item.cook_time_s,
                "price_vnd": item.price_vnd,
            })
        elif p.group_id not in self._group_orders_placed:
            mates = [m for m in self.pedestrians if m.role == "CUSTOMER" and m.group_id == p.group_id]
            pending_mates = sum(1 for sp in self._pending_door_arrivals if int(sp["group_id"]) == p.group_id)
            seated_mates = [m for m in mates if m.state == "SEATED"]
            is_vip_party = (p.group_size >= cfg.VIP_MIN_GROUP_SIZE)
            ready_to_order = (
                (len(seated_mates) >= min(p.group_size, cfg.VIP_ORDER_TRIGGER_SEATED))
                if is_vip_party
                else (bool(mates) and pending_mates == 0 and len(seated_mates) == len(mates))
            )
            if ready_to_order:
                self._group_orders_placed.add(p.group_id)
                if is_vip_party:
                    # Royal VIP Banquet Order: M7 signature platter + 3 Hoi An specialties (4 plated trays, realistic cook!)
                    banquet_codes = ["M7", "M5", "M1", "M6"]
                    banquet_items = [
                        next((mi for mi in cfg.RESTAURANT_MENU if mi.code == c), cfg.RESTAURANT_MENU[0])
                        for c in banquet_codes
                    ]
                    self.pending_customer_orders.append({
                        "ped_id": p.ped_id,
                        "group_id": p.group_id,
                        "table": p.assigned_table,
                        "item_code": banquet_codes[0],
                        "item_codes": banquet_codes,
                        "item": f"{banquet_items[0].name} (+{len(banquet_codes) - 1})",
                        "cook_time_s": banquet_items[0].cook_time_s,
                        "price_vnd": sum(mi.price_vnd for mi in banquet_items),
                    })
                else:
                    codes = [m.ordered_item_code or "M1" for m in mates]
                    self.pending_customer_orders.append({
                        "ped_id": p.ped_id,
                        "group_id": p.group_id,
                        "table": p.assigned_table,
                        "item_code": codes[0],
                        "item_codes": codes,
                        "item": f"{item.name} (+{len(codes) - 1})" if len(codes) > 1 else item.name,
                        "cook_time_s": item.cook_time_s,
                        "price_vnd": sum(m.ordered_cost_vnd for m in mates),
                    })

    def drain_new_customer_orders(self) -> List[Dict[str, object]]:
        """Return newly placed seated-customer orders since last drain (non-duplicating)."""
        if self._drained_order_idx >= len(self.pending_customer_orders):
            return []
        new_orders = self.pending_customer_orders[self._drained_order_idx :]
        self._drained_order_idx = len(self.pending_customer_orders)
        return list(new_orders)

    @staticmethod
    def _min_robot_surface_gap(
        x: float,
        y: float,
        ped_r: float,
        robot_circles: Optional[List[Tuple[float, ...]]],
    ) -> float:
        if not robot_circles:
            return 99.0
        best = 99.0
        for rc in robot_circles:
            rx, ry, rr = rc[0], rc[1], rc[2]
            g = math.hypot(x - rx, y - ry) - (ped_r + rr)
            if g < best:
                best = g
        return best

    def _is_move_valid_for_ped(
        self,
        ped_idx: int,
        old_x: float,
        old_y: float,
        nx: float,
        ny: float,
        ped_r: float,
        ignore_robots: bool,
        robot_circles: Optional[List[Tuple[float, ...]]],
        peer_factor: float = cfg.PEDESTRIAN_PEER_HARD_FACTOR,
    ) -> bool:
        if not self._is_point_clear_of_static(nx, ny, ped_r + cfg.PEDESTRIAN_STATIC_PAD):
            return False

        # One-way velvet-rope queue barrier: LEAVING & PATROL pedestrians NEVER cut through the entrance queue!
        me = self.pedestrians[ped_idx]
        if (not ignore_robots) and (not me.in_entrance_queue) and me.state in ("LEAVING", "PATROL"):
            qx0, qy0, qx1, qy1 = cfg.ENTRANCE_QUEUE_NO_ENTRY_RECT
            if qx0 <= nx <= qx1 and qy0 <= ny <= qy1:
                was_inside = (qx0 <= old_x <= qx1 and qy0 <= old_y <= qy1)
                if not was_inside or (nx <= old_x + 1e-4 and ny <= old_y + 1e-4):
                    return False

        # Hard anti-overlap barrier against robots: humans NEVER walk into or through a robot.
        # Only moves that keep surface gap >= STOP_GAP (or strictly increase gap if already closer) are allowed.
        if not ignore_robots and robot_circles:
            for rc in robot_circles:
                rx, ry, rr = rc[0], rc[1], rc[2]
                old_gap = math.hypot(old_x - rx, old_y - ry) - (ped_r + rr)
                new_gap = math.hypot(nx - rx, ny - ry) - (ped_r + rr)
                if new_gap < cfg.PEDESTRIAN_ROBOT_STOP_GAP and new_gap <= old_gap + 1e-4:
                    return False

        # Soft-hard peer anti-overlap (relaxes slightly to shoulder-turn squeeze 0.72 during knot dispersion!)
        for j, other in enumerate(self.pedestrians):
            if j == ped_idx or other.state == "SEATED":
                continue
            min_d = peer_factor * (ped_r + other.radius)
            old_d = math.hypot(old_x - other.x, old_y - other.y)
            new_d = math.hypot(nx - other.x, ny - other.y)
            if new_d < min_d and new_d < old_d:
                return False

        return True

    def step_pedestrians(
        self,
        dt: float,
        robot_circles: Optional[List[Tuple[float, ...]]] = None,
    ) -> None:
        # Step Security Guard metering BEFORE moving pedestrians so newly admitted guest steps smoothly forward
        self._step_security_guard(dt, robot_circles)
        to_remove: List[int] = []

        # Package A v3 — Detect ANY trapped/crowded robot surrounded by >=2 humans (or robot watchdog flagged!)
        # Triggers 2-Ring Crowd Dispersion (outer ring 1.05-2.40m stops pushing inward & peels away;
        # inner ring <1.05m turns shoulders [0.72] and steps cleanly out so 360-deg rings dissolve in <2s!)
        trapped_robs: List[Tuple[float, float, float]] = []
        if self.package_a_antijam and robot_circles:
            for rc in robot_circles:
                rx, ry, rr = rc[0], rc[1], rc[2]
                r_spd = math.hypot(rc[3], rc[4]) if len(rc) >= 5 else 0.0
                r_flag = bool(rc[5]) if len(rc) >= 6 else False
                if r_flag or r_spd < cfg.PEDESTRIAN_STALLED_ROBOT_SPEED:
                    near_humans = sum(
                        1 for hp in self.pedestrians
                        if hp.state != "SEATED" and not hp.in_entrance_queue
                        and math.hypot(hp.x - rx, hp.y - ry) < 1.70
                    )
                    if r_flag or near_humans >= 2:
                        trapped_robs.append((rx, ry, rr))

        # Package A v2 — Solution 1: Group Stall Propagation!
        # If ANY walking group member stalls >= 0.40s or meets a slowed/close robot, immediately release
        # trailing group mates from rigid tailgating for 3.5s so they never trap the leader & robot (B4-B5 fix!)
        if self.package_a_antijam:
            stalled_groups: Set[int] = set()
            for gp in self.pedestrians:
                if gp.role != "CUSTOMER" or gp.state != "ENTERING" or gp.in_entrance_queue or gp.group_size < 2:
                    continue
                if gp.stall_s >= cfg.GROUP_STALL_PROPAGATE_S:
                    stalled_groups.add(gp.group_id)
                    continue
                if robot_circles:
                    for rc in robot_circles:
                        sg = math.hypot(gp.x - rc[0], gp.y - rc[1]) - (gp.radius + rc[2])
                        r_spd = math.hypot(rc[3], rc[4]) if len(rc) >= 5 else 0.0
                        if sg < cfg.PEDESTRIAN_ROBOT_YIELD_GAP or (
                            sg < cfg.PEDESTRIAN_STALLED_ROBOT_YIELD_GAP and r_spd < cfg.PEDESTRIAN_STALLED_ROBOT_SPEED
                        ):
                            stalled_groups.add(gp.group_id)
                            break
            if stalled_groups:
                avoid_robs = [(rc[0], rc[1], rc[2] + cfg.PEDESTRIAN_RADIUS + 0.35) for rc in (robot_circles or [])]
                for gp in self.pedestrians:
                    if (
                        gp.group_id in stalled_groups
                        and gp.state == "ENTERING"
                        and not gp.in_entrance_queue
                        and gp.group_member_idx >= 1
                        and gp.follow_suspend_s <= 0.1
                    ):
                        gp.following_group = False
                        gp.follow_suspend_s = cfg.GROUP_FOLLOW_SUSPEND_DURATION_S
                        goal_pt = gp.seat_approach if gp.seat_approach is not None else cfg.PEDESTRIAN_FALLBACK_WAYPOINT
                        gp.waypoints = self._human_router.route((gp.x, gp.y), goal_pt, avoid_circles=avoid_robs)
                        gp.target = gp.waypoints.pop(0) if gp.waypoints else goal_pt

        for i, p in enumerate(self.pedestrians):
            if p.state == "SEATED":
                p.vx, p.vy = 0.0, 0.0
                if self.package_a_antijam and p.waiting_for_food:
                    p.food_wait_s += dt
                    if p.food_wait_s < cfg.CUSTOMER_MAX_UNSERVED_WAIT_S:
                        continue
                    p.waiting_for_food = False
                    p.stay_timer_s = 1.0
                p.stay_timer_s -= dt
                if p.stay_timer_s <= 0.0:
                    stand_xy = p.seat_approach if p.seat_approach is not None else (p.x, p.y)
                    if not self._is_point_clear_of_static(stand_xy[0], stand_xy[1], p.radius + cfg.PEDESTRIAN_STATIC_PAD):
                        stand_xy = self._human_router.nearest_free_world(stand_xy)
                    # Wait politely in seat if a robot or another departing guest is right on top of the stand-up point
                    peer_at_stand = any(
                        j_p != i
                        and other_p.state == "LEAVING"
                        and math.hypot(stand_xy[0] - other_p.x, stand_xy[1] - other_p.y) < 0.56
                        for j_p, other_p in enumerate(self.pedestrians)
                    )
                    # Package A: cap simultaneous departing wave so 10 seated diners never flood aisles at once!
                    too_many_leaving = (
                        self.package_a_antijam
                        and sum(1 for other_p in self.pedestrians if other_p.state == "LEAVING") >= cfg.MAX_CONCURRENT_LEAVING
                    )
                    if (
                        too_many_leaving
                        or peer_at_stand
                        or (
                            not p.ignore_robots
                            and self._min_robot_surface_gap(stand_xy[0], stand_xy[1], p.radius, robot_circles)
                            < cfg.PEDESTRIAN_ROBOT_STOP_GAP + 0.05
                        )
                    ):
                        p.stay_timer_s = 0.8 if too_many_leaving else 0.5
                        continue
                    if p.assigned_table is not None and p.assigned_seat_id is not None:
                        self._occupied_seats.discard((p.assigned_table, p.assigned_seat_id))
                    p.x, p.y = stand_xy
                    exit_pt = self._choose_exit_for_customer(p)
                    p.exit_target = exit_pt
                    p.waypoints = self._human_router.route((p.x, p.y), exit_pt, avoid_queue_zone=True)
                    p.target = p.waypoints.pop(0) if p.waypoints else exit_pt
                    p.state = "LEAVING"
                continue

            # Queued customer behind Security Guard velvet rope: follow serpentine lane slots neatly & wait!
            if p.in_entrance_queue:
                qdx = p.target[0] - p.x
                qdy = p.target[1] - p.y
                qdist = math.hypot(qdx, qdy)
                if qdist <= 0.10:
                    p.queue_stall_s = 0.0
                    if p.waypoints:
                        p.target = p.waypoints.pop(0)
                    else:
                        p.vx, p.vy = 0.0, 0.0
                        p.heading = math.pi / 2.0  # Face North politely toward Security Guard
                else:
                    min_qspd = 1.25 if self.package_a_antijam else 1.05
                    qspd = min(max(p.speed, min_qspd), qdist / max(dt, 1e-3))
                    qvx, qvy = (qdx / qdist) * qspd, (qdy / qdist) * qspd
                    nx, ny = p.x + qvx * dt, p.y + qvy * dt
                    if self._is_move_valid_for_ped(i, p.x, p.y, nx, ny, p.radius, p.ignore_robots, robot_circles):
                        p.x, p.y = nx, ny
                        p.vx, p.vy = qvx, qvy
                        p.heading = math.atan2(qvy, qvx)
                        p.queue_stall_s = 0.0
                    else:
                        p.vx, p.vy = 0.0, 0.0
                        p.queue_stall_s += dt
                continue

            if p.follow_suspend_s > 0.0:
                p.follow_suspend_s = max(0.0, p.follow_suspend_s - dt)

            # Solution 3 / Package A: Leader-Follower Single-File Cohesion for entering dining groups (2-4 guests)!
            follow_pred: Optional[Pedestrian] = None
            follow_speed_scale = 1.0
            if (
                not p.ignore_robots
                and p.role == "CUSTOMER"
                and p.state == "ENTERING"
                and p.group_size >= 2
                and p.group_member_idx >= 1
                and (not self.package_a_antijam or p.follow_suspend_s <= 0.0)
            ):
                dist_tbl = (
                    math.hypot(p.x - p.table_center[0], p.y - p.table_center[1])
                    if p.table_center is not None
                    else 99.0
                )
                if dist_tbl > cfg.GROUP_PEEL_OFF_DIST_M:
                    best_m = -1
                    for other in self.pedestrians:
                        if (
                            other.role == "CUSTOMER"
                            and other.group_id == p.group_id
                            and other.state == "ENTERING"
                            and not other.in_entrance_queue
                            and other.group_member_idx < p.group_member_idx
                            and other.group_member_idx > best_m
                        ):
                            best_m = other.group_member_idx
                            follow_pred = other

            dx = p.target[0] - p.x
            dy = p.target[1] - p.y
            dist = math.hypot(dx, dy)

            reach_r = cfg.PEDESTRIAN_SEAT_REACH if (p.state == "ENTERING" and not p.waypoints) else cfg.PEDESTRIAN_WAYPOINT_REACH
            if dist < reach_r:
                if p.state == "PATROL":
                    if p.waypoints:
                        p.target = p.waypoints.pop(0)
                    elif p.patrol_idx >= 0 and not p.ignore_robots:
                        loop = cfg.STAFF_PATROL_LOOP
                        p.patrol_idx = (p.patrol_idx + p.patrol_dir) % len(loop)
                        nxt_goal = loop[p.patrol_idx]
                        p.waypoints = self._human_router.route((p.x, p.y), nxt_goal, avoid_queue_zone=True)
                        p.target = p.waypoints.pop(0) if p.waypoints else nxt_goal
                    else:
                        nxt_goal = self._pick_random_waypoint(avoid_xy=(p.x, p.y))
                        p.waypoints = self._human_router.route((p.x, p.y), nxt_goal, avoid_queue_zone=not p.ignore_robots)
                        p.target = p.waypoints.pop(0) if p.waypoints else nxt_goal
                elif p.state == "ENTERING":
                    if p.waypoints:
                        p.target = p.waypoints.pop(0)
                    else:
                        self._seat_customer(p)
                        continue
                elif p.state == "LEAVING":
                    if p.waypoints:
                        p.target = p.waypoints.pop(0)
                    else:
                        to_remove.append(i)
                        continue
                dx = p.target[0] - p.x
                dy = p.target[1] - p.y
                dist = max(math.hypot(dx, dy), 1e-6)

            # Aim cleanly behind group predecessor ONLY when full line-of-sight is clear (no planter/corner pulls!)
            if follow_pred is not None:
                fdx = follow_pred.x - p.x
                fdy = follow_pred.y - p.y
                fdist = math.hypot(fdx, fdy)
                if self.package_a_antijam:
                    los_clear = self._is_los_clear_for_ped(
                        p.x, p.y, follow_pred.x, follow_pred.y, p.radius + cfg.PEDESTRIAN_STATIC_PAD + 0.04
                    )
                else:
                    los_clear = self._is_point_clear_of_static(
                        0.5 * (p.x + follow_pred.x),
                        0.5 * (p.y + follow_pred.y),
                        p.radius + cfg.PEDESTRIAN_STATIC_PAD,
                    )
                if 0.05 < fdist <= 2.80 and los_clear:
                    p.following_group = True
                    dx, dy, dist = fdx, fdy, fdist
                    if fdist < cfg.GROUP_FOLLOW_SPACING_M - 0.14:
                        follow_speed_scale = 0.0
                    elif fdist < cfg.GROUP_FOLLOW_SPACING_M + 0.10:
                        follow_speed_scale = (fdist - (cfg.GROUP_FOLLOW_SPACING_M - 0.14)) / 0.24
                    elif fdist > 1.25:
                        follow_speed_scale = 1.15
                else:
                    if p.following_group:
                        # Leader rounded a corner -> re-anchor short corridor route to leader/seat!
                        p.following_group = False
                        goal_pt = p.seat_approach if p.seat_approach is not None else cfg.PEDESTRIAN_FALLBACK_WAYPOINT
                        p.waypoints = self._human_router.route((p.x, p.y), goal_pt)
                        p.target = p.waypoints.pop(0) if p.waypoints else goal_pt
                        dx, dy = p.target[0] - p.x, p.target[1] - p.y
                        dist = max(math.hypot(dx, dy), 1e-6)
                    if fdist < cfg.GROUP_FOLLOW_SPACING_M:
                        follow_speed_scale = 0.35
            elif p.following_group and p.state == "ENTERING":
                # Reached peel-off radius (<= 2.2 m of shared table) or leader seated -> peel off smoothly to own chair!
                p.following_group = False
                goal_pt = p.seat_approach if p.seat_approach is not None else cfg.PEDESTRIAN_FALLBACK_WAYPOINT
                p.waypoints = self._human_router.route((p.x, p.y), goal_pt)
                p.target = p.waypoints.pop(0) if p.waypoints else goal_pt
                dx, dy = p.target[0] - p.x, p.target[1] - p.y
                dist = max(math.hypot(dx, dy), 1e-6)

            eff_speed = p.speed * follow_speed_scale
            ux_des = dx / max(dist, 1e-6)
            uy_des = dy / max(dist, 1e-6)
            des_vx = ux_des * eff_speed
            des_vy = uy_des * eff_speed

            # Deterministic straight-line mode for scripted blind-obstacle QA tests (ignore_robots=True)
            if p.ignore_robots:
                nx = p.x + des_vx * dt
                ny = p.y + des_vy * dt
                if self._is_move_valid_for_ped(i, p.x, p.y, nx, ny, p.radius, True, robot_circles):
                    p.x, p.y = nx, ny
                    p.vx, p.vy = des_vx, des_vy
                    if eff_speed > 0.05:
                        p.heading = math.atan2(des_vy, des_vx)
                else:
                    p.vx, p.vy = 0.0, 0.0
                continue

            # Gentle repulsive steering from static obstacles
            rep_x, rep_y = 0.0, 0.0
            cx = np.clip(p.x, self.static_aabbs[:, 0], self.static_aabbs[:, 2])
            cy = np.clip(p.y, self.static_aabbs[:, 1], self.static_aabbs[:, 3])
            ddx = p.x - cx
            ddy = p.y - cy
            d = np.hypot(ddx, ddy)
            influence = p.radius + cfg.PEDESTRIAN_WALL_INFLUENCE
            if p.state == "ENTERING" and not p.waypoints and dist < 1.0:
                influence = p.radius + 0.14
            near_idx = np.where((d < influence) & (d > 1e-6))[0]
            for idx in near_idx:
                strength = ((influence - d[idx]) / influence) ** 2 * cfg.PEDESTRIAN_WALL_GAIN
                rep_x += (ddx[idx] / d[idx]) * strength
                rep_y += (ddy[idx] / d[idx]) * strength

            # Solution 1: Social Force Predictive Keep-Right Lane Formation (1.85 m lookahead!)
            # Opposing & converging humans smoothly drift to their RIGHT side early -> 2 tidy parallel lanes!
            right_x, right_y = uy_des, -ux_des  # Right-hand perpendicular in right-handed (X right, Y up) frame!
            for j, other in enumerate(self.pedestrians):
                if i == j or other.state == "SEATED":
                    continue
                pdx = p.x - other.x
                pdy = p.y - other.y
                pd = math.hypot(pdx, pdy)
                if pd < 1e-6 or pd > cfg.PEDESTRIAN_PEER_ANTICIPATE_DIST:
                    continue
                same_group_pred = (
                    follow_pred is not None and other.ped_id == follow_pred.ped_id
                )

                # Predictive Keep-Right lane split for oncoming or stalled peers ahead (only when overlapping < 0.62 m!)
                if (not same_group_pred) and (not other.in_entrance_queue) and eff_speed > 0.08:
                    to_ox = other.x - p.x
                    to_oy = other.y - p.y
                    fwd_p = to_ox * ux_des + to_oy * uy_des
                    lat_p = to_ox * right_x + to_oy * right_y
                    if 0.08 < fwd_p < cfg.PEDESTRIAN_PEER_ANTICIPATE_DIST and -0.58 < lat_p < 0.62:
                        o_spd = math.hypot(other.vx, other.vy)
                        oncoming = (o_spd > 0.10 and ((other.vx * ux_des + other.vy * uy_des) / o_spd) < -0.20)
                        slow_ahead = o_spd < 0.18
                        if oncoming or slow_ahead:
                            ant_u = (cfg.PEDESTRIAN_PEER_ANTICIPATE_DIST - pd) / cfg.PEDESTRIAN_PEER_ANTICIPATE_DIST
                            lat_bias = cfg.PEDESTRIAN_PEER_KEEP_RIGHT_GAIN * ant_u * p.speed
                            # Steer cleanly RIGHT (if slow blocker is already blocking our right, gently pass left)
                            side_sign = -0.75 if (slow_ahead and lat_p > 0.20) else 1.0
                            rep_x += side_sign * right_x * lat_bias
                            rep_y += side_sign * right_y * lat_bias

                # Close-range separation: 65% radial + 35% right-hand tangential passing (breaks nose-to-nose blocks!)
                min_sep = p.radius + other.radius + cfg.PEDESTRIAN_PEER_SEP
                if pd < min_sep:
                    push = ((min_sep - pd) / min_sep) * cfg.PEDESTRIAN_PEER_GAIN
                    nx_p = pdx / pd
                    ny_p = pdy / pd
                    if same_group_pred:
                        rep_x += nx_p * push * 0.60
                        rep_y += ny_p * push * 0.60
                    else:
                        # Tangential right-hand slide (-ny_p, +nx_p) keeps opposing people gliding smoothly past each other
                        rep_x += (0.65 * nx_p - 0.35 * ny_p) * push
                        rep_y += (0.65 * ny_p + 0.35 * nx_p) * push

            # Hierarchical Human-Robot Interaction + Dead-Zone Clear (0.48-0.95m) + Anti-Standoff Dispersion:
            #  - Robot moving freely (spd >= 0.28 m/s) & gap > 0.48 m: ZERO human push -> robot avoids FIRST via LiDAR!
            #  - Package A v2: Robot slowed/stalled (spd < 0.28 m/s) within 0.48-0.95 m in front/beside human ->
            #    human immediately detects robot cannot bypass alone & steps cleanly right/aside (eliminates R4 vs N32 dead-zone!)
            #  - STOP_GAP < Gap <= YIELD_GAP (0.48 m): strong cooperative lateral + radial sidestep.
            #  - Gap <= STOP_GAP (0.10 m): hard barrier inside `_is_move_valid_for_ped` guarantees 0 robot penetration!
            yielding_to_robot = False
            nearest_rob: Optional[Tuple[float, float, float, float]] = None
            standoff_rob: Optional[Tuple[float, float, float, float]] = None
            if robot_circles:
                for rc in robot_circles:
                    rx, ry, rr = rc[0], rc[1], rc[2]
                    r_has_vel = len(rc) >= 5
                    r_spd = math.hypot(rc[3], rc[4]) if r_has_vel else 99.0
                    rdx = p.x - rx
                    rdy = p.y - ry
                    rd = math.hypot(rdx, rdy)
                    surf_gap = rd - (p.radius + rr)
                    if standoff_rob is None or surf_gap < standoff_rob[3]:
                        standoff_rob = (rx, ry, rr, surf_gap)

                    # Check if stalled/slowed robot is in the 0.48-0.95 m dead-zone ahead/beside human
                    stalled_deadzone = False
                    if (
                        self.package_a_antijam
                        and r_has_vel
                        and r_spd < cfg.PEDESTRIAN_STALLED_ROBOT_SPEED
                        and cfg.PEDESTRIAN_ROBOT_YIELD_GAP <= surf_gap < cfg.PEDESTRIAN_STALLED_ROBOT_YIELD_GAP
                    ):
                        fwd_to_rob = (rx - p.x) * ux_des + (ry - p.y) * uy_des
                        if fwd_to_rob > -0.25 or surf_gap < 0.72:
                            stalled_deadzone = True

                    if surf_gap < cfg.PEDESTRIAN_ROBOT_YIELD_GAP or stalled_deadzone:
                        yielding_to_robot = True
                        if nearest_rob is None or surf_gap < nearest_rob[3]:
                            nearest_rob = (rx, ry, rr, surf_gap)
                        nx_u = (rdx / rd) if rd > 1e-5 else 1.0
                        ny_u = (rdy / rd) if rd > 1e-5 else 0.0
                        # Human's own right-hand tangent (-ny_u, +nx_u): complementary to robot's right-hand rule!
                        tx_u, ty_u = -ny_u, nx_u
                        if surf_gap < cfg.PEDESTRIAN_ROBOT_YIELD_GAP:
                            urgency = (cfg.PEDESTRIAN_ROBOT_YIELD_GAP - max(0.0, surf_gap)) / cfg.PEDESTRIAN_ROBOT_YIELD_GAP
                            push_r = urgency * cfg.PEDESTRIAN_ROBOT_YIELD_GAIN
                            push_t = 0.65 * urgency * p.speed
                        else:
                            # Smooth courteous pull-over out of the 0.48-0.95 m dead-zone when robot is slowed/stopped
                            dz_span = max(0.10, cfg.PEDESTRIAN_STALLED_ROBOT_YIELD_GAP - cfg.PEDESTRIAN_ROBOT_YIELD_GAP)
                            dz_u = 0.45 + 0.55 * (cfg.PEDESTRIAN_STALLED_ROBOT_YIELD_GAP - surf_gap) / dz_span
                            push_r = dz_u * 0.85 * p.speed
                            push_t = dz_u * 1.15 * p.speed
                        rep_x += nx_u * push_r + tx_u * push_t
                        rep_y += ny_u * push_r + ty_u * push_t

            # Package A v3: 2-Ring Crowd Bubble Dispersion around any trapped/crowded robot (breaks B9-B10 8-person cage!)
            near_trapped_gap = 99.0
            near_trapped_rob: Optional[Tuple[float, float, float]] = None
            if self.package_a_antijam and trapped_robs:
                for trx, try_, trr in trapped_robs:
                    tg = math.hypot(p.x - trx, p.y - try_) - (p.radius + trr)
                    if tg < near_trapped_gap:
                        near_trapped_gap = tg
                        near_trapped_rob = (trx, try_, trr)
                if near_trapped_rob is not None and near_trapped_gap < cfg.PEDESTRIAN_OUTER_RING_RADIUS:
                    trx, try_, trr = near_trapped_rob
                    tdx, tdy = p.x - trx, p.y - try_
                    td = max(math.hypot(tdx, tdy), 1e-5)
                    tux, tuy = tdx / td, tdy / td  # Unit vector pointing OUTWARD away from trapped robot!
                    if near_trapped_gap >= 1.05:
                        # OUTER RING (1.05..2.40 m): Cancel any inward velocity compressing the knot & peel tangentially away!
                        inward_dot = des_vx * (-tux) + des_vy * (-tuy)
                        if inward_dot > 0.0:
                            des_vx += tux * inward_dot * 1.15
                            des_vy += tuy * inward_dot * 1.15
                        rep_x += (tux * 0.55 - tuy * 0.90) * p.speed
                        rep_y += (tuy * 0.55 + tux * 0.90) * p.speed
                    else:
                        # INNER RING (< 1.05 m): Strong outward + right-hand escape to open a wide corridor immediately!
                        yielding_to_robot = True
                        if nearest_rob is None or near_trapped_gap < nearest_rob[3]:
                            nearest_rob = (trx, try_, trr, near_trapped_gap)
                        rep_x += (tux * 1.05 - tuy * 0.95) * p.speed * 1.45
                        rep_y += (tuy * 1.05 + tux * 0.95) * p.speed * 1.45

            # Mutual-standoff dispersion: if trapped in a crowd ring around a robot >= 0.65 s, step away cleanly!
            in_standoff = (
                p.stall_s >= cfg.PEDESTRIAN_STANDOFF_YIELD_S
                and standoff_rob is not None
                and standoff_rob[3] < 1.35
            )
            if in_standoff and standoff_rob is not None:
                yielding_to_robot = True
                if nearest_rob is None:
                    nearest_rob = standoff_rob
                rx, ry, _, _ = standoff_rob
                rdx, rdy = p.x - rx, p.y - ry
                rd = max(math.hypot(rdx, rdy), 1e-5)
                ux, uy = rdx / rd, rdy / rd
                rep_x += (ux * 0.70 - uy * 0.75) * p.speed * 1.4
                rep_y += (uy * 0.70 + ux * 0.75) * p.speed * 1.4

            tgt_vx = des_vx + rep_x
            tgt_vy = des_vy + rep_y
            max_spd = max(p.speed, eff_speed)
            vmag = math.hypot(tgt_vx, tgt_vy)
            if vmag > max_spd and vmag > 1e-6:
                tgt_vx = (tgt_vx / vmag) * max_spd
                tgt_vy = (tgt_vy / vmag) * max_spd

            # Solution 1: Low-pass velocity inertia (eliminates twitchy back-and-forth jitter!)
            v_alpha = 0.72 if yielding_to_robot else cfg.PEDESTRIAN_VEL_SMOOTH_ALPHA
            vx = (1.0 - v_alpha) * p.vx + v_alpha * tgt_vx
            vy = (1.0 - v_alpha) * p.vy + v_alpha * tgt_vy

            # Candidate move priority: smoothed -> raw target -> right-hand slide -> escape fan -> WAIT!
            moved = False
            candidates = [(vx, vy), (tgt_vx, tgt_vy), (vx, 0.0), (0.0, vy)]
            near_standoff = standoff_rob if (standoff_rob is not None and standoff_rob[3] < 1.35) else None
            ref_rob = nearest_rob if nearest_rob is not None else (near_standoff if p.stall_s >= 0.35 else None)
            if (yielding_to_robot or p.stall_s >= 0.35) and ref_rob is not None:
                rx, ry, _, _ = ref_rob
                rdx, rdy = p.x - rx, p.y - ry
                rd = max(math.hypot(rdx, rdy), 1e-5)
                ux, uy = rdx / rd, rdy / rd
                step_spd = 0.78 * p.speed
                candidates.extend([
                    ((ux * 0.55 - uy * 0.85) * step_spd, (uy * 0.55 + ux * 0.85) * step_spd),
                    ((ux * 0.55 + uy * 0.85) * step_spd, (uy * 0.55 - ux * 0.85) * step_spd),
                    (ux * step_spd, uy * step_spd),
                    (-uy * step_spd, ux * step_spd),
                    (uy * step_spd, -ux * step_spd),
                    ((-ux * 0.35 - uy * 0.94) * step_spd, (-uy * 0.35 + ux * 0.94) * step_spd),
                    ((-ux * 0.35 + uy * 0.94) * step_spd, (-uy * 0.35 - ux * 0.94) * step_spd),
                ])
            elif p.stall_s >= 0.30:
                # Pure human-human corridor knot: prioritize RIGHT-hand sidestep first!
                base_ang = math.atan2(dy, dx)
                step_spd = 0.75 * p.speed
                for d_ang in (-0.85, -1.45, 0.85, 1.45, math.pi):
                    a = base_ang + d_ang
                    candidates.append((math.cos(a) * step_spd, math.sin(a) * step_spd))

            old_x, old_y = p.x, p.y
            allow_squeeze = (
                self.package_a_antijam
                and (p.stall_s >= 0.80 or (near_trapped_rob is not None and near_trapped_gap < 1.45))
            )
            eff_peer_factor = cfg.PEDESTRIAN_SQUEEZE_PEER_FACTOR if allow_squeeze else cfg.PEDESTRIAN_PEER_HARD_FACTOR
            for cvx, cvy in candidates:
                if abs(cvx) < 1e-5 and abs(cvy) < 1e-5:
                    continue
                nx = p.x + cvx * dt
                ny = p.y + cvy * dt
                if self._is_move_valid_for_ped(
                    i, p.x, p.y, nx, ny, p.radius, False, robot_circles, peer_factor=eff_peer_factor
                ):
                    p.x, p.y = nx, ny
                    p.vx, p.vy = cvx, cvy
                    if math.hypot(cvx, cvy) > 0.08:
                        des_h = math.atan2(cvy, cvx)
                        diff_h = (des_h - p.heading + math.pi) % (2.0 * math.pi) - math.pi
                        max_dh = cfg.PEDESTRIAN_HEADING_MAX_RATE * dt
                        p.heading = (p.heading + max(-max_dh, min(max_dh, diff_h)) + math.pi) % (2.0 * math.pi) - math.pi
                    moved = True
                    break

            step_moved = math.hypot(p.x - old_x, p.y - old_y)
            # Don't count polite group leader-following throttle as a stall ONLY when the leader is actually moving!
            # (Fixes N31 B4-B5 chain lockup where stopped followers previously never accumulated stall_s!)
            pred_moving = (
                follow_pred is not None
                and ((not self.package_a_antijam) or math.hypot(follow_pred.vx, follow_pred.vy) >= 0.22)
            )
            if (moved and step_moved >= 0.08 * dt) or (pred_moving and follow_speed_scale < 0.25):
                p.stall_s = max(0.0, p.stall_s - 0.8 * dt)
            else:
                p.stall_s += dt

            # Package A: If a group follower stalls >= 0.80 s around a corner/crowd, immediately drop following
            # for 3.5 s and route cleanly via A* so followers NEVER loop-jam into planters/tables!
            if (
                self.package_a_antijam
                and p.following_group
                and p.state == "ENTERING"
                and p.stall_s >= cfg.GROUP_FOLLOW_STALL_SUSPEND_S
            ):
                p.following_group = False
                p.follow_suspend_s = cfg.GROUP_FOLLOW_SUSPEND_DURATION_S
                p.stall_s = 0.0
                goal_pt = p.seat_approach if p.seat_approach is not None else cfg.PEDESTRIAN_FALLBACK_WAYPOINT
                avoid_all = [(rc[0], rc[1], rc[2] + p.radius + 0.35) for rc in (robot_circles or [])]
                p.waypoints = self._human_router.route((p.x, p.y), goal_pt, avoid_circles=avoid_all)
                p.target = p.waypoints.pop(0) if p.waypoints else goal_pt

            # Solution 4 + Package A v3: Dynamic crowd-jam detour (faster 1.0s detour when near a trapped robot!)
            reroute_thresh = (
                1.00
                if (self.package_a_antijam and near_trapped_rob is not None and near_trapped_gap < cfg.PEDESTRIAN_OUTER_RING_RADIUS)
                else cfg.PEDESTRIAN_STALL_REROUTE_S
            )
            if p.stall_s >= reroute_thresh:
                p.stall_s = 0.0
                if self.package_a_antijam:
                    p.following_group = False
                    p.follow_suspend_s = cfg.GROUP_FOLLOW_SUSPEND_DURATION_S
                avoid_all = [
                    (rc[0], rc[1], rc[2] + p.radius + (0.85 if (self.package_a_antijam and any(abs(rc[0] - tx) < 0.1 and abs(rc[1] - ty) < 0.1 for tx, ty, _ in trapped_robs)) else 0.38))
                    for rc in (robot_circles or [])
                ]
                for j_o, other_o in enumerate(self.pedestrians):
                    if j_o != i and other_o.state != "SEATED" and (not other_o.in_entrance_queue) and other_o.stall_s >= 0.90:
                        avoid_all.append((other_o.x, other_o.y, other_o.radius + 0.15))
                if p.state == "PATROL":
                    if p.patrol_idx >= 0:
                        loop = cfg.STAFF_PATROL_LOOP
                        nxt_goal = loop[p.patrol_idx]
                        p.waypoints = self._human_router.route((p.x, p.y), nxt_goal, avoid_circles=avoid_all, avoid_queue_zone=True)
                        p.target = p.waypoints.pop(0) if p.waypoints else nxt_goal
                    else:
                        nxt_goal = self._pick_random_waypoint(avoid_xy=(p.x, p.y))
                        p.waypoints = self._human_router.route((p.x, p.y), nxt_goal, avoid_circles=avoid_all, avoid_queue_zone=True)
                        p.target = p.waypoints.pop(0) if p.waypoints else nxt_goal
                elif p.state == "ENTERING":
                    goal_pt = p.seat_approach if p.seat_approach is not None else cfg.PEDESTRIAN_FALLBACK_WAYPOINT
                    if math.hypot(p.x - goal_pt[0], p.y - goal_pt[1]) < 1.25:
                        self._seat_customer(p)
                        continue
                    p.waypoints = self._human_router.route((p.x, p.y), goal_pt, avoid_circles=avoid_all)
                    p.target = p.waypoints.pop(0) if p.waypoints else goal_pt
                elif p.state == "LEAVING":
                    exit_pt = self._choose_exit_for_customer(p, avoid_current=True)
                    p.exit_target = exit_pt
                    p.waypoints = self._human_router.route((p.x, p.y), exit_pt, avoid_circles=avoid_all, avoid_queue_zone=True)
                    p.target = p.waypoints.pop(0) if p.waypoints else exit_pt

            if not moved:
                if yielding_to_robot:
                    p.vx, p.vy = 0.0, 0.0
                elif p.state == "PATROL":
                    if p.patrol_idx >= 0:
                        loop = cfg.STAFF_PATROL_LOOP
                        nxt_goal = loop[p.patrol_idx]
                        p.waypoints = self._human_router.route((p.x, p.y), nxt_goal, avoid_queue_zone=True)
                        p.target = p.waypoints.pop(0) if p.waypoints else nxt_goal
                    else:
                        nxt_goal = self._pick_random_waypoint(avoid_xy=(p.x, p.y))
                        p.waypoints = self._human_router.route((p.x, p.y), nxt_goal, avoid_queue_zone=True)
                        p.target = p.waypoints.pop(0) if p.waypoints else nxt_goal
                elif p.state == "ENTERING" and not p.waypoints and dist < 1.25:
                    self._seat_customer(p)
                elif p.state == "LEAVING":
                    if not self._is_point_clear_of_static(p.x, p.y, p.radius + cfg.PEDESTRIAN_STATIC_PAD):
                        p.x, p.y = self._human_router.nearest_free_world((p.x, p.y))
                        exit_pt = p.exit_target if p.exit_target is not None else self._choose_exit_for_customer(p)
                        p.exit_target = exit_pt
                        p.waypoints = self._human_router.route((p.x, p.y), exit_pt, avoid_queue_zone=True)
                        p.target = p.waypoints.pop(0) if p.waypoints else exit_pt
                    else:
                        p.vx, p.vy = 0.0, 0.0
                else:
                    p.vx, p.vy = 0.0, 0.0

        for idx in reversed(to_remove):
            self.pedestrians.pop(idx)

    def get_dynamic_circles(
        self,
        extra_circles: Optional[List[Tuple[float, float, float]]] = None,
    ) -> np.ndarray:
        circles = [(p.x, p.y, p.radius) for p in self.pedestrians if p.state != "SEATED"]
        if extra_circles:
            circles.extend(extra_circles)
        if not circles:
            return np.empty((0, 3), dtype=np.float64)
        return np.array(circles, dtype=np.float64)

    def check_robot_collision(
        self,
        x: float,
        y: float,
        radius: float = cfg.ROBOT_RADIUS,
        include_pedestrians: bool = True,
    ) -> Tuple[bool, str]:
        if not self._is_point_clear_of_static(x, y, radius):
            return True, "static"
        if include_pedestrians:
            for p in self.pedestrians:
                if p.state == "SEATED":
                    continue
                if math.hypot(x - p.x, y - p.y) < (radius + p.radius - 0.01):
                    return True, f"pedestrian_{p.ped_id}"
        return False, ""

    def check_robot_approaching_pedestrian(
        self,
        old_x: float,
        old_y: float,
        new_x: float,
        new_y: float,
        radius: float = cfg.ROBOT_RADIUS,
    ) -> bool:
        """Return True ONLY if a Manual robot's candidate step moves closer into a walking/standing human."""
        for p in self.pedestrians:
            if p.state == "SEATED":
                continue
            min_d = radius + p.radius + 0.02
            old_d = math.hypot(old_x - p.x, old_y - p.y)
            new_d = math.hypot(new_x - p.x, new_y - p.y)
            if new_d < min_d and new_d < old_d - 1e-5:
                return True
        return False

    def find_table_at_point(self, x: float, y: float) -> Optional[cfg.TableSpec]:
        for tbl in self.tables:
            tw, th = tbl.size
            cx, cy = tbl.center
            if abs(x - cx) <= (tw / 2.0 + cfg.TABLE_CLICK_PAD_X) and abs(y - cy) <= (th / 2.0 + cfg.TABLE_CLICK_PAD_Y):
                return tbl
        return None

    def is_point_on_pass_counter(self, x: float, y: float) -> bool:
        c = cfg.PASS_COUNTER_RECT
        px, py = cfg.PASS_COUNTER_CLICK_PAD_X, cfg.PASS_COUNTER_CLICK_PAD_Y
        return (c.x - px <= x <= c.x + c.w + px) and (c.y - py <= y <= c.y + c.h + py)

    def reset_people(
        self,
        num_customers: int = cfg.STAGE1_INITIAL_CUSTOMERS,
        num_walkers: int = cfg.STAGE1_INITIAL_WALKERS,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
    ) -> None:
        self.pedestrians.clear()
        self._occupied_seats.clear()
        self._pending_door_arrivals.clear()
        self.pending_customer_orders.clear()
        self._group_orders_placed.clear()
        self._group_orders_delivered.clear()
        self._drained_order_idx = 0
        self._next_ped_id = 1
        self._next_group_id = 1
        self.guard_cooldown_s = 0.0
        self.guard_open_timer_s = 0.0
        self.guard_gate_open = False
        self.guard_hold_reason = ""
        self.guard_admitted_count = 0
        self.guard_active_group_id = None
        self.guard_active_group_table = None
        self.user_spawn_cooldown_s = 0.0
        self._recent_zones.clear()
        for _ in range(num_walkers):
            self.spawn_continuous_walker(robot_positions=robot_positions)
        for _ in range(num_customers):
            self.spawn_random_customer(at_entrance=True, robot_positions=robot_positions)
