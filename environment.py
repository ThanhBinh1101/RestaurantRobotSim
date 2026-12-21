"""
environment.py — Thế giới nhà hàng 26 m x 20 m: vật cản tĩnh, bàn ghế và người di chuyển.

Hai loại người (chướng ngại vật động, di chuyển liên tục):
  1. CUSTOMER (khách): vào từ cửa -> XẾP HÀNG theo dây nhung 3 làn -> BẢO VỆ mời vào khi
     còn ghế và cổng thông thoáng -> đi tới ghế trống -> ngồi xuống -> sau vài giây bấm nút
     GỌI ROBOT tại bàn -> ăn -> đứng dậy và ra về bằng LỐI RA gần nhất (VIP có lối riêng).
  2. STAFF (nhân viên): đi tuần liên tục theo vòng quanh khu ăn.

Robot KHÔNG đọc vị trí người từ đây: planner chỉ nhận điểm LiDAR (xem fleet.py).
Người tự nhường robot ở khoảng cách rất gần và không bao giờ đi xuyên qua robot.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple
import heapq
import math
import numpy as np

import config as cfg
import map_style as ms

Circle = Tuple[float, float, float]


@dataclass
class Pedestrian:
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

    role: str = "CUSTOMER"            # "CUSTOMER" | "STAFF"
    state: str = "ENTERING"           # "QUEUED" | "ENTERING" | "SEATED" | "LEAVING" | "PATROL"
    assigned_table: Optional[str] = None
    assigned_seat_id: Optional[int] = None
    seat_center: Optional[Tuple[float, float]] = None
    seat_approach: Optional[Tuple[float, float]] = None
    seat_facing: float = 0.0
    waypoints: List[Tuple[float, float]] = field(default_factory=list)
    stay_timer_s: float = 0.0
    call_timer_s: float = -1.0        # > 0: đếm ngược tới lúc bấm gọi robot
    ignore_robots: bool = False       # Chỉ dùng cho người "mù" trong bài kiểm thử
    stall_s: float = 0.0
    patrol_idx: int = -1
    patrol_dir: int = 1
    called_robot: bool = False        # Đã bấm nút gọi robot (đèn trên đầu khách)
    exit_point: Tuple[float, float] = cfg.EXIT_POS
    queue_slot: int = -1              # Ô đang được xếp trong hàng chờ (0 = đầu hàng, sát cổng)
    queue_cursor: int = -1            # Ô đang đi tới dọc theo hàng hình rắn


class _HumanAisleRouter:
    """A* 8 hướng cho người đi bộ, ưu tiên đi giữa lối đi (phạt nhẹ ô sát bàn ghế/tường)."""

    _DIRS_8: Tuple[Tuple[int, int, float], ...] = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356),
    )

    def __init__(self, width: float, height: float, static_aabbs: np.ndarray, res: float = cfg.HUMAN_ROUTER_GRID_RES) -> None:
        self.res = float(res)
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
        self._blocked_flat: List[bool] = self.blocked.ravel().tolist()
        self._cost_flat: List[float] = cost.ravel().tolist()

    def _w2g(self, x: float, y: float) -> Tuple[int, int]:
        c = max(0, min(self.cols - 1, int(math.floor(x / self.res))))
        r = max(0, min(self.rows - 1, int(math.floor(y / self.res))))
        return r, c

    def _g2w(self, r: int, c: int) -> Tuple[float, float]:
        return (c + 0.5) * self.res, (r + 0.5) * self.res

    def _nearest_free(self, r: int, c: int) -> Tuple[int, int]:
        if not self.blocked[r, c]:
            return r, c
        for rad in range(1, 10):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols and not self.blocked[nr, nc]:
                        return nr, nc
        return r, c

    def nearest_free_world(self, xy: Tuple[float, float]) -> Tuple[float, float]:
        return self._g2w(*self._nearest_free(*self._w2g(*xy)))

    def route(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        avoid_circles: Optional[List[Circle]] = None,
    ) -> List[Tuple[float, float]]:
        sr, sc = self._nearest_free(*self._w2g(*start_xy))
        gr, gc = self._nearest_free(*self._w2g(*goal_xy))
        if (sr, sc) == (gr, gc):
            return [goal_xy]

        rows, cols = self.rows, self.cols
        if avoid_circles:
            extra = self.blocked.copy()
            for ax, ay, ar in avoid_circles:
                if math.hypot(ax - start_xy[0], ay - start_xy[1]) <= ar + 0.15:
                    continue
                if math.hypot(ax - goal_xy[0], ay - goal_xy[1]) <= ar + 0.15:
                    continue
                c0 = max(0, int(math.floor((ax - ar) / self.res)))
                c1 = min(cols - 1, int(math.ceil((ax + ar) / self.res)))
                r0 = max(0, int(math.floor((ay - ar) / self.res)))
                r1 = min(rows - 1, int(math.ceil((ay + ar) / self.res)))
                for rr in range(r0, r1 + 1):
                    wy = (rr + 0.5) * self.res
                    for cc in range(c0, c1 + 1):
                        wx = (cc + 0.5) * self.res
                        if (wx - ax) ** 2 + (wy - ay) ** 2 <= ar * ar:
                            extra[rr, cc] = True
            extra[sr, sc] = False
            extra[gr, gc] = False
            blocked_flat = extra.ravel().tolist()
        else:
            blocked_flat = self._blocked_flat

        cost_flat = self._cost_flat
        size = rows * cols
        g_score = [float("inf")] * size
        parent = [-1] * size
        closed = bytearray(size)
        start_idx = sr * cols + sc
        goal_idx = gr * cols + gc
        g_score[start_idx] = 0.0
        open_heap: List[Tuple[float, float, int]] = [(math.hypot(gr - sr, gc - sc), 0.0, start_idx)]
        found = False
        while open_heap:
            _, cur_g, idx = heapq.heappop(open_heap)
            if closed[idx]:
                continue
            closed[idx] = 1
            if idx == goal_idx:
                found = True
                break
            r = idx // cols
            c = idx - r * cols
            for dr, dc, step_c in self._DIRS_8:
                nr, nc = r + dr, c + dc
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
                    heapq.heappush(open_heap, (ng + math.hypot(gr - nr, gc - nc), ng, nidx))

        if not found:
            if avoid_circles:
                return self.route(start_xy, goal_xy, avoid_circles=None)
            return [goal_xy]

        cells: List[Tuple[int, int]] = []
        cur = goal_idx
        while cur != -1:
            cells.append((cur // cols, cur % cols))
            cur = parent[cur]
        cells.reverse()
        pts = [self._g2w(r, c) for r, c in cells[1::4]]   # ~0.8 m một điểm
        pts.append(goal_xy)
        return pts


class RestaurantEnvironment:
    """Vật cản tĩnh, 17 bàn (102 ghế) và người di chuyển trong nhà hàng."""

    def __init__(
        self,
        num_staff: int = cfg.PEOPLE_STAFF_COUNT,
        num_customers: int = 0,
        seed: Optional[int] = cfg.DEFAULT_ENV_SEED,
        initial_robot_positions: Optional[List[Tuple[float, float]]] = None,
        auto_customers: bool = True,
    ) -> None:
        self.width = cfg.MAP_WIDTH
        self.height = cfg.MAP_HEIGHT
        self._rng = np.random.default_rng(seed)

        self.walls: List[cfg.RectSpec] = cfg.build_static_walls()
        self.tables: List[cfg.TableSpec] = cfg.build_restaurant_tables()
        self.kitchen_pickup = cfg.KITCHEN_PICKUP_POINT
        self.charging_docks = cfg.ROBOT_BAYS          # 5 trạm sạc S1–S5

        # Mọi vật cản tĩnh: tường, quầy, ghế bar, ghế chờ, chậu cây, mặt bàn, ghế
        self.static_rects: List[cfg.RectSpec] = list(self.walls)
        sr = cfg.BAR_STOOL_RADIUS
        for sx, sy in cfg.BAR_STOOL_POSITIONS:
            self.static_rects.append(cfg.RectSpec(sx - sr, sy - sr, 2.0 * sr, 2.0 * sr, "stool"))
        for bx, by, bw, bh in cfg.RECEPTION_BENCHES:
            self.static_rects.append(cfg.RectSpec(bx, by, bw, bh, "bench"))
        for px, py, pr in cfg.DECOR_PLANTS:
            self.static_rects.append(cfg.RectSpec(px - pr, py - pr, 2.0 * pr, 2.0 * pr, "plant"))
        for tbl in self.tables:
            tw, th = tbl.size
            cx, cy = tbl.center
            self.static_rects.append(cfg.RectSpec(cx - tw / 2.0, cy - th / 2.0, tw, th, "table"))
            self.static_rects.extend(tbl.chairs)

        self.static_aabbs: np.ndarray = np.array(
            [[r.x, r.y, r.x + r.w, r.y + r.h] for r in self.static_rects], dtype=np.float64
        )
        self._router = _HumanAisleRouter(self.width, self.height, self.static_aabbs)

        self.pedestrians: List[Pedestrian] = []
        self._occupied_seats: Set[Tuple[str, int]] = set()
        self._next_ped_id: int = 1
        self._pending_calls: List[str] = []
        self.auto_customers: bool = bool(auto_customers)
        self._spawn_timer_s: float = 1.0
        self._num_staff = int(num_staff)
        # Hàng chờ trước cổng + bảo vệ
        self.guard_gate_open: bool = False
        self._guard_open_timer_s: float = 0.0
        self._guard_release_timer_s: float = 0.0
        self._arrivals_pending: int = 0

        self.reset_people(num_staff, num_customers, initial_robot_positions)

    # ------------------------------------------------------------------
    # Truy vấn
    # ------------------------------------------------------------------
    def get_table_by_label(self, label: str) -> cfg.TableSpec:
        for tbl in self.tables:
            if tbl.label == label:
                return tbl
        raise KeyError(f"Không có bàn: {label}")

    def find_table_at_point(self, x: float, y: float) -> Optional[cfg.TableSpec]:
        for tbl in self.tables:
            tw, th = tbl.size
            cx, cy = tbl.center
            if abs(x - cx) <= tw / 2.0 + cfg.TABLE_CLICK_PAD_X and abs(y - cy) <= th / 2.0 + cfg.TABLE_CLICK_PAD_Y:
                return tbl
        return None

    def get_customer_counts(self) -> Tuple[int, int, int]:
        seated = sum(1 for p in self.pedestrians if p.role == "CUSTOMER" and p.state == "SEATED")
        walking = sum(1 for p in self.pedestrians if p.role == "CUSTOMER" and p.state != "SEATED")
        staff = sum(1 for p in self.pedestrians if p.role == "STAFF")
        return seated, walking, staff

    def get_table_seated_count(self, label: str) -> int:
        return sum(1 for p in self.pedestrians if p.assigned_table == label and p.state == "SEATED")

    def queue_count(self) -> int:
        return sum(1 for p in self.pedestrians if p.state == "QUEUED")

    def clear_table_call(self, label: str) -> None:
        """Robot đã phục vụ bàn -> tắt đèn gọi của khách ở bàn đó."""
        for p in self.pedestrians:
            if p.assigned_table == label:
                p.called_robot = False

    def drain_table_calls(self) -> List[str]:
        """Trả về danh sách bàn vừa bấm nút gọi robot (mỗi lần gọi chỉ trả một lần)."""
        calls, self._pending_calls = self._pending_calls, []
        return calls

    def get_dynamic_circles(self) -> np.ndarray:
        """Người đang đứng/đi (khách đang ngồi nằm trong ghế nên không tính)."""
        circles = [(p.x, p.y, p.radius) for p in self.pedestrians if p.state != "SEATED"]
        if not circles:
            return np.empty((0, 3), dtype=np.float64)
        return np.array(circles, dtype=np.float64)

    def check_robot_collision(
        self, x: float, y: float, radius: float = cfg.ROBOT_RADIUS, include_pedestrians: bool = True,
    ) -> Tuple[bool, str]:
        if not self._is_point_clear_of_static(x, y, radius):
            return True, "static"
        if include_pedestrians:
            for p in self.pedestrians:
                if p.state != "SEATED" and math.hypot(x - p.x, y - p.y) < radius + p.radius - 0.01:
                    return True, f"pedestrian_{p.ped_id}"
        return False, ""

    def _is_point_clear_of_static(self, x: float, y: float, radius: float) -> bool:
        if x - radius < 0.0 or x + radius > self.width or y - radius < 0.0 or y + radius > self.height:
            return False
        cx = np.clip(x, self.static_aabbs[:, 0], self.static_aabbs[:, 2])
        cy = np.clip(y, self.static_aabbs[:, 1], self.static_aabbs[:, 3])
        return bool(np.all((x - cx) ** 2 + (y - cy) ** 2 > radius * radius))

    # ------------------------------------------------------------------
    # Tạo / xoá người
    # ------------------------------------------------------------------
    def _spawn_point_ok(self, x: float, y: float, robot_positions: Optional[List[Tuple[float, float]]]) -> bool:
        r = cfg.PEDESTRIAN_RADIUS
        if not self._is_point_clear_of_static(x, y, r + cfg.PEDESTRIAN_SPAWN_CLEAR):
            return False
        if any(math.hypot(x - p.x, y - p.y) < 2.0 * r + 0.25 for p in self.pedestrians if p.state != "SEATED"):
            return False
        if robot_positions and any(
            math.hypot(x - rx, y - ry) < r + cfg.ROBOT_RADIUS + cfg.PEDESTRIAN_ROBOT_SPAWN_GAP
            for rx, ry in robot_positions
        ):
            return False
        return True

    def spawn_staff(self, robot_positions: Optional[List[Tuple[float, float]]] = None) -> Optional[Pedestrian]:
        loop = cfg.STAFF_PATROL_LOOP
        n_staff = sum(1 for p in self.pedestrians if p.role == "STAFF")
        p_dir = 1 if n_staff % 2 == 0 else -1
        offset = (n_staff * 3) % len(loop)
        for k in range(len(loop)):
            idx = (offset + k) % len(loop)
            sx, sy = loop[idx]
            if not self._spawn_point_ok(sx, sy, robot_positions):
                continue
            nxt = (idx + p_dir) % len(loop)
            wps = self._router.route((sx, sy), loop[nxt])
            first = wps.pop(0) if wps else loop[nxt]
            speed = float(self._rng.uniform(cfg.PEDESTRIAN_STAFF_SPEED_MIN, cfg.PEDESTRIAN_STAFF_SPEED_MAX))
            ang = math.atan2(first[1] - sy, first[0] - sx)
            ped = Pedestrian(
                ped_id=self._next_ped_id, x=sx, y=sy, vx=0.0, vy=0.0, heading=ang,
                radius=cfg.PEDESTRIAN_RADIUS, speed=speed, target=first, style_idx=0,
                role="STAFF", state="PATROL", waypoints=wps, patrol_idx=nxt, patrol_dir=p_dir,
            )
            self._next_ped_id += 1
            self.pedestrians.append(ped)
            return ped
        return None

    def spawn_customer(self, robot_positions: Optional[List[Tuple[float, float]]] = None) -> Optional[Pedestrian]:
        """Một khách vào từ cửa và đi tới một ghế trống bất kỳ."""
        n_cust = sum(1 for p in self.pedestrians if p.role == "CUSTOMER")
        if n_cust >= cfg.PEOPLE_MAX_CUSTOMERS:
            return None
        free = [(t, s) for t in self.tables for s in t.seats if (t.label, s.seat_id) not in self._occupied_seats]
        if not free:
            return None
        sx, sy = ms.GUARD_GATE_EXIT_PT
        if not self._spawn_point_ok(sx, sy, robot_positions):
            return None
        tbl, seat = free[int(self._rng.integers(0, len(free)))]
        approach = seat.approach_point
        if not self._is_point_clear_of_static(approach[0], approach[1], cfg.PEDESTRIAN_RADIUS + cfg.PEDESTRIAN_STATIC_PAD):
            approach = self._router.nearest_free_world(approach)
        wps = self._router.route((sx, sy), approach)
        first = wps.pop(0) if wps else approach
        speed = float(self._rng.uniform(cfg.PEDESTRIAN_SPEED_MIN, cfg.PEDESTRIAN_SPEED_MAX))
        ped = Pedestrian(
            ped_id=self._next_ped_id, x=sx, y=sy, vx=0.0, vy=0.0, heading=math.pi / 2.0,
            radius=cfg.PEDESTRIAN_RADIUS, speed=speed, target=first,
            style_idx=int(self._rng.integers(1, 8)),
            role="CUSTOMER", state="ENTERING", assigned_table=tbl.label, assigned_seat_id=seat.seat_id,
            seat_center=seat.seat_center, seat_approach=approach, seat_facing=seat.facing_rad, waypoints=wps,
        )
        self._occupied_seats.add((tbl.label, seat.seat_id))
        self._next_ped_id += 1
        self.pedestrians.append(ped)
        return ped

    # ------------------------------------------------------------------
    # Hàng chờ trước cổng & bảo vệ
    # ------------------------------------------------------------------
    _QUEUE_LEN = 12                    # 3 làn x 4 ô dây nhung
    _QUEUE_ENTRY = (11.62, 0.62)       # Chỗ khách bước vào từ cửa chính (cuối hàng)

    def _queue_point(self, idx: int) -> Tuple[float, float]:
        return self._QUEUE_ENTRY if idx >= self._QUEUE_LEN else ms.ENTRANCE_QUEUE_SLOTS[idx]

    def enqueue_customer(self, check_entry: bool = True) -> Optional[Pedestrian]:
        """Khách mới đến: vào cửa và đứng vào cuối hàng chờ."""
        n_q = self.queue_count()
        if n_q >= cfg.QUEUE_MAX_LEN:
            return None
        ex, ey = self._QUEUE_ENTRY
        if check_entry and any(math.hypot(ex - p.x, ey - p.y) < 2.0 * cfg.PEDESTRIAN_RADIUS + 0.05 for p in self.pedestrians):
            return None
        ped = Pedestrian(
            ped_id=self._next_ped_id, x=ex, y=ey, vx=0.0, vy=0.0, heading=math.pi / 2.0,
            radius=cfg.PEDESTRIAN_RADIUS, speed=float(self._rng.uniform(cfg.PEDESTRIAN_SPEED_MIN, cfg.PEDESTRIAN_SPEED_MAX)),
            target=(ex, ey), style_idx=int(self._rng.integers(1, 8)), role="CUSTOMER", state="QUEUED",
            queue_slot=n_q, queue_cursor=self._QUEUE_LEN,
        )
        self._next_ped_id += 1
        self.pedestrians.append(ped)
        return ped

    def _step_queued(self, p: Pedestrian, dt: float) -> None:
        """Khách trong hàng đi dọc dây nhung (hình rắn) tới ô của mình rồi đứng chờ."""
        tx, ty = self._queue_point(p.queue_cursor)
        dx, dy = tx - p.x, ty - p.y
        d = math.hypot(dx, dy)
        if d < 0.05 and p.queue_cursor > p.queue_slot:
            p.queue_cursor -= 1
            tx, ty = self._queue_point(p.queue_cursor)
            dx, dy = tx - p.x, ty - p.y
            d = math.hypot(dx, dy)
        # Không dẫm lên người đứng trước
        ahead = [o for o in self.pedestrians if o.state == "QUEUED" and o.queue_slot < p.queue_slot]
        step = min(d, 0.8 * p.speed * dt)
        if d > 1e-6 and step > 0.0:
            nx, ny = p.x + dx / d * step, p.y + dy / d * step
            if all(math.hypot(nx - o.x, ny - o.y) >= 2.0 * p.radius + 0.02 or
                   math.hypot(nx - o.x, ny - o.y) > math.hypot(p.x - o.x, p.y - o.y) for o in ahead):
                p.vx, p.vy = (nx - p.x) / dt, (ny - p.y) / dt
                p.x, p.y = nx, ny
                p.heading = math.atan2(dy, dx)
                return
        p.vx, p.vy = 0.0, 0.0
        if p.queue_slot == 0 and p.queue_cursor == 0:
            p.heading = math.pi / 2.0      # Đầu hàng nhìn vào cổng

    def _step_security_guard(self, dt: float, robot_circles: Optional[List[Circle]]) -> None:
        """Bảo vệ mời người đầu hàng vào khi: hết khoảng giãn cách, còn ghế, không có robot ở cổng,
        người trước đã qua khỏi cổng và số khách đang đi vào chưa quá nhiều."""
        self._guard_open_timer_s = max(0.0, self._guard_open_timer_s - dt)
        self._guard_release_timer_s = max(0.0, self._guard_release_timer_s - dt)
        self.guard_gate_open = self._guard_open_timer_s > 0.0
        head = next((p for p in self.pedestrians if p.state == "QUEUED" and p.queue_slot == 0), None)
        if head is None or head.queue_cursor != 0 or self._guard_release_timer_s > 0.0:
            return
        if math.hypot(head.x - ms.ENTRANCE_QUEUE_SLOTS[0][0], head.y - ms.ENTRANCE_QUEUE_SLOTS[0][1]) > 0.08:
            return
        gx, gy = ms.GUARD_GATE_EXIT_PT
        if robot_circles and any(math.hypot(gx - rx, gy - ry) < ms.GUARD_ROBOT_CLEAR_RADIUS for rx, ry, _ in robot_circles):
            return
        if any(p.state != "QUEUED" and p.state != "SEATED" and math.hypot(gx - p.x, gy - p.y) < ms.GUARD_PED_THROAT_RADIUS + 0.30
               for p in self.pedestrians):
            return
        inside = [p for p in self.pedestrians if p.role == "CUSTOMER" and p.state != "QUEUED"]
        if len(inside) >= cfg.PEOPLE_MAX_CUSTOMERS:
            return
        if sum(1 for p in inside if p.state == "ENTERING") >= ms.GUARD_MAX_ACTIVE_ENTERING:
            return
        free = [(t, s) for t in self.tables for s in t.seats if (t.label, s.seat_id) not in self._occupied_seats]
        if not free:
            return
        tbl, seat = free[int(self._rng.integers(0, len(free)))]
        approach = seat.approach_point
        if not self._is_point_clear_of_static(approach[0], approach[1], cfg.PEDESTRIAN_RADIUS + cfg.PEDESTRIAN_STATIC_PAD):
            approach = self._router.nearest_free_world(approach)
        head.state = "ENTERING"
        head.queue_slot = head.queue_cursor = -1
        head.assigned_table, head.assigned_seat_id = tbl.label, seat.seat_id
        head.seat_center, head.seat_approach, head.seat_facing = seat.seat_center, approach, seat.facing_rad
        self._occupied_seats.add((tbl.label, seat.seat_id))
        head.waypoints = self._router.route((gx, gy), approach)
        head.target = (gx, gy)
        for p in self.pedestrians:
            if p.state == "QUEUED":
                p.queue_slot -= 1
        self._guard_open_timer_s = ms.GUARD_OPEN_ANIM_S
        self._guard_release_timer_s = ms.GUARD_RELEASE_INTERVAL_S
        self.guard_gate_open = True

    def _choose_exit(self, p: Pedestrian) -> Tuple[float, float]:
        """Khách phòng VIP ra lối riêng của phòng; khách khác ra lối công cộng gần nhất."""
        pool = [d for d in ms.EXIT_DOORS if d.scope == p.assigned_table]
        if not pool:
            pool = [d for d in ms.EXIT_DOORS if d.scope == "PUBLIC"]
        best = min(pool, key=lambda d: math.hypot(d.exit_point[0] - p.x, d.exit_point[1] - p.y))
        return best.exit_point

    def remove_customer(self) -> bool:
        for idx in range(len(self.pedestrians) - 1, -1, -1):
            p = self.pedestrians[idx]
            if p.role == "CUSTOMER":
                self._release_seat(p)
                self.pedestrians.pop(idx)
                return True
        return False

    def add_scripted_pedestrian(
        self, start_xy: Tuple[float, float], target_xy: Tuple[float, float], speed: float = 0.75,
    ) -> Pedestrian:
        """Người đi thẳng, không nhường robot — dùng cho kiểm thử né vật cản."""
        ang = math.atan2(target_xy[1] - start_xy[1], target_xy[0] - start_xy[0])
        ped = Pedestrian(
            ped_id=self._next_ped_id, x=start_xy[0], y=start_xy[1],
            vx=speed * math.cos(ang), vy=speed * math.sin(ang), heading=ang,
            radius=cfg.PEDESTRIAN_RADIUS, speed=speed, target=target_xy, style_idx=0,
            role="STAFF", state="PATROL", ignore_robots=True,
        )
        self._next_ped_id += 1
        self.pedestrians.append(ped)
        return ped

    def reset_people(
        self,
        num_staff: Optional[int] = None,
        num_customers: int = 0,
        robot_positions: Optional[List[Tuple[float, float]]] = None,
    ) -> None:
        self.pedestrians.clear()
        self._occupied_seats.clear()
        self._pending_calls.clear()
        self.guard_gate_open = False
        self._guard_open_timer_s = 0.0
        self._guard_release_timer_s = 0.0
        self._arrivals_pending = 0
        self._next_ped_id = 1
        self._spawn_timer_s = 1.0
        n_staff = self._num_staff if num_staff is None else int(num_staff)
        for _ in range(n_staff):
            self.spawn_staff(robot_positions)
        for _ in range(num_customers):
            self.spawn_customer(robot_positions)
        if self.auto_customers:
            # Mở cửa đã có sẵn vài khách đứng xếp hàng
            for k in range(cfg.QUEUE_INITIAL):
                ped = self.enqueue_customer(check_entry=False)
                if ped is not None:
                    ped.x, ped.y = ms.ENTRANCE_QUEUE_SLOTS[k]
                    ped.queue_cursor = k

    def _release_seat(self, p: Pedestrian) -> None:
        if p.assigned_table is not None and p.assigned_seat_id is not None:
            self._occupied_seats.discard((p.assigned_table, p.assigned_seat_id))

    # ------------------------------------------------------------------
    # Mô phỏng chuyển động
    # ------------------------------------------------------------------
    @staticmethod
    def _min_robot_gap(x: float, y: float, r: float, robot_circles: Optional[List[Circle]]) -> float:
        if not robot_circles:
            return 99.0
        return min(math.hypot(x - rx, y - ry) - (r + rr) for rx, ry, rr in robot_circles)

    def _is_move_valid(
        self, i: int, old_x: float, old_y: float, nx: float, ny: float,
        ignore_robots: bool, robot_circles: Optional[List[Circle]],
    ) -> bool:
        me = self.pedestrians[i]
        if not self._is_point_clear_of_static(nx, ny, me.radius + cfg.PEDESTRIAN_STATIC_PAD):
            return False
        # Người không bao giờ tiến sát/đi xuyên qua robot
        if not ignore_robots and robot_circles:
            for rx, ry, rr in robot_circles:
                old_gap = math.hypot(old_x - rx, old_y - ry) - (me.radius + rr)
                new_gap = math.hypot(nx - rx, ny - ry) - (me.radius + rr)
                if new_gap < cfg.PEDESTRIAN_ROBOT_STOP_GAP and new_gap <= old_gap + 1e-4:
                    return False
        # Người không chồng lên nhau
        for j, other in enumerate(self.pedestrians):
            if j == i or other.state == "SEATED":
                continue
            min_d = cfg.PEDESTRIAN_PEER_HARD_FACTOR * (me.radius + other.radius)
            new_d = math.hypot(nx - other.x, ny - other.y)
            if new_d < min_d and new_d < math.hypot(old_x - other.x, old_y - other.y):
                return False
        return True

    def _set_route(self, p: Pedestrian, goal: Tuple[float, float], avoid: Optional[List[Circle]] = None) -> None:
        p.waypoints = self._router.route((p.x, p.y), goal, avoid_circles=avoid)
        p.target = p.waypoints.pop(0) if p.waypoints else goal

    def _next_patrol_goal(self, p: Pedestrian) -> Tuple[float, float]:
        loop = cfg.STAFF_PATROL_LOOP
        if p.patrol_idx < 0:
            return cfg.PEDESTRIAN_FALLBACK_WAYPOINT
        return loop[p.patrol_idx]

    def _seat_customer(self, p: Pedestrian) -> None:
        p.state = "SEATED"
        p.vx, p.vy = 0.0, 0.0
        p.heading = p.seat_facing
        if p.seat_center is not None:
            p.x, p.y = p.seat_center
        p.stay_timer_s = float(self._rng.uniform(*cfg.CUSTOMER_STAY_S))
        wants_robot = float(self._rng.random()) < cfg.CUSTOMER_CALL_PROB
        p.call_timer_s = float(self._rng.uniform(*cfg.CUSTOMER_CALL_DELAY_S)) if wants_robot else -1.0

    def _step_seated(self, p: Pedestrian, dt: float, robot_circles: Optional[List[Circle]]) -> None:
        p.vx, p.vy = 0.0, 0.0
        if p.call_timer_s > 0.0:
            p.call_timer_s -= dt
            if p.call_timer_s <= 0.0 and p.assigned_table is not None:
                self._pending_calls.append(p.assigned_table)
                p.called_robot = True
        p.stay_timer_s -= dt
        if p.stay_timer_s > 0.0:
            return
        stand = p.seat_approach if p.seat_approach is not None else (p.x, p.y)
        if self._min_robot_gap(stand[0], stand[1], p.radius, robot_circles) < cfg.PEDESTRIAN_ROBOT_STOP_GAP + 0.05:
            p.stay_timer_s = 0.5          # Robot đang đứng ngay chỗ đứng dậy -> chờ thêm
            return
        self._release_seat(p)
        p.x, p.y = stand
        p.state = "LEAVING"
        p.called_robot = False
        p.exit_point = self._choose_exit(p)
        self._set_route(p, p.exit_point)

    def step_pedestrians(self, dt: float, robot_circles: Optional[List[Circle]] = None) -> None:
        # Khách đến liên tục -> xếp hàng chờ bảo vệ mời vào
        if self.auto_customers:
            self._spawn_timer_s -= dt
            if self._spawn_timer_s <= 0.0:
                # Khách đến theo nhóm 1–4 người, lần lượt bước vào cuối hàng
                self._arrivals_pending += int(self._rng.integers(1, 5))
                self._spawn_timer_s = float(self._rng.uniform(*cfg.CUSTOMER_SPAWN_INTERVAL_S))
            if self._arrivals_pending > 0:
                if self.queue_count() >= cfg.QUEUE_MAX_LEN:
                    self._arrivals_pending = 0          # Hàng quá dài -> khách bỏ đi quán khác
                elif self.enqueue_customer() is not None:
                    self._arrivals_pending -= 1
        self._step_security_guard(dt, robot_circles)

        to_remove: List[int] = []
        for i, p in enumerate(self.pedestrians):
            if p.state == "SEATED":
                self._step_seated(p, dt, robot_circles)
                continue
            if p.state == "QUEUED":
                self._step_queued(p, dt)
                continue

            dx, dy = p.target[0] - p.x, p.target[1] - p.y
            dist = math.hypot(dx, dy)
            reach = cfg.PEDESTRIAN_SEAT_REACH if (p.state == "ENTERING" and not p.waypoints) else cfg.PEDESTRIAN_WAYPOINT_REACH
            if dist < reach:
                if p.waypoints:
                    p.target = p.waypoints.pop(0)
                elif p.state == "ENTERING":
                    self._seat_customer(p)
                    continue
                elif p.state == "LEAVING":
                    to_remove.append(i)
                    continue
                elif p.state == "PATROL":
                    if p.ignore_robots:
                        p.vx, p.vy = 0.0, 0.0
                        continue
                    p.patrol_idx = (p.patrol_idx + p.patrol_dir) % len(cfg.STAFF_PATROL_LOOP)
                    self._set_route(p, self._next_patrol_goal(p))
                dx, dy = p.target[0] - p.x, p.target[1] - p.y
                dist = max(math.hypot(dx, dy), 1e-6)

            ux, uy = dx / max(dist, 1e-6), dy / max(dist, 1e-6)
            des_vx, des_vy = ux * p.speed, uy * p.speed

            # Người "mù" trong kiểm thử: đi thẳng, chỉ dừng khi đụng vật cản tĩnh
            if p.ignore_robots:
                nx, ny = p.x + des_vx * dt, p.y + des_vy * dt
                if self._is_move_valid(i, p.x, p.y, nx, ny, True, robot_circles):
                    p.x, p.y, p.vx, p.vy = nx, ny, des_vx, des_vy
                    p.heading = math.atan2(des_vy, des_vx)
                else:
                    p.vx, p.vy = 0.0, 0.0
                continue

            # 1. Lực đẩy nhẹ khỏi tường/bàn ghế
            rep_x = rep_y = 0.0
            cx = np.clip(p.x, self.static_aabbs[:, 0], self.static_aabbs[:, 2])
            cy = np.clip(p.y, self.static_aabbs[:, 1], self.static_aabbs[:, 3])
            ddx, ddy = p.x - cx, p.y - cy
            d = np.hypot(ddx, ddy)
            influence = p.radius + (0.14 if (p.state == "ENTERING" and not p.waypoints and dist < 1.0) else cfg.PEDESTRIAN_WALL_INFLUENCE)
            for k in np.where((d < influence) & (d > 1e-6))[0]:
                s = ((influence - d[k]) / influence) ** 2 * cfg.PEDESTRIAN_WALL_GAIN
                rep_x += ddx[k] / d[k] * s
                rep_y += ddy[k] / d[k] * s

            # 2. Giữ khoảng cách với người khác (trượt sang phải để tránh nhau)
            for j, other in enumerate(self.pedestrians):
                if i == j or other.state == "SEATED":
                    continue
                pdx, pdy = p.x - other.x, p.y - other.y
                pd = math.hypot(pdx, pdy)
                min_sep = p.radius + other.radius + cfg.PEDESTRIAN_PEER_SEP
                if 1e-6 < pd < min_sep:
                    push = (min_sep - pd) / min_sep * cfg.PEDESTRIAN_PEER_GAIN
                    nxp, nyp = pdx / pd, pdy / pd
                    rep_x += (0.65 * nxp - 0.35 * nyp) * push
                    rep_y += (0.65 * nyp + 0.35 * nxp) * push

            # 3. Nhường robot khi đã rất gần (robot tự né bằng LiDAR từ xa trước)
            nearest: Optional[Tuple[float, float]] = None
            if robot_circles:
                best_gap = cfg.PEDESTRIAN_ROBOT_YIELD_GAP
                for rx, ry, rr in robot_circles:
                    rdx, rdy = p.x - rx, p.y - ry
                    rd = math.hypot(rdx, rdy)
                    gap = rd - (p.radius + rr)
                    if gap < cfg.PEDESTRIAN_ROBOT_YIELD_GAP and rd > 1e-5:
                        urg = (cfg.PEDESTRIAN_ROBOT_YIELD_GAP - max(0.0, gap)) / cfg.PEDESTRIAN_ROBOT_YIELD_GAP
                        nxu, nyu = rdx / rd, rdy / rd
                        rep_x += nxu * urg * cfg.PEDESTRIAN_ROBOT_YIELD_GAIN - nyu * 0.65 * urg * p.speed
                        rep_y += nyu * urg * cfg.PEDESTRIAN_ROBOT_YIELD_GAIN + nxu * 0.65 * urg * p.speed
                        if gap < best_gap:
                            best_gap = gap
                            nearest = (rx, ry)

            tgt_vx, tgt_vy = des_vx + rep_x, des_vy + rep_y
            vmag = math.hypot(tgt_vx, tgt_vy)
            if vmag > p.speed:
                tgt_vx, tgt_vy = tgt_vx / vmag * p.speed, tgt_vy / vmag * p.speed
            alpha = 0.72 if nearest is not None else cfg.PEDESTRIAN_VEL_SMOOTH_ALPHA
            vx = (1.0 - alpha) * p.vx + alpha * tgt_vx
            vy = (1.0 - alpha) * p.vy + alpha * tgt_vy

            # 4. Thử lần lượt các bước đi; không bước nào hợp lệ thì đứng chờ
            candidates = [(vx, vy), (tgt_vx, tgt_vy), (vx, 0.0), (0.0, vy)]
            if nearest is not None or p.stall_s >= 0.3:
                base = math.atan2(p.y - nearest[1], p.x - nearest[0]) if nearest is not None else math.atan2(dy, dx)
                step = 0.75 * p.speed
                for da in ((0.6, -0.6, 0.0, 1.2, -1.2) if nearest is not None else (-0.85, 0.85, -1.45, 1.45, math.pi)):
                    candidates.append((math.cos(base + da) * step, math.sin(base + da) * step))

            old_x, old_y = p.x, p.y
            moved = False
            for cvx, cvy in candidates:
                if abs(cvx) < 1e-5 and abs(cvy) < 1e-5:
                    continue
                nx, ny = p.x + cvx * dt, p.y + cvy * dt
                if self._is_move_valid(i, p.x, p.y, nx, ny, False, robot_circles):
                    p.x, p.y, p.vx, p.vy = nx, ny, cvx, cvy
                    if math.hypot(cvx, cvy) > 0.08:
                        dh = (math.atan2(cvy, cvx) - p.heading + math.pi) % (2.0 * math.pi) - math.pi
                        max_dh = cfg.PEDESTRIAN_HEADING_MAX_RATE * dt
                        p.heading = (p.heading + max(-max_dh, min(max_dh, dh)) + math.pi) % (2.0 * math.pi) - math.pi
                    moved = True
                    break
            if not moved:
                p.vx, p.vy = 0.0, 0.0

            if moved and math.hypot(p.x - old_x, p.y - old_y) >= 0.08 * dt:
                p.stall_s = max(0.0, p.stall_s - 0.8 * dt)
            else:
                p.stall_s += dt

            # 5. Kẹt lâu -> tìm đường vòng tránh robot và đám đông
            if p.stall_s >= cfg.PEDESTRIAN_STALL_REROUTE_S:
                p.stall_s = 0.0
                avoid = [(rx, ry, rr + p.radius + 0.38) for rx, ry, rr in (robot_circles or [])]
                avoid += [
                    (o.x, o.y, o.radius + 0.15) for j, o in enumerate(self.pedestrians)
                    if j != i and o.state != "SEATED" and o.stall_s >= 0.9
                ]
                if p.state == "ENTERING":
                    goal = p.seat_approach or cfg.PEDESTRIAN_FALLBACK_WAYPOINT
                    if math.hypot(p.x - goal[0], p.y - goal[1]) < 1.25:
                        self._seat_customer(p)
                        continue
                    self._set_route(p, goal, avoid)
                elif p.state == "LEAVING":
                    self._set_route(p, p.exit_point, avoid)
                else:
                    self._set_route(p, self._next_patrol_goal(p), avoid)

        for idx in reversed(to_remove):
            self.pedestrians.pop(idx)
