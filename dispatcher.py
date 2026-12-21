"""
dispatcher.py — Lập kế hoạch phục vụ: gán bàn đang chờ cho robot phù hợp.

Mỗi tick mô phỏng:
  1. Nhận các bàn vừa bấm nút gọi robot (từ khách đang ngồi) -> ghi vào sổ (SQLite).
  2. Đồng bộ trạng thái: robot nhận món -> DANG_GIAO, robot tới bàn -> HOAN_THANH.
     Robot bỏ dở (chuyển lái tay, hết pin, bị bớt khỏi đội) -> trả bàn về hàng chờ.
  3. Lập lịch: duyệt hàng chờ theo thứ tự (VIP trước, rồi ai gọi trước phục vụ trước),
     mỗi bàn chọn robot rảnh có CHI PHÍ nhỏ nhất:
         chi phí = quãng đường robot -> quầy ra món (đường chim bay)
                 + phạt nếu robot đang ở trong phòng kín (phải đi vòng)
                 + phạt nếu robot đang quay về (chưa dừng hẳn)
  4. Ước lượng ETA (thời gian tới bàn) cho mọi bàn đang được phục vụ.
"""

from typing import List, Optional, Tuple
import math

import config as cfg
from environment import RestaurantEnvironment
from fleet import FleetManager
from orders import ASSIGNED, DELIVERING, DONE, OrderBook, TableCall
from robot_agent import RobotAgent

NOMINAL_SPEED = 0.85   # m/s: tốc độ trung bình thực tế (tính cả tăng/giảm tốc, né vật cản)
DETOUR_FACTOR = 1.30   # Đường thực tế dài hơn đường chim bay khoảng 30%


def _path_remaining_m(agent: RobotAgent) -> float:
    """Quãng đường còn lại theo đường A*/Dijkstra hiện tại của robot."""
    plan = agent.navigator.current_plan
    if plan is None or not plan.success or not plan.path:
        return 0.0
    rx, ry = agent.robot.x, agent.robot.y
    path = plan.path
    k = min(range(len(path)), key=lambda i: (path[i][0] - rx) ** 2 + (path[i][1] - ry) ** 2)
    d = math.hypot(path[k][0] - rx, path[k][1] - ry)
    for i in range(k, len(path) - 1):
        d += math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
    return d


class OrderDispatcher:
    def __init__(self, env: RestaurantEnvironment, fleet: FleetManager, book: OrderBook) -> None:
        self.env = env
        self.fleet = fleet
        self.book = book
        self._served_seen = {a.robot_id: a.deliveries_completed for a in fleet.agents}

    # ------------------------------------------------------------------
    def call_table(self, table: cfg.TableSpec, now_s: float, source: str = "CLICK") -> Tuple[TableCall, bool]:
        """Bàn gọi robot. Trả về (lượt gọi, có phải lượt gọi mới hay không)."""
        existing = self.book.active_call_for_table(table.label)
        if existing is not None:
            return existing, False
        return self.book.add_call(table, now_s, source), True

    def release_robot(self, agent: RobotAgent, now_s: float) -> Optional[str]:
        """Gọi trước khi bớt một robot khỏi đội: trả bàn nó đang phục vụ về hàng chờ."""
        if agent.active_call_id is None:
            return None
        call = self.book.calls.get(agent.active_call_id)
        agent.active_call_id = None
        if call is not None and call.status in (ASSIGNED, DELIVERING):
            self.book.requeue(call, now_s)
            return f"Bàn {call.table_label} trả về hàng chờ"
        return None

    @staticmethod
    def _dispatch_cost(agent: RobotAgent) -> float:
        pk = cfg.KITCHEN_PICKUP_POINT
        rx, ry = agent.robot.x, agent.robot.y
        cost = math.hypot(rx - pk[0], ry - pk[1])
        in_closed_room = (rx < 10.4 and (ry > 15.2 or ry < 4.8)) or (rx > 21.1 and ry < 10.5)
        if in_closed_room:
            cost += 4.0
        if agent.state == "RETURNING":
            cost += 1.4
        return cost

    def _estimate_eta(self, agent: RobotAgent, call: TableCall) -> float:
        tbl_xy = self.env.get_table_by_label(call.table_label).service_point
        if agent.state == "DELIVERING":
            dist = _path_remaining_m(agent)
        elif agent.state in ("TO_PICKUP", "LOADING"):
            pk = agent.navigator.goal or cfg.KITCHEN_PICKUP_POINT
            dist = _path_remaining_m(agent) + DETOUR_FACTOR * math.hypot(tbl_xy[0] - pk[0], tbl_xy[1] - pk[1])
            if agent.state == "LOADING":
                dist = DETOUR_FACTOR * math.hypot(tbl_xy[0] - agent.robot.x, tbl_xy[1] - agent.robot.y)
        else:
            return 0.0
        extra = cfg.KITCHEN_LOAD_TIME_S if agent.state in ("TO_PICKUP", "LOADING") else 0.0
        return dist / NOMINAL_SPEED + extra

    # ------------------------------------------------------------------
    def step(self, dt: float, now_s: float) -> Optional[str]:
        msg: Optional[str] = None

        # 1. Khách tại bàn bấm nút gọi robot
        for label in self.env.drain_table_calls():
            try:
                tbl = self.env.get_table_by_label(label)
            except KeyError:
                continue
            call, is_new = self.call_table(tbl, now_s, source="KHACH")
            if is_new:
                msg = f"Bàn {label} gọi robot (#{call.call_id})"

        # 2. Đồng bộ tiến độ robot <-> lượt gọi
        for agent in self.fleet.agents:
            served_before = self._served_seen.get(agent.robot_id, agent.deliveries_completed)
            self._served_seen[agent.robot_id] = agent.deliveries_completed
            if agent.active_call_id is None:
                continue
            call = self.book.calls.get(agent.active_call_id)
            if call is None or call.status == DONE:
                agent.active_call_id = None
                continue
            if agent.deliveries_completed > served_before and agent.target_table_label == call.table_label:
                self.book.mark_done(call, now_s)
                self.env.clear_table_call(call.table_label)
                agent.active_call_id = None
                msg = f"{agent.name} đã phục vụ bàn {call.table_label} (chờ {call.wait_s(now_s):.0f}s)"
                continue
            if (
                agent.mode != "AUTO"
                or agent.state not in ("TO_PICKUP", "LOADING", "DELIVERING")
                or agent.target_table_label != call.table_label
            ):
                agent.active_call_id = None
                agent.robot.carrying_food = False
                self.book.requeue(call, now_s)
                msg = f"{agent.name} bỏ dở — bàn {call.table_label} trả về hàng chờ"
                continue
            if agent.state == "DELIVERING" and call.status == ASSIGNED:
                self.book.mark_delivering(call, now_s)
            call.eta_s = self._estimate_eta(agent, call)

        # Lượt gọi đang giao nhưng không robot nào giữ (vd. robot vừa bị bớt) -> trả về hàng chờ
        held = {a.active_call_id for a in self.fleet.agents if a.active_call_id is not None}
        for call in self.book.active_calls():
            if call.status in (ASSIGNED, DELIVERING) and call.call_id not in held:
                self.book.requeue(call, now_s)

        # 3. Lập lịch: hàng chờ -> robot rảnh có chi phí nhỏ nhất
        for call in self.book.queue_order(now_s):
            free = [a for a in self.fleet.agents if a.is_available_for_dispatch()]
            if not free:
                break
            best = min(free, key=self._dispatch_cost)
            tbl = self.env.get_table_by_label(call.table_label)
            slot = self.fleet.get_pickup_slot(self.fleet.agents.index(best))
            ok, _ = best.assign_table_delivery(tbl, slot, sim_time=now_s)
            if ok:
                best.active_call_id = call.call_id
                self.book.mark_assigned(call, best.name, now_s)
                call.eta_s = self._estimate_eta(best, call)
                msg = f"Giao bàn {call.table_label} cho {best.name}"
        return msg

    def plan_preview(self, now_s: float) -> List[Tuple[TableCall, str]]:
        """Kế hoạch dự kiến cho các bàn đang chờ: robot nào sẽ rảnh tiếp theo phục vụ bàn nào."""
        upcoming: List[Tuple[float, str]] = []
        for a in self.fleet.agents:
            if a.mode != "AUTO" or a.state in ("CHARGING", "GOING_TO_CHARGE"):
                continue
            if a.active_call_id is not None:
                c = self.book.calls.get(a.active_call_id)
                free_in = (c.eta_s or 0.0) + cfg.TABLE_SERVE_TIME_S if c is not None else 0.0
            else:
                free_in = 0.0
            upcoming.append((free_in, a.name))
        upcoming.sort()
        out: List[Tuple[TableCall, str]] = []
        for i, call in enumerate(self.book.queue_order(now_s)):
            if i < len(upcoming):
                t, name = upcoming[i]
                out.append((call, f"{name} (~{t:.0f}s)" if t > 0.5 else name))
            else:
                out.append((call, "chờ robot rảnh"))
        return out

    def reset(self) -> None:
        self.book.reset()
        for a in self.fleet.agents:
            a.active_call_id = None
        self._served_seen = {a.robot_id: a.deliveries_completed for a in self.fleet.agents}
