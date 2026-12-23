"""
orders.py — Stage 3 Menu Order Management, Kitchen Cooking Queue, Pass Counter Chef Gate,
VIP Priority Ordering, Overdue SLA Alert (> 45 s) & Late-Delivery Apology Speech Bubbles.

Pure domain module: ZERO imports of `pygame` or `environment.py`.

ORDER LIFECYCLE:
  1. COOKING          : Order placed by seated customer or table click; cooks for `cook_time_s`.
  2. READY_ON_COUNTER : Finished cooking and placed on Pass Counter (`QUAY RA MON`).
                        Robots CANNOT pick up until Chef clicks the Pass Counter button (`[C]`)!
  3. QUEUED_FOR_ROBOT : Chef clicked release -> enters VIP-first priority queue for idle robots.
  4. ASSIGNED         : Idle robot dispatched to Kitchen Pickup to collect this order.
  5. DELIVERING       : Robot loaded dish and is carrying it to the table.
  6. COMPLETED        : Delivered to table; if `wait_time >= ORDER_SLA_WARN_S (45 s)`, robot
                        automatically sends an apology speech bubble to the customer!
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import config as cfg


def format_vnd(amount: int) -> str:
    """Format VND price cleanly as e.g. '65.000đ' or '480k'."""
    return f"{amount:,}đ".replace(",", ".")


def format_vnd_short(amount: int) -> str:
    """Compact VND formatting for narrow table cells, e.g. '65k', '480k'."""
    if amount >= 1000 and amount % 1000 == 0:
        return f"{amount // 1000}k"
    return format_vnd(amount)


@dataclass
class Order:
    """Single restaurant order placed at a specific table."""

    order_id: int
    table_label: str
    table_xy: Tuple[float, float]
    is_vip: bool
    items: List[cfg.MenuItem] = field(default_factory=list)
    total_cost_vnd: int = 0
    total_cook_time_s: float = 0.0
    cook_remaining_s: float = 0.0
    created_time_s: float = 0.0

    ready_time_s: Optional[float] = None
    released_time_s: Optional[float] = None
    completed_time_s: Optional[float] = None

    status: str = "COOKING"  # COOKING | READY_ON_COUNTER | QUEUED_FOR_ROBOT | ASSIGNED | DELIVERING | COMPLETED
    source: str = "manual"   # "manual" (table click) | "customer" (auto-ordered by seated guest)
    assigned_robot_id: Optional[int] = None
    is_overdue: bool = False
    overdue_warned: bool = False
    apology_sent: bool = False
    apology_text: str = ""

    def wait_time_s(self, sim_time: float) -> float:
        end_t = self.completed_time_s if self.completed_time_s is not None else sim_time
        return max(0.0, float(end_t - self.created_time_s))

    def items_summary(self) -> str:
        if not self.items:
            return "-"
        if len(self.items) == 1:
            return self.items[0].name
        return f"{self.items[0].name} (+{len(self.items) - 1})"


@dataclass
class SpeechBubble:
    """Transient on-map apology speech bubble rendered above robot/table on late delivery."""

    robot_name: str
    table_label: str
    world_xy: Tuple[float, float]
    text: str
    expire_time_s: float


class OrderManager:
    """Tracks all Kitchen orders, Pass Counter Chef Gate, VIP-first queue, SLA alerts & apologies."""

    def __init__(self, sla_warn_s: float = cfg.ORDER_SLA_WARN_S) -> None:
        self.sla_warn_s = float(sla_warn_s)
        self._next_order_id: int = 1
        self.orders: Dict[int, Order] = {}
        self.speech_bubbles: List[SpeechBubble] = []
        self.apology_log: List[Dict[str, object]] = []
        self.table_served_dishes: Dict[str, List[Dict[str, object]]] = {}
        self.total_revenue_vnd: int = 0
        self.completed_count: int = 0
        self.late_completed_count: int = 0

    @staticmethod
    def get_menu_item_by_code(code: str) -> cfg.MenuItem:
        for item in cfg.RESTAURANT_MENU:
            if item.code == code:
                return item
        return cfg.RESTAURANT_MENU[0]

    def create_order(
        self,
        table_spec: cfg.TableSpec,
        items: List[cfg.MenuItem],
        sim_time: float,
        source: str = "manual",
    ) -> Order:
        """Create a new order for a table and place it into Kitchen COOKING."""
        chosen = list(items) if items else [cfg.RESTAURANT_MENU[0]]
        total_cost = sum(it.price_vnd for it in chosen)
        # Parallel kitchen burners: cook time = max dish cook time + ORDER_EXTRA_DISH_COOK_S per extra dish
        total_cook = max(it.cook_time_s for it in chosen) + cfg.ORDER_EXTRA_DISH_COOK_S * max(0, len(chosen) - 1)
        order = Order(
            order_id=self._next_order_id,
            table_label=table_spec.label,
            table_xy=table_spec.service_point,
            is_vip=bool(table_spec.is_vip),
            items=chosen,
            total_cost_vnd=int(total_cost),
            total_cook_time_s=float(total_cook),
            cook_remaining_s=float(total_cook),
            created_time_s=float(sim_time),
            status="COOKING",
            source=str(source),
        )
        self._next_order_id += 1
        self.orders[order.order_id] = order
        return order

    def step_kitchen(
        self,
        dt: float,
        sim_time: float,
        auto_chef: bool = False,
    ) -> List[str]:
        """Advance cooking timers, check SLA overdue warnings (>45 s), and prune expired bubbles."""
        events: List[str] = []
        for order in self.orders.values():
            if order.status == "COMPLETED":
                continue

            if order.status == "COOKING":
                order.cook_remaining_s = max(0.0, order.cook_remaining_s - dt)
                if order.cook_remaining_s <= 0.0:
                    order.status = "READY_ON_COUNTER"
                    order.ready_time_s = float(sim_time)
                    if not auto_chef:
                        events.append(
                            f"Bếp nấu xong #{order.order_id} ({order.table_label}) — Bấm [C] trên Quầy để gọi robot!"
                        )

            # Auto-Chef releases BOTH freshly finished AND already-waiting Pass Counter orders
            if auto_chef and order.status == "READY_ON_COUNTER":
                order.status = "QUEUED_FOR_ROBOT"
                order.released_time_s = float(sim_time)

            # Check SLA overdue (> 45 s waiting without completion)
            if order.wait_time_s(sim_time) >= self.sla_warn_s:
                order.is_overdue = True
                if not order.overdue_warned:
                    order.overdue_warned = True
                    events.append(
                        f"CẢNH BÁO ĐƠN TRỄ (>{int(self.sla_warn_s)}s): Bàn {order.table_label} (#{order.order_id})!"
                    )

        self.speech_bubbles = [b for b in self.speech_bubbles if b.expire_time_s > sim_time]
        # Prune served table dishes older than SERVED_DISH_DISPLAY_S so cleared tables refresh naturally
        for tbl_lbl in list(self.table_served_dishes.keys()):
            kept = [
                d for d in self.table_served_dishes[tbl_lbl]
                if (sim_time - float(d["served_time_s"])) <= cfg.SERVED_DISH_DISPLAY_S
            ]
            if kept:
                self.table_served_dishes[tbl_lbl] = kept
            else:
                del self.table_served_dishes[tbl_lbl]
        return events

    def chef_release_ready_orders(self, sim_time: float) -> Tuple[int, str]:
        """
        Pass Counter Chef Button action: releases ALL cooked orders sitting on `QUAY RA MON`
        into `QUEUED_FOR_ROBOT` so the VIP-first dispatcher can summon idle robots!
        """
        ready = [o for o in self.orders.values() if o.status == "READY_ON_COUNTER"]
        if not ready:
            return 0, "Quầy ra món chưa có món chín để gọi robot!"
        for o in ready:
            o.status = "QUEUED_FOR_ROBOT"
            o.released_time_s = float(sim_time)
        vip_cnt = sum(1 for o in ready if o.is_vip)
        vip_note = f" (ưu tiên {vip_cnt} đơn VIP)" if vip_cnt > 0 else ""
        return len(ready), f"Đầu bếp ra {len(ready)} đơn lên hàng đợi robot{vip_note}!"

    def get_cooking_orders(self) -> List[Order]:
        return [o for o in self.orders.values() if o.status == "COOKING"]

    def get_ready_on_counter_orders(self) -> List[Order]:
        return sorted(
            (o for o in self.orders.values() if o.status == "READY_ON_COUNTER"),
            key=lambda o: (-int(o.is_vip), o.created_time_s),
        )

    def get_counter_display_orders(self) -> List[Order]:
        """Orders currently plated & sitting on the Pass Counter waiting for Chef/robot pickup."""
        return sorted(
            (o for o in self.orders.values() if o.status in ("READY_ON_COUNTER", "QUEUED_FOR_ROBOT")),
            key=lambda o: (-int(o.is_vip), o.created_time_s),
        )

    def get_table_served_dishes(self, table_label: str) -> List[str]:
        """Return list of dish codes (e.g. ['M1', 'M6']) currently plated on this table."""
        return [str(d["code"]) for d in self.table_served_dishes.get(table_label, [])]

    @staticmethod
    def effective_priority_time(order: Order) -> float:
        """
        Aging Priority Scheduling (Solution 3 — Zero Regular-Table Starvation!):
          effective_created = created_time_s - (ORDER_VIP_PRIORITY_BONUS_S if VIP else 0).
        Under normal waits VIP ALWAYS jumps ahead (5s VIP beats 20s regular), while any regular table
        waiting >25s longer than a fresh VIP is automatically rescued before crossing 45s SLA!
        """
        return float(order.created_time_s - (cfg.ORDER_VIP_PRIORITY_BONUS_S if order.is_vip else 0.0))

    def get_queued_orders(self) -> List[Order]:
        """Aging VIP-first priority queue: VIP (+25s virtual head start) + Anti-Starvation FIFO."""
        return sorted(
            (o for o in self.orders.values() if o.status == "QUEUED_FOR_ROBOT"),
            key=lambda o: (self.effective_priority_time(o), o.order_id),
        )

    def prune_orphaned_customer_orders(self, empty_table_labels) -> int:
        """Drop unstarted/queued customer auto-orders whose table became completely empty (0 ghost orders!)."""
        removed = 0
        for oid in list(self.orders.keys()):
            o = self.orders[oid]
            if (
                o.source == "customer"
                and o.status in ("COOKING", "READY_ON_COUNTER", "QUEUED_FOR_ROBOT")
                and o.table_label in empty_table_labels
            ):
                del self.orders[oid]
                removed += 1
        return removed

    def get_active_orders(self) -> List[Order]:
        """All unserved orders for the Order Dashboard (Overdue -> VIP -> Status urgency -> Age)."""
        status_rank = {
            "QUEUED_FOR_ROBOT": 0,
            "READY_ON_COUNTER": 1,
            "ASSIGNED": 2,
            "DELIVERING": 3,
            "COOKING": 4,
        }
        return sorted(
            (o for o in self.orders.values() if o.status != "COMPLETED"),
            key=lambda o: (-int(o.is_overdue), -int(o.is_vip), status_rank.get(o.status, 9), o.created_time_s),
        )

    def get_overdue_orders(self) -> List[Order]:
        return [o for o in self.orders.values() if o.status != "COMPLETED" and o.is_overdue]

    def get_table_order_status(self, table_label: str) -> Optional[str]:
        """Return highest-urgency active order status for map badge highlighting on a table."""
        active = [o for o in self.orders.values() if o.table_label == table_label and o.status != "COMPLETED"]
        if not active:
            return None
        if any(o.is_overdue for o in active):
            return "OVERDUE"
        for st in ("DELIVERING", "ASSIGNED", "QUEUED_FOR_ROBOT", "READY_ON_COUNTER", "COOKING"):
            if any(o.status == st for o in active):
                return st
        return None

    def mark_assigned(self, order: Order, robot_id: int) -> None:
        order.status = "ASSIGNED"
        order.assigned_robot_id = int(robot_id)

    def mark_delivering(self, order: Order) -> None:
        order.status = "DELIVERING"

    def requeue_order(self, order: Order) -> None:
        """Return an interrupted order cleanly back to the VIP-first robot queue (zero lost orders!)."""
        if order.status in ("ASSIGNED", "DELIVERING"):
            order.status = "QUEUED_FOR_ROBOT"
            order.assigned_robot_id = None

    def complete_order(
        self,
        order: Order,
        robot_name: str,
        robot_xy: Tuple[float, float],
        sim_time: float,
    ) -> str:
        """Complete an order upon delivery; emit automatic apology speech bubble if overdue (> 45 s)."""
        if order.status == "COMPLETED":
            return (
                order.apology_text
                or f"{robot_name} giao xong #{order.order_id} ({order.table_label} — {format_vnd(order.total_cost_vnd)})"
            )
        order.completed_time_s = float(sim_time)
        if order.wait_time_s(sim_time) >= self.sla_warn_s:
            order.is_overdue = True
        order.status = "COMPLETED"
        self.completed_count += 1
        self.total_revenue_vnd += order.total_cost_vnd

        # Place served dish visuals directly onto the customer's table!
        dish_list = self.table_served_dishes.setdefault(order.table_label, [])
        for it in order.items:
            dish_list.append({"code": it.code, "name": it.name, "served_time_s": float(sim_time)})
        max_dishes = cfg.SERVED_DISH_MAX_VIP if order.is_vip else cfg.SERVED_DISH_MAX_REGULAR
        if len(dish_list) > max_dishes:
            del dish_list[:-max_dishes]

        if order.is_overdue:
            self.late_completed_count += 1
            order.apology_sent = True
            wait_s = int(round(order.wait_time_s(sim_time)))
            order.apology_text = (
                f"{robot_name}: Xin lỗi Quý khách {order.table_label} vì đợi lâu ({wait_s}s)!"
            )
            self.speech_bubbles.append(
                SpeechBubble(
                    robot_name=robot_name,
                    table_label=order.table_label,
                    world_xy=(float(robot_xy[0]), float(robot_xy[1])),
                    text=order.apology_text,
                    expire_time_s=float(sim_time) + cfg.APOLOGY_BUBBLE_DURATION_S,
                )
            )
            self.apology_log.append({
                "order_id": order.order_id,
                "table": order.table_label,
                "robot": robot_name,
                "wait_s": wait_s,
                "message": order.apology_text,
            })
            return order.apology_text

        return f"{robot_name} giao xong #{order.order_id} ({order.table_label} — {format_vnd(order.total_cost_vnd)})"

    def fast_forward_oldest_wait(
        self,
        delta_s: Optional[float] = None,
        sim_time: Optional[float] = None,
    ) -> Optional[Order]:
        """Testing helper (`[T]`): ages the oldest non-overdue active order by `delta_s` to test SLA & apology."""
        step_s = float(cfg.ORDER_SLA_WARN_S + 1.0) if delta_s is None else float(delta_s)
        active = self.get_active_orders()
        if not active:
            return None
        non_overdue = [o for o in active if not o.is_overdue]
        pool = non_overdue if non_overdue else active
        oldest = min(pool, key=lambda o: o.created_time_s)
        oldest.created_time_s -= step_s
        if sim_time is not None and oldest.wait_time_s(sim_time) >= self.sla_warn_s:
            oldest.is_overdue = True
        return oldest

    def reset(self) -> None:
        self._next_order_id = 1
        self.orders.clear()
        self.speech_bubbles.clear()
        self.apology_log.clear()
        self.table_served_dishes.clear()
        self.total_revenue_vnd = 0
        self.completed_count = 0
        self.late_completed_count = 0
