"""
dispatcher.py — Stage 3 VIP-First Order Dispatcher & Fleet Synchronization.

Bridges `OrderManager` (Kitchen + Chef Pass Counter Gate + VIP Queue) with `FleetManager`
(5 Concurrent Serving Robots) and `RestaurantEnvironment` (seated customer orders):
  1. Ingests newly seated customers' menu orders into Kitchen COOKING.
  2. Advances Kitchen cooking timers & SLA overdue alerts (`> 45 s`).
  3. Synchronizes each robot's active order state (`ASSIGNED -> DELIVERING -> COMPLETED`),
     triggering automatic apology speech bubbles when overdue orders arrive at tables.
  4. Automatically recovers & re-queues any order whose robot aborted (critical battery `<=10%`
     or switched to `MANUAL`) so zero orders are ever dropped.
  5. Dispatches `QUEUED_FOR_ROBOT` orders strictly **VIP first -> Overdue -> FIFO** to the
     closest available idle AUTO robot (`battery > 20%`).
"""

from typing import List, Optional
import math
import numpy as np

import config as cfg
from environment import RestaurantEnvironment
from fleet import FleetManager
from orders import Order, OrderManager


class OrderDispatcher:
    """VIP-first order planner & fault-tolerant fleet dispatcher for Stage 3."""

    def __init__(
        self,
        env: RestaurantEnvironment,
        fleet: FleetManager,
        order_manager: OrderManager,
        auto_chef: bool = False,
        auto_sim: bool = False,
        auto_sim_seed: int = 123,
    ) -> None:
        self.env = env
        self.fleet = fleet
        self.order_manager = order_manager
        self.auto_chef = bool(auto_chef)
        self.auto_sim = bool(auto_sim)
        self._auto_rng = np.random.default_rng(auto_sim_seed)
        self._auto_spawn_timer_s: float = 1.5
        self._last_deliveries: List[int] = [a.deliveries_completed for a in fleet.agents]

    def set_auto_sim(self, enabled: bool, sim_time: float = 0.0) -> str:
        """Toggle full Autonomous Restaurant Simulation mode (groups + solo + auto-chef + continuous flow)."""
        self.auto_sim = bool(enabled)
        if self.auto_sim:
            self.auto_chef = True
            self._auto_spawn_timer_s = 0.8
            released, _ = self.order_manager.chef_release_ready_orders(sim_time=sim_time)
            extra = f" (đẩy {released} đơn sẵn sàng)" if released > 0 else ""
            return f"Chế độ Tự động Mô phỏng: BẬT (Tự đón nhóm + khách lẻ & Auto-Bếp){extra}"
        return "Chế độ Tự động Mô phỏng: TẮT (Điều khiển thủ công)"

    def _step_auto_sim(self, dt: float) -> Optional[str]:
        """Periodically welcome realistic mix of dining groups (2-4) & solo guests within safe capacity."""
        if not self.auto_sim:
            return None
        self._auto_spawn_timer_s -= dt
        if self._auto_spawn_timer_s > 0.0:
            return None

        q_cnt = self.env.get_queued_customer_count()
        active_cnt = self.env.get_active_customer_count()
        if q_cnt >= cfg.AUTOSIM_MAX_QUEUE_CUSTOMERS or active_cnt >= cfg.AUTOSIM_MAX_ACTIVE_CUSTOMERS:
            self._auto_spawn_timer_s = 2.0
            return None

        # Mix ~65% cohesive dining groups (2-4) & ~35% solo customers (1)
        is_group = float(self._auto_rng.random()) < cfg.AUTOSIM_GROUP_PROB
        if is_group and self.env.get_queued_group_count() < cfg.USER_MAX_QUEUE_GROUPS and (cfg.USER_MAX_QUEUE_CUSTOMERS - q_cnt) >= 2:
            created, msg = self.env.spawn_customer_group(
                group_size=None,
                at_entrance=True,
                robot_positions=self.fleet.get_robot_positions(),
                enforce_user_limit=False,
            )
            spawned = len(created) > 0
        else:
            ped, msg = self.env.spawn_solo_customer(
                at_entrance=True,
                robot_positions=self.fleet.get_robot_positions(),
                enforce_user_limit=False,
            )
            spawned = ped is not None

        is_quiet = (len(self.order_manager.get_active_orders()) == 0 and self.env.get_queued_customer_count() <= 2)
        if is_quiet:
            self._auto_spawn_timer_s = cfg.AUTOSIM_QUIET_INTERVAL_S
        else:
            self._auto_spawn_timer_s = float(
                self._auto_rng.uniform(cfg.AUTOSIM_INTERVAL_MIN_S, cfg.AUTOSIM_INTERVAL_MAX_S)
            )
        return f"[AutoSim] {msg}" if spawned else None

    def place_table_order(
        self,
        table_spec: cfg.TableSpec,
        item: cfg.MenuItem,
        sim_time: float,
    ) -> Order:
        """Manually place an order at a table (from clicking the table / menu button)."""
        return self.order_manager.create_order(table_spec, [item], sim_time=sim_time)

    def ingest_customer_orders(self, sim_time: float) -> List[Order]:
        """Convert newly seated customer/group orders into active Kitchen COOKING orders."""
        created: List[Order] = []
        for raw in self.env.drain_new_customer_orders():
            tbl_lbl = str(raw["table"])
            try:
                tbl = self.env.get_table_by_label(tbl_lbl)
            except KeyError:
                continue
            raw_codes = raw.get("item_codes")
            if isinstance(raw_codes, list) and raw_codes:
                items = [self.order_manager.get_menu_item_by_code(str(c)) for c in raw_codes]
            else:
                items = [self.order_manager.get_menu_item_by_code(str(raw.get("item_code", "M1")))]
            created.append(self.order_manager.create_order(tbl, items, sim_time=sim_time))
        return created

    def step(self, dt: float, sim_time: float) -> Optional[str]:
        """Run one synchronization & dispatch tick (call right after `fleet.step(...)`)."""
        latest_msg: Optional[str] = None
        priority_msg: Optional[str] = None

        # 0. Autonomous restaurant simulation arrivals (when Auto-Sim is enabled)
        auto_msg = self._step_auto_sim(dt)
        if auto_msg:
            latest_msg = auto_msg

        # 1. Pull newly seated customers' orders into Kitchen
        new_cust_orders = self.ingest_customer_orders(sim_time)
        if new_cust_orders:
            o = new_cust_orders[-1]
            latest_msg = f"Khách {o.table_label} gọi {o.items_summary()} (đang nấu {o.total_cook_time_s:.0f}s)"

        # 2. Advance Kitchen cooking timers & SLA overdue checks
        kitchen_events = self.order_manager.step_kitchen(dt, sim_time, auto_chef=self.auto_chef)
        if kitchen_events:
            latest_msg = kitchen_events[-1]

        # 3. Synchronize active robot-order bindings (progress, completion + apology, or abort recovery)
        for idx, agent in enumerate(self.fleet.agents):
            prev_deliv = self._last_deliveries[idx]
            cur_deliv = agent.deliveries_completed
            self._last_deliveries[idx] = cur_deliv

            oid = agent.active_order_id
            if oid is None:
                continue
            order = self.order_manager.orders.get(oid)
            if order is None or order.status == "COMPLETED":
                agent.active_order_id = None
                continue

            # Delivery completed this tick — strictly require matching table & active order status!
            if (
                cur_deliv > prev_deliv
                and order.status in ("ASSIGNED", "DELIVERING")
                and agent.target_table_label == order.table_label
            ):
                msg = self.order_manager.complete_order(order, agent.name, agent.robot.position, sim_time)
                agent.active_order_id = None
                if order.apology_sent:
                    priority_msg = msg
                latest_msg = msg
                continue

            # Fault tolerance FIRST: if robot aborted or was redirected elsewhere, cleanly requeue order!
            if (
                agent.mode != "AUTO"
                or agent.state not in ("TO_PICKUP", "LOADING", "DELIVERING")
                or agent.target_table_label != order.table_label
            ):
                self.order_manager.requeue_order(order)
                agent.active_order_id = None
                # Clear phantom food tray if robot left delivery (e.g. switched to MANUAL mid-run)
                if agent.mode == "MANUAL" or agent.state != "DELIVERING":
                    agent.robot.carrying_food = False
                    agent.carrying_dish_code = None
                latest_msg = f"Chuyển lại đơn #{order.order_id} ({order.table_label}) về hàng đợi!"
                continue

            # Reconcile same-table reassignment back to kitchen pickup
            if order.status == "DELIVERING" and agent.state in ("TO_PICKUP", "LOADING"):
                order.status = "ASSIGNED"
                continue

            # Transition ASSIGNED -> DELIVERING once robot loads food at Kitchen
            if agent.state == "DELIVERING" and agent.robot.carrying_food and order.status == "ASSIGNED":
                self.order_manager.mark_delivering(order)

        # 3b. Orphan-order safety sweep: requeue any ASSIGNED/DELIVERING order unreferenced by any robot
        bound_order_ids = {a.active_order_id for a in self.fleet.agents if a.active_order_id is not None}
        for order in self.order_manager.orders.values():
            if order.status in ("ASSIGNED", "DELIVERING") and order.order_id not in bound_order_ids:
                self.order_manager.requeue_order(order)

        # 4. VIP-First Automatic Dispatch with Anti-Table-Pileup (spreads fleet across distinct tables first!)
        busy_tables = {
            a.target_table_label
            for a in self.fleet.agents
            if a.active_order_id is not None and a.target_table_label is not None
        }
        queued_orders = self.order_manager.get_queued_orders()
        queued_orders.sort(
            key=lambda o: (
                int(o.table_label in busy_tables),
                -int(o.is_vip),
                -int(o.is_overdue),
                o.created_time_s,
            )
        )
        for order in queued_orders:
            candidates = [
                (i, a)
                for i, a in enumerate(self.fleet.agents)
                if a.is_available_for_dispatch(allow_peak_charging=False) and a.active_order_id is None
            ]
            used_peak_resume = False
            # Peak-hour opportunistic assist: if NO idle/returning robots exist and order is VIP or aging (>=30s),
            # allow a charging robot already >=55% battery to help deliver before topping off to 90% later!
            if not candidates and (order.is_vip or order.wait_time_s(sim_time) >= cfg.ORDER_URGENT_WAIT_S):
                candidates = [
                    (i, a)
                    for i, a in enumerate(self.fleet.agents)
                    if a.is_available_for_dispatch(allow_peak_charging=True) and a.active_order_id is None
                ]
                used_peak_resume = bool(candidates)
            if not candidates:
                break

            # Wall-aware ETA ranking: penalize robots deep inside walled rooms (VIP 1/2, Patio) that must detour
            pk = cfg.KITCHEN_PICKUP_POINT

            def _eta_rank(pair):
                ag = pair[1]
                rx, ry = ag.robot.x, ag.robot.y
                d_pk = math.hypot(rx - pk[0], ry - pk[1])
                in_walled_room = (rx < 10.4 and (ry > 15.2 or ry < 4.8)) or (rx > 21.1 and ry < 10.5)
                detour_pen = 4.0 if in_walled_room else 0.0
                state_pen = 0.0 if ag.state == "IDLE" else (1.4 if ag.state == "RETURNING" else 2.5)
                return d_pk + detour_pen + state_pen

            best_idx, best_agent = min(candidates, key=_eta_rank)
            tbl = self.env.get_table_by_label(order.table_label)
            slot = self.fleet.get_pickup_slot(best_idx)
            ok, _ = best_agent.assign_table_delivery(tbl, slot, sim_time=sim_time, allow_peak_resume=used_peak_resume)
            if ok:
                best_agent.active_order_id = order.order_id
                best_agent.carrying_dish_code = order.items[0].code if order.items else "M1"
                self.order_manager.mark_assigned(order, best_agent.robot_id)
                busy_tables.add(order.table_label)
                vip_tag = " [VIP]" if order.is_vip else ""
                latest_msg = f"Phân công {best_agent.name} -> {order.table_label}{vip_tag} (#{order.order_id})"

        return priority_msg if priority_msg is not None else latest_msg

    def reset(self) -> None:
        self.order_manager.reset()
        for agent in self.fleet.agents:
            agent.active_order_id = None
            agent.carrying_dish_code = None
        self._auto_spawn_timer_s = 1.5
        self._last_deliveries = [a.deliveries_completed for a in self.fleet.agents]
