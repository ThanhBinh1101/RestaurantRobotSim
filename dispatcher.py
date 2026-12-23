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
        pkg_a = self.env.package_a_antijam
        # Package 2 Closed-Loop Admission Control (lambda < mu): pause new AutoSim arrivals while orders are busy!
        if pkg_a:
            act_orders = len(self.order_manager.get_active_orders())
            q_orders = len(self.order_manager.get_queued_orders())
            if act_orders >= cfg.AUTOSIM_MAX_ACTIVE_ORDERS or q_orders >= cfg.AUTOSIM_MAX_QUEUED_ORDERS:
                self._auto_spawn_timer_s = 2.4
                return None
        if q_cnt >= cfg.AUTOSIM_MAX_QUEUE_CUSTOMERS or active_cnt >= cfg.AUTOSIM_MAX_ACTIVE_CUSTOMERS:
            self._auto_spawn_timer_s = 2.0
            return None

        # Mix VIP Banquet Parties (15-20 guests when an empty VIP room is available), regular groups (2-4) & solo (1)
        can_vip = (
            self.env.has_empty_vip_room()
            and self.env.get_pending_door_count() == 0
            and (cfg.USER_MAX_QUEUE_CUSTOMERS - q_cnt) >= 4
            and (active_cnt + cfg.VIP_MIN_GROUP_SIZE) <= cfg.AUTOSIM_MAX_ACTIVE_CUSTOMERS
        )
        r_roll = float(self._auto_rng.random())
        if can_vip and r_roll < cfg.AUTOSIM_VIP_PROB:
            created, msg = self.env.spawn_vip_group(
                group_size=None,
                at_entrance=True,
                robot_positions=self.fleet.get_robot_positions(),
                enforce_user_limit=False,
            )
            spawned = len(created) > 0
        elif r_roll < (cfg.AUTOSIM_VIP_PROB + cfg.AUTOSIM_GROUP_PROB * (1.0 - cfg.AUTOSIM_VIP_PROB)) and self.env.get_queued_group_count() < cfg.USER_MAX_QUEUE_GROUPS and (cfg.USER_MAX_QUEUE_CUSTOMERS - q_cnt) >= 2:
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
        elif pkg_a:
            self._auto_spawn_timer_s = float(
                self._auto_rng.uniform(cfg.AUTOSIM_BALANCED_INTERVAL_MIN_S, cfg.AUTOSIM_BALANCED_INTERVAL_MAX_S)
            )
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
            created.append(self.order_manager.create_order(tbl, items, sim_time=sim_time, source="customer"))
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

        # 2b. Package 2: prune orphaned auto-customer orders if user emptied a table (never touches manual clicks!)
        pkg_a = self.env.package_a_antijam
        if pkg_a:
            self.order_manager.prune_orphaned_customer_orders(self.env.get_empty_table_labels())

        # 3. Synchronize active robot-order bindings (supports single, same-table batch & 2-stop multi-tray!)
        for idx, agent in enumerate(self.fleet.agents):
            prev_deliv = self._last_deliveries[idx]
            cur_deliv = agent.deliveries_completed
            self._last_deliveries[idx] = cur_deliv

            # 3a. Delivery completed this tick (Stop 1 or Stop 2!)
            if cur_deliv > prev_deliv and agent.last_completed_order_ids:
                served_tbl = agent.last_completed_table_label
                done_ids = list(agent.last_completed_order_ids)
                agent.last_completed_order_ids = []
                agent.last_completed_table_label = None
                for oid in done_ids:
                    order = self.order_manager.orders.get(oid)
                    if order is not None and order.status in ("ASSIGNED", "DELIVERING"):
                        msg = self.order_manager.complete_order(order, agent.name, agent.robot.position, sim_time)
                        if order.apology_sent:
                            priority_msg = msg
                        latest_msg = msg
                if served_tbl is not None:
                    self.env.notify_table_order_delivered(served_tbl)

            bound_ids = agent.get_all_bound_order_ids()
            if not bound_ids:
                continue

            # Clean out already-completed order IDs from primary list
            primary_ids = list(agent.active_order_ids) if agent.active_order_ids else ([agent.active_order_id] if agent.active_order_id is not None else [])
            primary_ids = [oid for oid in primary_ids if oid in self.order_manager.orders and self.order_manager.orders[oid].status != "COMPLETED"]
            agent.active_order_ids = primary_ids
            agent.active_order_id = primary_ids[0] if primary_ids else None

            # Fault tolerance: if robot aborted or switched to MANUAL, cleanly requeue ALL bound orders (Stop 1 + Stop 2)!
            valid_active_states = ("TO_PICKUP", "LOADING", "DELIVERING", "SERVING")
            primary_order = self.order_manager.orders.get(agent.active_order_id) if agent.active_order_id is not None else None
            primary_mismatch = (
                primary_order is not None
                and agent.state in ("TO_PICKUP", "LOADING", "DELIVERING")
                and agent.target_table_label != primary_order.table_label
            )
            if agent.mode != "AUTO" or agent.state not in valid_active_states or primary_mismatch:
                for oid in bound_ids:
                    ord_r = self.order_manager.orders.get(oid)
                    if ord_r is not None and ord_r.status in ("ASSIGNED", "DELIVERING"):
                        self.order_manager.requeue_order(ord_r)
                agent.clear_all_orders()
                if agent.mode == "MANUAL" or agent.state != "DELIVERING":
                    agent.robot.carrying_food = False
                    agent.carrying_dish_code = None
                if primary_order is not None:
                    latest_msg = f"Chuyển lại đơn #{primary_order.order_id} ({primary_order.table_label}) về hàng đợi!"
                continue

            # Sync ASSIGNED <-> DELIVERING status across all currently bound orders
            for oid in agent.get_all_bound_order_ids():
                ord_s = self.order_manager.orders.get(oid)
                if ord_s is None or ord_s.status == "COMPLETED":
                    continue
                if ord_s.status == "DELIVERING" and agent.state in ("TO_PICKUP", "LOADING"):
                    ord_s.status = "ASSIGNED"
                elif agent.state == "DELIVERING" and agent.robot.carrying_food and ord_s.status == "ASSIGNED":
                    self.order_manager.mark_delivering(ord_s)

        # 3b. Orphan-order safety sweep: requeue any ASSIGNED/DELIVERING order unreferenced by any robot
        bound_order_ids = set()
        for a in self.fleet.agents:
            bound_order_ids.update(a.get_all_bound_order_ids())
        for order in self.order_manager.orders.values():
            if order.status in ("ASSIGNED", "DELIVERING") and order.order_id not in bound_order_ids:
                self.order_manager.requeue_order(order)

        # 4. Aging VIP-First Dispatch + Same-Table Batching + Multi-Tray 2-Stop Delivery (Package 2)!
        if pkg_a:
            # Divert any idle/returning robot below minimum dispatch floor straight to charger immediately!
            for a in self.fleet.agents:
                if (
                    a.mode == "AUTO"
                    and a.state in ("IDLE", "RETURNING")
                    and not a.get_all_bound_order_ids()
                    and not a.robot.carrying_food
                    and a.robot.battery_pct <= cfg.SMART_BATTERY_MIN_DISPATCH_PCT
                ):
                    a.send_to_charge(sim_time, reason="Pin <= 34% -> về sạc trước khi nhận đơn mới")

        busy_tables = set()
        for a in self.fleet.agents:
            if a.active_order_id is not None and a.target_table_label is not None:
                busy_tables.add(a.target_table_label)
            if a.secondary_stop is not None:
                busy_tables.add(str(a.secondary_stop.get("table_label", "")))

        queued_orders = self.order_manager.get_queued_orders()
        queued_orders.sort(
            key=lambda o: (
                int(o.table_label in busy_tables),
                self.order_manager.effective_priority_time(o),
                o.order_id,
            )
        )
        pk = cfg.KITCHEN_PICKUP_POINT

        def _required_trip_battery(ag, tbl_spec: cfg.TableSpec, tbl2_spec: Optional[cfg.TableSpec] = None) -> float:
            d_to_pk = math.hypot(ag.robot.x - pk[0], ag.robot.y - pk[1])
            d_pk_t1 = math.hypot(pk[0] - tbl_spec.service_point[0], pk[1] - tbl_spec.service_point[1])
            if tbl2_spec is not None:
                d_t1_t2 = math.hypot(
                    tbl_spec.service_point[0] - tbl2_spec.service_point[0],
                    tbl_spec.service_point[1] - tbl2_spec.service_point[1],
                )
                d_end_dk = math.hypot(
                    tbl2_spec.service_point[0] - ag.home_dock_xy[0],
                    tbl2_spec.service_point[1] - ag.home_dock_xy[1],
                )
                est_dist = 1.25 * (d_to_pk + d_pk_t1 + d_t1_t2 + d_end_dk)
            else:
                d_end_dk = math.hypot(
                    tbl_spec.service_point[0] - ag.home_dock_xy[0],
                    tbl_spec.service_point[1] - ag.home_dock_xy[1],
                )
                est_dist = 1.25 * (d_to_pk + d_pk_t1 + d_end_dk)
            return max(
                cfg.SMART_BATTERY_MIN_DISPATCH_PCT,
                est_dist * cfg.SMART_BATTERY_EST_PCT_PER_M + cfg.SMART_BATTERY_RESERVE_MARGIN_PCT,
            )

        consumed_ids = set()
        for order in queued_orders:
            if order.order_id in consumed_ids or order.status != "QUEUED_FOR_ROBOT":
                continue
            tbl = self.env.get_table_by_label(order.table_label)
            candidates = [
                (i, a)
                for i, a in enumerate(self.fleet.agents)
                if a.is_available_for_dispatch(allow_peak_charging=False)
                and not a.get_all_bound_order_ids()
                and ((not pkg_a) or a.robot.battery_pct >= _required_trip_battery(a, tbl))
            ]
            used_peak_resume = False
            if not candidates and (order.is_vip or order.wait_time_s(sim_time) >= cfg.ORDER_URGENT_WAIT_S):
                candidates = [
                    (i, a)
                    for i, a in enumerate(self.fleet.agents)
                    if a.is_available_for_dispatch(allow_peak_charging=True)
                    and not a.get_all_bound_order_ids()
                    and ((not pkg_a) or a.robot.battery_pct >= _required_trip_battery(a, tbl))
                ]
                used_peak_resume = bool(candidates)
            if not candidates:
                continue

            def _eta_rank(pair):
                ag = pair[1]
                rx, ry = ag.robot.x, ag.robot.y
                d_pk = math.hypot(rx - pk[0], ry - pk[1])
                in_walled_room = (rx < 10.4 and (ry > 15.2 or ry < 4.8)) or (rx > 21.1 and ry < 10.5)
                detour_pen = 4.0 if in_walled_room else 0.0
                state_pen = 0.0 if ag.state == "IDLE" else (1.4 if ag.state == "RETURNING" else 2.5)
                batt_pen = (0.04 * (100.0 - ag.robot.battery_pct)) if pkg_a else 0.0
                return d_pk + detour_pen + state_pen + batt_pen

            best_idx, best_agent = min(candidates, key=_eta_rank)

            # Same-Table Batching: bundle any additional queued orders for the SAME table on this single trip!
            same_tbl_orders = [order] + [
                o2 for o2 in queued_orders
                if o2.order_id != order.order_id
                and o2.order_id not in consumed_ids
                and o2.status == "QUEUED_FOR_ROBOT"
                and o2.table_label == order.table_label
            ]

            # Package 2 Multi-Tray (2-Stop Delivery): ONLY when NO extra idle robot is available (overflow),
            # and strictly within the EXACT SAME restaurant zone & <= 5.2m (never steal from idle peer or cross walls!)
            stop2_tbl: Optional[cfg.TableSpec] = None
            stop2_orders: List[Order] = []
            if pkg_a and cfg.MULTI_TRAY_MAX_STOPS >= 2 and len(candidates) <= 1:
                z1 = cfg.TABLE_ZONE_MAP.get(order.table_label, "")
                best_pair = None
                best_pair_score = 1e9
                for o2 in queued_orders:
                    if (
                        o2.order_id in consumed_ids
                        or o2.status != "QUEUED_FOR_ROBOT"
                        or o2.table_label == order.table_label
                        or o2.table_label in busy_tables
                    ):
                        continue
                    if cfg.TABLE_ZONE_MAP.get(o2.table_label, "") != z1:
                        continue
                    t2 = self.env.get_table_by_label(o2.table_label)
                    d12 = math.hypot(
                        tbl.service_point[0] - t2.service_point[0],
                        tbl.service_point[1] - t2.service_point[1],
                    )
                    if d12 <= cfg.MULTI_TRAY_MAX_STOP_DIST_M and best_agent.robot.battery_pct >= _required_trip_battery(best_agent, tbl, t2):
                        sc = d12 + 0.05 * self.order_manager.effective_priority_time(o2)
                        if sc < best_pair_score:
                            best_pair_score = sc
                            best_pair = (t2, o2)
                if best_pair is not None:
                    stop2_tbl, o2_lead = best_pair
                    stop2_orders = [o2_lead] + [
                        o3 for o3 in queued_orders
                        if o3.order_id != o2_lead.order_id
                        and o3.order_id not in consumed_ids
                        and o3.status == "QUEUED_FOR_ROBOT"
                        and o3.table_label == stop2_tbl.label
                    ]

            rank, slot = self.fleet.enqueue_pickup(best_idx)
            ok, _ = best_agent.assign_table_delivery(
                tbl, slot, sim_time=sim_time, allow_peak_resume=used_peak_resume, queue_rank=rank
            )
            if ok:
                best_agent.active_order_ids = [o_p.order_id for o_p in same_tbl_orders]
                best_agent.active_order_id = same_tbl_orders[0].order_id
                best_agent.carrying_dish_code = same_tbl_orders[0].items[0].code if same_tbl_orders[0].items else "M1"
                for o_p in same_tbl_orders:
                    self.order_manager.mark_assigned(o_p, best_agent.robot_id)
                    consumed_ids.add(o_p.order_id)
                busy_tables.add(order.table_label)

                if stop2_tbl is not None and stop2_orders:
                    s2_dish = stop2_orders[0].items[0].code if stop2_orders[0].items else "M1"
                    best_agent.secondary_stop = {
                        "order_ids": [o_s.order_id for o_s in stop2_orders],
                        "table_label": stop2_tbl.label,
                        "table_xy": stop2_tbl.service_point,
                        "is_vip": bool(stop2_tbl.is_vip),
                        "dish_code": s2_dish,
                    }
                    best_agent.secondary_dish_code = s2_dish
                    for o_s in stop2_orders:
                        self.order_manager.mark_assigned(o_s, best_agent.robot_id)
                        consumed_ids.add(o_s.order_id)
                    busy_tables.add(stop2_tbl.label)
                    latest_msg = f"Phân công {best_agent.name} (2 khay) -> {order.table_label} + {stop2_tbl.label}"
                else:
                    best_agent.secondary_stop = None
                    best_agent.secondary_dish_code = None
                    vip_tag = " [VIP]" if order.is_vip else ""
                    batch_tag = f" (gộp {len(same_tbl_orders)} đơn)" if len(same_tbl_orders) > 1 else ""
                    latest_msg = f"Phân công {best_agent.name} -> {order.table_label}{vip_tag}{batch_tag} (#{order.order_id})"

        # 4b. Smart Kitchen Pre-Staging (Package 2 + Auto-Chef): when a dish is nearly cooked (<= 4.5s)
        # and PICKUP is completely free, glide the closest healthy IDLE robot to PICKUP ahead of time
        # so dishes leave the counter in 0.8s flat instead of waiting 6-8s for a robot to exit S1-S5!
        if pkg_a and self.auto_chef and not self.fleet.pickup_queue:
            soon_cooking = [
                o for o in self.order_manager.get_cooking_orders()
                if o.cook_remaining_s <= 4.5
            ]
            if soon_cooking:
                pk_occupied = any(
                    math.hypot(a.robot.x - pk[0], a.robot.y - pk[1]) < 1.15
                    or (a.navigator.goal is not None and math.hypot(a.navigator.goal[0] - pk[0], a.navigator.goal[1] - pk[1]) < 0.85)
                    for a in self.fleet.agents
                )
                if not pk_occupied:
                    idle_ready = [
                        a for a in self.fleet.agents
                        if a.mode == "AUTO"
                        and a.state == "IDLE"
                        and not a.get_all_bound_order_ids()
                        and a.robot.battery_pct >= cfg.SMART_BATTERY_MIN_DISPATCH_PCT + 12.0
                    ]
                    if idle_ready:
                        closest_idle = min(idle_ready, key=lambda ag: math.hypot(ag.robot.x - pk[0], ag.robot.y - pk[1]))
                        res_st = closest_idle._plan_to(pk, sim_time)
                        if res_st.success:
                            closest_idle.state = "RETURNING"
                            closest_idle.navigator.last_status = "Chờ sẵn tại quầy PICKUP"

        return priority_msg if priority_msg is not None else latest_msg

    def reset(self) -> None:
        self.order_manager.reset()
        for agent in self.fleet.agents:
            agent.clear_all_orders()
            agent.last_completed_order_ids = []
            agent.last_completed_table_label = None
        self._auto_spawn_timer_s = 1.5
        self._last_deliveries = [a.deliveries_completed for a in self.fleet.agents]
