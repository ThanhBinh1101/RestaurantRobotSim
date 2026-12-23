"""
fleet.py — 5-Robot Fleet Manager, Multi-Robot LiDAR Perception, Priority & Anti-Deadlock Coordinator.

STRICT SENSOR ISOLATION:
  - Each robot perceives walls, tables, humans, AND the other 4 robots EXCLUSIVELY
    through its own noisy LiDAR 2D scan (`Lidar2D.scan(..., dynamic_circles=...)`).
  - `FleetManager` NEVER passes pedestrian coordinates to any planner or costmap.
  - Inter-robot right-of-way coordination (V2V radio yield) operates ONLY between
    robots using priority levels:
      Emergency Battery (5) > Carrying VIP / Manual (4) > Carrying Regular (3)
      > To Pickup / Low-Batt Charge (2) > Returning Empty (1) > Idle (0),
    with tie-breaking by lower `robot_id` and automatic Re-planning if stalled > 1.6 s.
"""

from typing import Dict, List, Optional, Tuple
import math
import numpy as np

import config as cfg
from costmap import GlobalCostmap, LidarOccupancyGrid
from environment import RestaurantEnvironment
from kinematics import normalize_angle
from robot_agent import RobotAgent


class FleetManager:
    """Orchestrates 5 concurrent serving robots, shared LiDAR mapping, and priority rules."""

    def __init__(
        self,
        env: RestaurantEnvironment,
        global_costmap: GlobalCostmap,
        num_robots: int = cfg.FLEET_TARGET_ROBOTS,
        algorithm: str = "A*",
        robot_type: str = cfg.ROBOT_TYPE_DIFF,
    ) -> None:
        self.env = env
        self.global_costmap = global_costmap
        self.occ_grid = LidarOccupancyGrid()
        self.algorithm = "A*" if algorithm.upper() == "A*" else "Dijkstra"
        self.robot_type: str = (
            cfg.ROBOT_TYPE_OMNI if str(robot_type).upper() == cfg.ROBOT_TYPE_OMNI else cfg.ROBOT_TYPE_DIFF
        )

        count = max(1, min(int(num_robots), len(cfg.FLEET_START_POSES)))
        self.agents: List[RobotAgent] = []
        for idx in range(count):
            agent = RobotAgent(
                robot_id=idx + 1,
                start_pose=cfg.FLEET_START_POSES[idx],
                home_dock_idx=idx,
                home_dock_xy=cfg.CHARGING_DOCKS[idx],
                color_rgb=cfg.ROBOT_FLEET_COLORS[idx % len(cfg.ROBOT_FLEET_COLORS)],
                global_costmap=global_costmap,
                algorithm=self.algorithm,
                lidar_seed=cfg.DEFAULT_LIDAR_SEED + idx * 17,
                smart_battery=self.env.package_a_antijam,
                robot_type=self.robot_type,
            )
            self.agents.append(agent)

        self.selected_idx: int = 0
        self.robot_robot_collision_count: int = 0
        self.active_alerts: List[str] = []
        self.last_event_message: str = ""
        self._map_tick_counter: int = 0
        self.pickup_queue: List[int] = []  # Strict FIFO ordered queue of robot_ids waiting for PICKUP counter!

        # Perform initial LiDAR sweep for all robots (force full map update)
        self.refresh_all_lidars(force_map_update=True)

    @property
    def selected_agent(self) -> RobotAgent:
        return self.agents[self.selected_idx]

    def get_robot_circles(self, exclude_idx: Optional[int] = None) -> List[Tuple[float, float, float]]:
        return [
            (a.robot.x, a.robot.y, a.robot.radius)
            for i, a in enumerate(self.agents)
            if i != exclude_idx
        ]

    def get_robot_circles_with_vel(self) -> List[Tuple[float, float, float, float, float, bool]]:
        """Return (x, y, r, vx_w, vy_w, is_trapped) so humans disperse cleanly around stalled/boxed robots."""
        return [
            (
                a.robot.x,
                a.robot.y,
                a.robot.radius,
                a.robot.vx_w,
                a.robot.vy_w,
                bool(a.is_moving_mission() and a.stuck_s >= 0.85),
            )
            for a in self.agents
        ]

    def set_fleet_robot_type(self, new_type: str) -> str:
        """Convert ALL robots in the fleet between DIFF (2-wheel) and OMNI (3-wheel) live!"""
        target_t = cfg.ROBOT_TYPE_OMNI if str(new_type).upper() == cfg.ROBOT_TYPE_OMNI else cfg.ROBOT_TYPE_DIFF
        self.robot_type = target_t
        for a in self.agents:
            a.set_robot_type(target_t)
        return self.robot_type

    def toggle_robot_type(self, selected_only: bool = False) -> Tuple[str, str]:
        """Toggle kinematics type for the whole fleet ([K]) or only the selected robot ([Shift+K])."""
        if selected_only:
            ag = self.selected_agent
            nxt = cfg.ROBOT_TYPE_OMNI if ag.robot_type == cfg.ROBOT_TYPE_DIFF else cfg.ROBOT_TYPE_DIFF
            ag.set_robot_type(nxt)
            lbl = "Omni 3 bánh (đa hướng)" if nxt == cfg.ROBOT_TYPE_OMNI else "Vi sai 2 bánh (Diff)"
            return nxt, f"{ag.name} -> Chuyển sang Robot {lbl}!"
        nxt = cfg.ROBOT_TYPE_OMNI if self.robot_type == cfg.ROBOT_TYPE_DIFF else cfg.ROBOT_TYPE_DIFF
        self.set_fleet_robot_type(nxt)
        lbl = "Omni 3 bánh (đa hướng — đi ngang mượt)" if nxt == cfg.ROBOT_TYPE_OMNI else "Vi sai 2 bánh (Differential Drive)"
        return nxt, f"Chuyển cả đội 5 robot -> {lbl}!"

    def pick_nearest_free_dock(self, agent_idx: int) -> Tuple[str, Tuple[float, float]]:
        """Pick the closest unoccupied Charging Dock S1..S5 for an emergency low-battery (<=18%) robot."""
        me = self.agents[agent_idx]
        candidates: List[Tuple[float, str, Tuple[float, float]]] = []
        for d_idx, dock_xy in enumerate(cfg.CHARGING_DOCKS):
            lbl = f"S{d_idx + 1}"
            busy = False
            for j, peer in enumerate(self.agents):
                if j == agent_idx:
                    continue
                if math.hypot(peer.robot.x - dock_xy[0], peer.robot.y - dock_xy[1]) < 0.85:
                    busy = True
                    break
                if peer.state in ("GOING_TO_CHARGE", "CHARGING") and peer.active_dock_label == lbl:
                    busy = True
                    break
                if peer.navigator.goal is not None and math.hypot(peer.navigator.goal[0] - dock_xy[0], peer.navigator.goal[1] - dock_xy[1]) < 0.75:
                    busy = True
                    break
            if not busy:
                d = math.hypot(me.robot.x - dock_xy[0], me.robot.y - dock_xy[1])
                candidates.append((d, lbl, dock_xy))
        if candidates:
            _, best_lbl, best_xy = min(candidates, key=lambda t: t[0])
            return best_lbl, best_xy
        return me.home_dock_label, me.home_dock_xy

    def get_robot_positions(self) -> List[Tuple[float, float]]:
        return [a.robot.position for a in self.agents]

    def select_robot(self, idx: int) -> RobotAgent:
        if 0 <= idx < len(self.agents):
            self.selected_idx = idx
        return self.selected_agent

    def toggle_selected_mode(self, sim_time: float) -> Tuple[str, str]:
        """Toggle AUTO <-> MANUAL for the selected robot with smooth return/charge resumption."""
        idx = self.selected_idx
        ag = self.agents[idx]
        if ag.mode == "AUTO":
            ag.set_mode("MANUAL", sim_time=sim_time)
            hint = "WASD trượt + QE xoay" if ag.robot_type == cfg.ROBOT_TYPE_OMNI else "WASD / Mũi tên lái tay"
            return "MANUAL", f"{ag.name} -> MANUAL ({hint} | [Tab] về AUTO)"
        # Returning MANUAL -> AUTO: supply smart return target & emergency dock so robot resumes immediately!
        em_dock = self.pick_nearest_free_dock(idx) if (self.env.package_a_antijam and ag.robot.battery_pct <= ag.crit_pct) else None
        ret_xy = self._pick_return_target(ag)
        ag.set_mode("AUTO", sim_time=sim_time, return_home_xy=ret_xy, emergency_dock_override=em_dock)
        if ag.state == "CHARGING":
            return "AUTO", f"{ag.name} -> AUTO (đang sạc tại {ag.active_dock_label})"
        if ag.state == "GOING_TO_CHARGE":
            return "AUTO", f"{ag.name} -> AUTO (pin yếu {ag.robot.battery_pct:.0f}% -> tự về sạc {ag.active_dock_label})"
        if ag.state == "RETURNING":
            return "AUTO", f"{ag.name} -> AUTO (tự quay về Bếp/Trạm & sẵn sàng nhận đơn!)"
        return "AUTO", f"{ag.name} -> AUTO (sẵn sàng nhận đơn!)"

    def hit_test_robot(self, wx: float, wy: float) -> Optional[int]:
        best_i: Optional[int] = None
        best_d = cfg.MULTI_ROBOT_CLICK_RADIUS
        for i, a in enumerate(self.agents):
            d = math.hypot(wx - a.robot.x, wy - a.robot.y)
            if d <= best_d:
                best_d = d
                best_i = i
        return best_i

    def toggle_algorithm(self, sim_time: float) -> str:
        self.algorithm = "Dijkstra" if self.algorithm == "A*" else "A*"
        for a in self.agents:
            a.navigator.set_algorithm(self.algorithm, current_pose=a.robot.pose, sim_time=sim_time)
            if a.navigator.current_plan and a.navigator.current_plan.success:
                a.logger.start_mission(
                    a.navigator.algorithm,
                    sim_time,
                    a.navigator.current_plan.nodes_expanded,
                    a.navigator.current_plan.planning_time_ms,
                )
        return self.algorithm

    def refresh_all_lidars(self, force_map_update: bool = False) -> None:
        """Scan 360-deg LiDAR for every robot (seeing walls, tables, humans, AND peer robots)."""
        ped_circles = self.env.get_dynamic_circles()
        self._map_tick_counter += 1
        do_map = force_map_update or (self._map_tick_counter % cfg.FLEET_MAP_UPDATE_STRIDE == 0)
        for i, a in enumerate(self.agents):
            peer_circles = self.get_robot_circles(exclude_idx=i)
            if peer_circles:
                peer_arr = np.array(peer_circles, dtype=np.float64)
                dyn = np.vstack([ped_circles, peer_arr]) if len(ped_circles) > 0 else peer_arr
            else:
                dyn = ped_circles
            scan = a.lidar.scan(a.robot.x, a.robot.y, a.robot.theta, self.env.static_aabbs, dyn)
            a.last_scan = scan
            if do_map:
                self.occ_grid.update(a.robot.x, a.robot.y, scan.ray_endpoints, scan.hit_mask)

    # ------------------------------------------------------------------
    # Ordered Robot Pickup Queue at QUẦY RA MÓN (Strict Counter Loading!)
    # ------------------------------------------------------------------
    def enqueue_pickup(self, agent_idx: int) -> Tuple[int, Tuple[float, float]]:
        """
        Register robot into the strict physical-arrival PICKUP queue if within Kitchen approach (<= 4.5 m).
        Faraway robots head toward the open tail slot and join the queue in exact physical arrival order
        the moment they reach the Kitchen apron (never blocking PICKUP empty from 12 m away!).
        """
        ag = self.agents[agent_idx]
        rid = ag.robot_id
        self.pickup_queue = [
            q_rid for q_rid in self.pickup_queue
            if any(a.robot_id == q_rid and a.mode == "AUTO" and a.state in ("TO_PICKUP", "LOADING") for a in self.agents)
        ]
        slots = cfg.ROBOT_PICKUP_QUEUE_SLOTS
        d_pk = math.hypot(ag.robot.x - cfg.KITCHEN_PICKUP_POINT[0], ag.robot.y - cfg.KITCHEN_PICKUP_POINT[1])
        if rid in self.pickup_queue:
            rank = self.pickup_queue.index(rid)
            return rank, slots[min(rank, len(slots) - 1)]
        if d_pk <= 4.80:
            self.pickup_queue.append(rid)
            rank = self.pickup_queue.index(rid)
            return rank, slots[min(rank, len(slots) - 1)]
        # Faraway robot: aim toward the current tail slot and join FIFO queue upon arriving near Kitchen!
        tail_idx = min(len(self.pickup_queue), len(slots) - 1)
        return -1, slots[tail_idx]

    def get_pickup_slot(self, agent_idx: int) -> Tuple[float, float]:
        """Return ordered PICKUP queue slot (backward-compatible helper)."""
        _, slot_xy = self.enqueue_pickup(agent_idx)
        return slot_xy

    def _sync_pickup_queue(self, sim_time: float) -> None:
        """
        Keep the Pass Counter PICKUP queue strictly ordered by physical arrival at Kitchen:
          - Removes any robot that finished LOADING -> DELIVERING, aborted to charge, or switched MANUAL.
          - Appends any TO_PICKUP robot once it enters the Kitchen approach (<= 4.8 m) in exact arrival order.
          - Nudges any IDLE robot parked on the PICKUP pad back to its dock if active pickup robots need it.
          - Holds Rank 0 briefly at Slot 1 while a just-loaded DELIVERING robot clears PICKUP (< 1.05 m),
            then smoothly advances every waiting robot 1 slot forward in exact FIFO order!
        """
        by_id = {a.robot_id: a for a in self.agents}
        pk_x, pk_y = cfg.KITCHEN_PICKUP_POINT
        slots = cfg.ROBOT_PICKUP_QUEUE_SLOTS

        self.pickup_queue = [
            rid for rid in self.pickup_queue
            if rid in by_id and by_id[rid].mode == "AUTO" and by_id[rid].state in ("TO_PICKUP", "LOADING")
        ]
        # Ensure any robot already physically LOADING at PICKUP stays at index 0
        for a in self.agents:
            if a.mode == "AUTO" and a.state == "LOADING":
                if a.robot_id in self.pickup_queue:
                    self.pickup_queue.remove(a.robot_id)
                self.pickup_queue.insert(0, a.robot_id)
        # Admit arriving TO_PICKUP robots into the physical FIFO queue in arrival order (closest first if simultaneous)
        arriving = [
            a for a in self.agents
            if a.mode == "AUTO"
            and a.state == "TO_PICKUP"
            and a.robot_id not in self.pickup_queue
            and math.hypot(a.robot.x - pk_x, a.robot.y - pk_y) <= 4.80
        ]
        arriving.sort(key=lambda a: (math.hypot(a.robot.x - pk_x, a.robot.y - pk_y), a.robot_id))
        for a in arriving:
            self.pickup_queue.append(a.robot_id)

        # If an IDLE robot is sitting right on the PICKUP pad while another robot needs PICKUP, move IDLE to dock!
        if self.pickup_queue:
            for a in self.agents:
                if (
                    a.mode == "AUTO"
                    and a.state == "IDLE"
                    and a.active_order_id is None
                    and math.hypot(a.robot.x - pk_x, a.robot.y - pk_y) < 0.85
                ):
                    res = a._plan_to(a.home_dock_xy, sim_time)
                    if res.success:
                        a.state = "RETURNING"
                        a.navigator.last_status = f"Nhường quầy PICKUP -> {a.home_dock_label}"

        # Hold Q1 cleanly until ANY non-queue departing robot (DELIVERING / GOING_TO_CHARGE / RETURNING) clears 1.65 m!
        pad_exiting_busy = any(
            a.robot_id not in self.pickup_queue
            and a.state in ("DELIVERING", "GOING_TO_CHARGE", "RETURNING")
            and math.hypot(a.robot.x - pk_x, a.robot.y - pk_y) < cfg.PICKUP_PAD_CLEAR_DIST
            for a in self.agents
        )

        for rank, rid in enumerate(self.pickup_queue):
            ag = by_id[rid]
            if ag.state == "LOADING":
                ag.pickup_queue_rank = 0
                ag.pickup_waiting_in_queue = False
                continue

            # Call-Up Rule (Solution A): Q3..Q5 robots already parked inside the Charging Station (x >= 19.0)
            # STAY CALMLY IN THEIR OWN DOCK waiting for their call-up until rank <= 1 (NEVER clogging S1-S5 door!)
            in_charging_zone = (19.0 <= ag.robot.x <= 23.1 and 10.7 <= ag.robot.y <= 15.2)
            if self.env.package_a_antijam and rank >= 2 and in_charging_zone:
                ag.pickup_queue_rank = rank
                ag.pickup_waiting_in_queue = True
                ag.navigator.clear_goal()
                ag.navigator.last_status = f"Chờ gọi lượt tại trạm (Q{rank + 1})"
                continue

            eff_slot_idx = (
                1
                if (rank == 0 and pad_exiting_busy and math.hypot(ag.robot.x - pk_x, ag.robot.y - pk_y) > cfg.PICKUP_ARRIVAL_DIST + 0.15)
                else min(rank, len(slots) - 1)
            )
            desired_xy = slots[eff_slot_idx]

            # Already at exact PICKUP and authorized as Rank 0!
            if rank == 0 and not pad_exiting_busy and math.hypot(ag.robot.x - pk_x, ag.robot.y - pk_y) <= cfg.PICKUP_ARRIVAL_DIST:
                ag.pickup_queue_rank = 0
                ag.pickup_waiting_in_queue = False
                ag.state = "LOADING"
                ag.state_timer_s = cfg.KITCHEN_LOAD_TIME_S
                ag.navigator.clear_goal()
                ag.navigator.last_status = f"Nhận món tại PICKUP ({ag.target_table_label})"
                continue

            goal_diff = (
                ag.navigator.goal is None
                or math.hypot(ag.navigator.goal[0] - desired_xy[0], ag.navigator.goal[1] - desired_xy[1]) > 0.25
            )
            at_desired = math.hypot(ag.robot.x - desired_xy[0], ag.robot.y - desired_xy[1]) <= cfg.GOAL_TOLERANCE + 0.12

            old_rank = ag.pickup_queue_rank
            ag.pickup_queue_rank = rank
            if rank == 0 and pad_exiting_busy and at_desired:
                ag.pickup_waiting_in_queue = True
                ag.navigator.clear_goal()
                ag.navigator.last_status = "Chờ xe trước rời quầy PICKUP"
                continue

            if (old_rank != rank) or (rank == 0 and ag.pickup_waiting_in_queue and not pad_exiting_busy) or (not ag.pickup_waiting_in_queue and goal_diff):
                if at_desired and rank >= 1:
                    ag.pickup_waiting_in_queue = True
                    ag.navigator.clear_goal()
                    ag.navigator.last_status = f"Xếp hàng lấy món (#{rank + 1})"
                else:
                    ag.pickup_waiting_in_queue = False
                    ag._plan_to(desired_xy, sim_time)
                    ag.navigator.last_status = (
                        f"Đến quầy PICKUP ({ag.target_table_label})"
                        if rank == 0
                        else f"Xếp hàng PICKUP #{rank + 1} ({ag.target_table_label})"
                    )

    def _pick_return_target(self, agent: RobotAgent) -> Tuple[float, float]:
        """
        Smart Kitchen Staging after serving a table:
          - Package A v2: Battery <= 42% returns directly to Charging Dock for proactive top-up,
            and stages at most ONE warm robot at Pass Counter (never blocking the y=12.65 exit throat!).
          - Standard mode: Battery <= 25% -> home dock, >= 55% -> up to 2 Kitchen staging slots.
        """
        if self.env.package_a_antijam:
            if agent.robot.battery_pct <= cfg.SMART_BATTERY_PROACTIVE_IDLE_PCT:
                return agent.home_dock_xy
            candidate_slots = (cfg.KITCHEN_PICKUP_POINT,)
        else:
            if agent.robot.battery_pct <= cfg.BATTERY_LOW_WARN + 5.0:
                return agent.home_dock_xy
            candidate_slots = (
                cfg.KITCHEN_STAGING_SLOTS
                if agent.robot.battery_pct >= cfg.SMART_STAGING_MIN_BATTERY
                else (cfg.KITCHEN_PICKUP_POINT,)
            )
        for slot in candidate_slots:
            busy = False
            for peer in self.agents:
                if peer.robot_id == agent.robot_id:
                    continue
                if math.hypot(peer.robot.x - slot[0], peer.robot.y - slot[1]) < 1.10:
                    busy = True
                    break
                if peer.navigator.goal is not None and math.hypot(peer.navigator.goal[0] - slot[0], peer.navigator.goal[1] - slot[1]) < 0.95:
                    busy = True
                    break
            if not busy:
                return slot
        return agent.home_dock_xy

    # ------------------------------------------------------------------
    # Mission Dispatch Helpers
    # ------------------------------------------------------------------
    def assign_selected_to_table(self, table_spec: cfg.TableSpec, sim_time: float) -> Tuple[bool, str]:
        a = self.selected_agent
        rank, slot = self.enqueue_pickup(self.selected_idx)
        return a.assign_table_delivery(table_spec, slot, sim_time, queue_rank=rank)

    def dispatch_demo_5_robots(self, sim_time: float) -> str:
        """Dispatch all 5 robots simultaneously to 5 distinct zones (VIP 1, VIP 2, Patio P1, B5, B9)."""
        dispatched = 0
        for i, a in enumerate(self.agents):
            if a.mode != "AUTO":
                a.set_mode("AUTO", sim_time=sim_time)
            if a.robot.battery_pct <= a.low_warn_pct:
                a.send_to_charge(sim_time, reason=f"Pin yếu <= {int(a.low_warn_pct)}%")
                continue
            tbl_lbl = cfg.STAGE2_DEMO_TABLES[i % len(cfg.STAGE2_DEMO_TABLES)]
            tbl = self.env.get_table_by_label(tbl_lbl)
            rank, slot = self.enqueue_pickup(i)
            ok, _ = a.assign_table_delivery(tbl, slot, sim_time, queue_rank=rank)
            if ok:
                dispatched += 1
        return f"Đã điều phối đồng thời {dispatched}/{len(self.agents)} robot xếp hàng lấy món!"

    # ------------------------------------------------------------------
    # Multi-Robot Priority Yield & Anti-Deadlock Coordinator (V2V Only)
    # ------------------------------------------------------------------
    def _compute_priority_overrides(
        self,
        dt: float,
    ) -> Tuple[Dict[int, Optional[float]], Dict[int, bool], Dict[int, bool]]:
        """
        Compute courteous V2V speed caps (`v_max_override`), anti-deadlock replans, and
        controlled LiDAR-safe back-off triggers exclusively between robots (zero pedestrian access):
          1. Stationary P0 peers (CHARGING / IDLE / LOADING / SERVING): NEVER hard-freeze (v=0)!
          2. Moving peers: Higher priority rank keeps right-of-way (Package A v2 breaks ties in favor
             of lower-battery GOING_TO_CHARGE robots so low-battery robots never wait outside S1-S5!).
          3. Package A v2 Cluster Escape (>= 2 stalled peers) + Back-Off:
             Detects 2- or 3-robot choke knots (e.g. Kitchen-Bar-Charging triangle), grants temporary
             `escape_all_peers` right-of-way (2.6s) to the single highest-priority robot while commanding
             the lowest-priority frontal blocker to back off gently via LiDAR (-0.20 m/s for 0.9s)!
        """
        pkg_a = self.env.package_a_antijam
        n = len(self.agents)
        v_caps: Dict[int, Optional[float]] = {i: None for i in range(n)}
        force_replans: Dict[int, bool] = {i: False for i in range(n)}
        force_backoffs: Dict[int, bool] = {i: False for i in range(n)}
        yielding_flags: Dict[int, str] = {i: "" for i in range(n)}

        def _row_rank(ag: RobotAgent) -> Tuple[int, int, float, int]:
            p_val = ag.get_priority()
            if pkg_a:
                is_chg = 1 if ag.state == "GOING_TO_CHARGE" else 0
                batt_key = -round(ag.robot.battery_pct, 1) if is_chg else 0.0
                return (p_val, is_chg, batt_key, -ag.robot_id)
            return (p_val, 0, 0.0, -ag.robot_id)

        # 1. Update per-robot progress/stall timers, escape timers & back-off timers
        for a in self.agents:
            a.escape_timer_s = max(0.0, a.escape_timer_s - dt)
            if a.escape_timer_s <= 0.0:
                a.escape_peer_id = None
                a.escape_all_peers = False
            a.backoff_timer_s = max(0.0, a.backoff_timer_s - dt)
            if not a.is_moving_mission():
                a.stuck_anchor_xy = None
                a.stuck_s = 0.0
                a.watchdog_anchor_xy = None
                a.watchdog_stuck_s = 0.0
                continue
            if a.stuck_anchor_xy is None:
                a.stuck_anchor_xy = a.robot.position
                a.stuck_s = 0.0
            elif math.hypot(a.robot.x - a.stuck_anchor_xy[0], a.robot.y - a.stuck_anchor_xy[1]) >= 0.14:
                a.stuck_anchor_xy = a.robot.position
                a.stuck_s = 0.0
            else:
                a.stuck_s += dt
            # Anti-Starvation Watchdog (4.5s): catches ANY robot trapped in a crowd ring or complex choke!
            if a.watchdog_anchor_xy is None:
                a.watchdog_anchor_xy = a.robot.position
                a.watchdog_stuck_s = 0.0
            elif math.hypot(a.robot.x - a.watchdog_anchor_xy[0], a.robot.y - a.watchdog_anchor_xy[1]) >= 0.22:
                a.watchdog_anchor_xy = a.robot.position
                a.watchdog_stuck_s = 0.0
            else:
                a.watchdog_stuck_s += dt

        # 1a. Package A v3: 4.5-Second Anti-Starvation Watchdog (LiDAR 360-deg escape + fresh replan!)
        if pkg_a:
            for i, a in enumerate(self.agents):
                if a.is_moving_mission() and a.watchdog_stuck_s >= cfg.MULTI_ROBOT_WATCHDOG_STUCK_S:
                    a.backoff_timer_s = 1.15
                    a.escape_timer_s = 2.80
                    a.escape_all_peers = True
                    a.escape_peer_id = None
                    a.watchdog_stuck_s = 0.0
                    a.stuck_s = 0.0
                    a.yield_timer_s = 0.0
                    force_replans[i] = True

        # 1b. Package A v2: Multi-Robot Cluster Escape (>=2 stalled peers) + Controlled LiDAR Back-Off!
        if pkg_a:
            stalled_idxs = [
                i for i, a in enumerate(self.agents)
                if a.is_moving_mission() and a.stuck_s >= cfg.MULTI_ROBOT_CLUSTER_STUCK_S
            ]
            visited: set = set()
            for start_i in stalled_idxs:
                if start_i in visited:
                    continue
                comp: List[int] = []
                stack = [start_i]
                visited.add(start_i)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    ac = self.agents[cur]
                    for cand in stalled_idxs:
                        if cand not in visited:
                            ab = self.agents[cand]
                            if math.hypot(ac.robot.x - ab.robot.x, ac.robot.y - ab.robot.y) < 1.95:
                                visited.add(cand)
                                stack.append(cand)
                if len(comp) < 2:
                    continue
                if any(self.agents[k].escape_timer_s > 0.0 or self.agents[k].backoff_timer_s > 0.0 for k in comp):
                    continue
                # Pick highest-ranked Winner (preferring low-battery GOING_TO_CHARGE or food exiting Kitchen!)
                winner = max(
                    comp,
                    key=lambda idx_c: (
                        _row_rank(self.agents[idx_c]),
                        1 if self.agents[idx_c].state == "DELIVERING" else 0,
                    ),
                )
                aw = self.agents[winner]
                aw.escape_timer_s = cfg.MULTI_ROBOT_ESCAPE_DURATION_S
                aw.escape_all_peers = True
                aw.escape_peer_id = None
                aw.stuck_s = 0.0
                aw.yield_timer_s = 0.0
                force_replans[winner] = True

                # Command the lowest-ranked peer directly blocking Winner's front cone to back off gently!
                cw, sw = math.cos(aw.robot.theta), math.sin(aw.robot.theta)
                front_blockers = []
                for other_i in comp:
                    if other_i == winner:
                        continue
                    ao = self.agents[other_i]
                    ddx, ddy = ao.robot.x - aw.robot.x, ao.robot.y - aw.robot.y
                    dd = math.hypot(ddx, ddy)
                    fwd_w = ddx * cw + ddy * sw
                    if dd < 1.75 and fwd_w > 0.05:
                        front_blockers.append(other_i)
                if front_blockers:
                    blocker = min(front_blockers, key=lambda idx_b: _row_rank(self.agents[idx_b]))
                    ab = self.agents[blocker]
                    ab.backoff_timer_s = cfg.MULTI_ROBOT_BACKOFF_DURATION_S
                    ab.stuck_s = 0.0
                    ab.yield_timer_s = 0.0
                    force_replans[blocker] = True

        for i, a in enumerate(self.agents):
            if a.backoff_timer_s > 0.0 and a.is_moving_mission():
                force_backoffs[i] = True
                yielding_flags[i] = "Lùi mở nút kẹt"

        # 2. Pairwise V2V right-of-way evaluation
        for i in range(n):
            ai = self.agents[i]
            if not ai.is_moving_mission() or force_backoffs[i]:
                continue
            for j in range(n):
                if i == j:
                    continue
                aj = self.agents[j]
                dx = aj.robot.x - ai.robot.x
                dy = aj.robot.y - ai.robot.y
                dist = math.hypot(dx, dy)
                if dist > cfg.MULTI_ROBOT_CONFLICT_DIST:
                    continue

                # Swept-corridor projection in robot i's frame:
                # Peers already cleanly offset in the opposite passing lane (lat >= 0.90 m)
                # must NEVER trigger a false V2V hold!
                ci, si = math.cos(ai.robot.theta), math.sin(ai.robot.theta)
                fwd = dx * ci + dy * si
                lat = abs(-dx * si + dy * ci)

                peer_stationary = (not aj.is_moving_mission()) and (abs(aj.robot.v) < 0.05)

                # Case A: Stationary peer (CHARGING / IDLE / LOADING / SERVING / parked MANUAL)
                if peer_stationary:
                    if fwd > 0.05 and lat < 0.82:
                        if aj.mode == "MANUAL" and dist < 1.55:
                            cap = 0.0 if dist < 1.05 else 0.35
                            if v_caps[i] is None or cap < v_caps[i]:
                                v_caps[i] = cap
                                yielding_flags[i] = f"Tránh {aj.name} (MANUAL)"
                        elif dist < cfg.MULTI_ROBOT_STATIONARY_CAUTION_DIST:
                            cap = cfg.MULTI_ROBOT_STATIONARY_CAUTION_SPEED
                            if v_caps[i] is None or cap < v_caps[i]:
                                v_caps[i] = cap
                    continue

                # Case B: Moving peer — cluster escape & scoped mutual-stall escape
                pj = aj.get_priority()
                if ai.escape_timer_s > 0.0 and (ai.escape_all_peers or ai.escape_peer_id == aj.robot_id):
                    continue  # ai holds temporary escape right-of-way!
                elif aj.escape_timer_s > 0.0 and (aj.escape_all_peers or aj.escape_peer_id == ai.robot_id):
                    peer_has_row = True
                else:
                    peer_has_row = _row_rank(aj) > _row_rank(ai)

                if not peer_has_row:
                    continue

                cj, sj = math.cos(aj.robot.theta), math.sin(aj.robot.theta)
                head_on = (ci * cj + si * sj) < -0.50
                lat_in_peer = abs(-dx * sj + dy * cj)

                esc_thresh = cfg.MULTI_ROBOT_DOORWAY_ESCAPE_S if (head_on and dist < 1.45) else cfg.MULTI_ROBOT_MUTUAL_ESCAPE_S
                if (
                    dist < 1.65
                    and abs(ai.robot.v) < 0.12
                    and abs(aj.robot.v) < 0.12
                    and ai.stuck_s >= esc_thresh
                    and aj.stuck_s >= esc_thresh
                    and ai.escape_timer_s <= 0.0
                    and aj.escape_timer_s <= 0.0
                ):
                    ai.escape_timer_s = cfg.MULTI_ROBOT_ESCAPE_DURATION_S
                    ai.escape_peer_id = aj.robot_id
                    ai.stuck_s = 0.0
                    aj.stuck_s = 0.0
                    ai.yield_timer_s = 0.0
                    force_replans[i] = True
                    continue

                if fwd <= 0.05:
                    continue
                if (lat >= 0.88 and lat_in_peer >= 0.88) or (not head_on and lat >= 0.88):
                    continue
                ang_i_to_j = abs(normalize_angle(math.atan2(dy, dx) - ai.robot.theta))
                if ang_i_to_j > math.radians(70.0):
                    continue

                vix, viy = ai.robot.vx_w, ai.robot.vy_w
                vjx, vjy = aj.robot.vx_w, aj.robot.vy_w
                closing = ((vix - vjx) * dx + (viy - vjy) * dy) / max(dist, 1e-6)

                lane_overlap = min(lat, lat_in_peer) if head_on else lat
                if dist < cfg.MULTI_ROBOT_HOLD_DIST and lane_overlap < 0.80 and ang_i_to_j < math.radians(55.0):
                    cap = 0.0
                    if v_caps[i] is None or cap < v_caps[i]:
                        v_caps[i] = cap
                        yielding_flags[i] = f"Nhường {aj.name} (P{pj})"
                elif dist < cfg.MULTI_ROBOT_YIELD_DIST and lane_overlap < 0.88 and (closing > -0.10 or ang_i_to_j < math.radians(45.0)):
                    cap = cfg.MULTI_ROBOT_YIELD_SPEED
                    if v_caps[i] is None or cap < v_caps[i]:
                        v_caps[i] = cap
                        yielding_flags[i] = f"Giảm tốc nhường {aj.name}"

        for i, a in enumerate(self.agents):
            a.last_yield_reason = yielding_flags[i]
            if yielding_flags[i] and not force_backoffs[i]:
                a.yield_timer_s += dt
                if a.yield_timer_s >= cfg.MULTI_ROBOT_DEADLOCK_REPLAN_S:
                    force_replans[i] = True
                    a.yield_timer_s = 0.0
            else:
                a.yield_timer_s = max(0.0, a.yield_timer_s - 0.5 * dt)

        return v_caps, force_replans, force_backoffs

    # ------------------------------------------------------------------
    # Main Simulation Tick (Fixed DT = 0.05 s)
    # ------------------------------------------------------------------
    def step(
        self,
        dt: float,
        sim_time: float,
        manual_cmd: Tuple[float, ...] = (0.0, 0.0),
        pending_orders: int = 0,
    ) -> Optional[str]:
        """Advance humans, 5-robot LiDAR scans, priority DWA/Omni/Manual controls & audits."""
        # Sync Package A smart-battery & load-adaptive charging flags live!
        pkg_a = self.env.package_a_antijam
        high_load = bool(pkg_a and pending_orders >= cfg.SMART_BATTERY_HIGHLOAD_ORDER_THRESH)
        for a in self.agents:
            a.smart_battery = pkg_a
            a.high_load_mode = high_load

        # 1. Step humans with ALL 5 robot circles (+ world velocities in Package A for dead-zone clearance!)
        rob_info = self.get_robot_circles_with_vel() if pkg_a else self.get_robot_circles()
        self.env.step_pedestrians(dt, robot_circles=rob_info)

        # 2. Scan LiDAR for all 5 robots (other robots visible strictly through LiDAR!)
        self.refresh_all_lidars()

        # 2b. Synchronize ordered Pass Counter PICKUP queue (advance waiting robots smoothly when Rank 0 exits!)
        self._sync_pickup_queue(sim_time)

        # 3. Compute V2V inter-robot priority yield, cluster escape & controlled LiDAR back-off overrides
        v_caps, force_replans, force_backoffs = self._compute_priority_overrides(dt)

        latest_msg: Optional[str] = None
        alerts: List[str] = []

        # 3b. Load-Adaptive Proactive Staggered Charging: pause 48% top-up during >=4 queued-order surges!
        if pkg_a and not high_load:
            charging_cnt = sum(1 for a in self.agents if a.state in ("CHARGING", "GOING_TO_CHARGE"))
            healthy_cnt = sum(
                1 for a in self.agents
                if a.mode == "AUTO" and a.state not in ("CHARGING", "GOING_TO_CHARGE") and a.robot.battery_pct > 38.0
            )
            if charging_cnt < 2 and healthy_cnt >= 2:
                stagger_cands = [
                    a for a in self.agents
                    if a.mode == "AUTO"
                    and a.state in ("IDLE", "RETURNING")
                    and a.active_order_id is None
                    and not a.robot.carrying_food
                    and a.robot.battery_pct <= cfg.SMART_BATTERY_PROACTIVE_IDLE_PCT
                ]
                if stagger_cands:
                    lowest = min(stagger_cands, key=lambda ag: ag.robot.battery_pct)
                    ok_s, _ = lowest.send_to_charge(sim_time, reason="")
                    if ok_s:
                        latest_msg = f"Sạc luân phiên: {lowest.name} ({lowest.robot.battery_pct:.0f}%) -> {lowest.active_dock_label}"

        # 4. Step each robot agent
        for i, a in enumerate(self.agents):
            # Battery monitoring in AUTO mode (with nearest-free dock override on <=crit emergency!)
            em_dock = self.pick_nearest_free_dock(i) if (pkg_a and a.robot.battery_pct <= a.crit_pct) else None
            batt_msg = a.check_and_trigger_auto_charge(sim_time, emergency_dock_override=em_dock)
            if batt_msg:
                latest_msg = batt_msg
            if a.robot.battery_pct <= a.low_warn_pct and a.state != "CHARGING":
                alerts.append(f"{a.name}: {a.robot.battery_pct:.0f}% -> {a.active_dock_label}")

            is_omni = (a.robot_type == cfg.ROBOT_TYPE_OMNI)
            if a.mode == "MANUAL":
                # Manual driving strictly obeys active kinematics (DIFF 2-wheel OR OMNI 3-wheel) & 1-step V_d!
                if i == self.selected_idx:
                    if len(manual_cmd) >= 3:
                        vx_des, vy_des, w_des = float(manual_cmd[0]), float(manual_cmd[1]), float(manual_cmd[2])
                    else:
                        vx_des, vy_des, w_des = float(manual_cmd[0]), 0.0, float(manual_cmd[1])
                else:
                    vx_des, vy_des, w_des = 0.0, 0.0, 0.0

                def _manual_pose_blocked(cx_t: float, cy_t: float) -> Tuple[bool, bool, bool]:
                    c_st, _ = self.env.check_robot_collision(cx_t, cy_t, a.robot.radius, include_pedestrians=False)
                    c_pr = any(
                        math.hypot(cx_t - p.robot.x, cy_t - p.robot.y) < (a.robot.radius + p.robot.radius - 0.01)
                        for j, p in enumerate(self.agents) if j != i
                    )
                    c_pd = self.env.check_robot_approaching_pedestrian(a.robot.x, a.robot.y, cx_t, cy_t, a.robot.radius)
                    return c_st, c_pr, c_pd

                if is_omni:
                    prev_state = (a.robot.v1, a.robot.v2, a.robot.v3, a.robot.vx_r, a.robot.vy_r, a.robot.v, a.robot.omega)
                    a.robot.set_velocity_omni(vx_des, vy_des, w_des, dt=dt)
                    cand_x = a.robot.x + a.robot.vx_w * dt
                    cand_y = a.robot.y + a.robot.vy_w * dt
                    col_static, col_peer, col_ped = _manual_pose_blocked(cand_x, cand_y)
                    # Smooth holonomic axis-slide if diagonal move grazed a wall/furniture
                    if (col_static or col_peer or col_ped) and abs(vx_des) > 1e-3 and abs(vy_des) > 1e-3:
                        for svx, svy in ((vx_des, 0.0), (0.0, vy_des)):
                            a.robot.v1, a.robot.v2, a.robot.v3, a.robot.vx_r, a.robot.vy_r, a.robot.v, a.robot.omega = prev_state
                            a.robot.set_velocity_omni(svx, svy, w_des, dt=dt)
                            sx_t = a.robot.x + a.robot.vx_w * dt
                            sy_t = a.robot.y + a.robot.vy_w * dt
                            c1, c2, c3 = _manual_pose_blocked(sx_t, sy_t)
                            if not (c1 or c2 or c3):
                                col_static, col_peer, col_ped = False, False, False
                                break
                else:
                    prev_state = (a.robot.v_l, a.robot.v_r, a.robot.v, a.robot.omega)
                    a.robot.set_velocity_vw(vx_des, w_des, dt=dt)
                    cand_x = a.robot.x + a.robot.v * math.cos(a.robot.theta) * dt
                    cand_y = a.robot.y + a.robot.v * math.sin(a.robot.theta) * dt
                    col_static, col_peer, col_ped = _manual_pose_blocked(cand_x, cand_y)

                if col_static or col_peer or col_ped:
                    # Brake translation strictly inside 1-step V_d WHILE permitting in-place rotation (when battery > 0)!
                    w_allow = w_des if a.robot.battery_pct > 0.0 else 0.0
                    if is_omni:
                        a.robot.v1, a.robot.v2, a.robot.v3, a.robot.vx_r, a.robot.vy_r, a.robot.v, a.robot.omega = prev_state
                        a.robot.set_velocity_omni(0.0, 0.0, w_allow, dt=dt)
                    else:
                        a.robot.v_l, a.robot.v_r, a.robot.v, a.robot.omega = prev_state
                        a.robot.set_velocity_vw(0.0, w_allow, dt=dt)
                    a.robot.theta = normalize_angle(a.robot.theta + a.robot.omega * dt)
                    a.robot._update_battery(dt)
                    dx, dy = 0.0, 0.0
                    a.manual_contact_warn = True
                    reason_c = "Khách chắn trước!" if (col_ped and not col_static and not col_peer) else "Chạm vật cản! (Xoay hoặc lùi)"
                    a.navigator.last_status = f"MANUAL ({a.name}: {reason_c})"
                else:
                    dx, dy, _ = a.robot.step(dt)
                    a.manual_contact_warn = False
                    hint = "WASD dịch + QE xoay" if is_omni else "WASD/Mũi tên"
                    a.navigator.last_status = f"MANUAL ({a.name}: {hint})"

                if a.robot.battery_pct <= cfg.BATTERY_LOW_WARN and not a.low_battery_warned:
                    a.low_battery_warned = True
                    latest_msg = f"CẢNH BÁO: {a.name} (MANUAL) pin yếu ({a.robot.battery_pct:.0f}%) — Bấm [Tab] về AUTO để tự sạc!"

                col_any, _ = self.env.check_robot_collision(a.robot.x, a.robot.y, a.robot.radius)
                a.logger.record_step(
                    sim_time=sim_time, dt=dt, dx=dx, dy=dy,
                    v=a.robot.v, omega=a.robot.omega,
                    min_lidar_range=a.last_scan.min_range if a.last_scan else cfg.LIDAR_MAX_RANGE,
                    collided_truth=col_any,
                    replanned=False,
                    vx_r=a.robot.vx_r, vy_r=a.robot.vy_r,
                )
                continue

            # AUTO mode dwell states (LOADING / SERVING / CHARGING / Waiting in ordered PICKUP queue)
            if a.state in ("LOADING", "SERVING", "CHARGING") or (a.state == "TO_PICKUP" and a.pickup_waiting_in_queue):
                was_charging = (a.state == "CHARGING")
                if a.state in ("LOADING", "SERVING", "CHARGING"):
                    ret_xy = self._pick_return_target(a)
                    ev = a.step_dwell_timers(dt, sim_time, ret_xy)
                    if ev:
                        latest_msg = ev
                dx, dy = 0.0, 0.0
                if not was_charging:
                    w_align = 0.0
                    if a.state == "TO_PICKUP" and a.pickup_waiting_in_queue:
                        err_n = normalize_angle(math.pi / 2.0 - a.robot.theta)
                        w_align = float(np.clip(1.8 * err_n, -1.2, 1.2))
                    if is_omni:
                        a.robot.set_velocity_omni(0.0, 0.0, w_align, dt=dt)
                    else:
                        a.robot.set_velocity_vw(0.0, w_align, dt=dt)
                    dx, dy, _ = a.robot.step(dt)
                col_dw, _ = self.env.check_robot_collision(a.robot.x, a.robot.y, a.robot.radius)
                a.logger.record_step(
                    sim_time=sim_time, dt=dt, dx=dx, dy=dy,
                    v=a.robot.v, omega=a.robot.omega,
                    min_lidar_range=a.last_scan.min_range if a.last_scan else cfg.LIDAR_MAX_RANGE,
                    collided_truth=col_dw,
                    replanned=False,
                    vx_r=a.robot.vx_r, vy_r=a.robot.vy_r,
                )
                continue

            # AUTO active navigation states (Differential DWA OR Holonomic Omni DWA — 100% LiDAR-only!)
            scan = a.last_scan
            hits = scan.hit_points_world if scan is not None else np.empty((0, 2), dtype=np.float64)
            nav_info = a.navigator.compute_control(
                pose=a.robot.pose,
                vel=(a.robot.v, a.robot.omega),
                lidar_hits_world=hits,
                sim_time=sim_time,
                v_max_override=v_caps[i],
                force_replan=force_replans[i],
                force_backoff=force_backoffs[i],
                vel_xy=(a.robot.vx_r, a.robot.vy_r) if is_omni else None,
            )
            if is_omni:
                a.robot.set_velocity_omni(nav_info.v_cmd, nav_info.vy_cmd, nav_info.omega_cmd, dt=dt)
            else:
                a.robot.set_velocity_vw(nav_info.v_cmd, nav_info.omega_cmd, dt=dt)
            dx, dy, _ = a.robot.step(dt)

            if a.last_yield_reason and not nav_info.reached:
                a.navigator.last_status = a.last_yield_reason

            col_env, _ = self.env.check_robot_collision(a.robot.x, a.robot.y, a.robot.radius)
            a.logger.record_step(
                sim_time=sim_time, dt=dt, dx=dx, dy=dy,
                v=a.robot.v, omega=a.robot.omega,
                min_lidar_range=scan.min_range if scan is not None else cfg.LIDAR_MAX_RANGE,
                collided_truth=col_env,
                replanned=nav_info.replanned,
                vx_r=a.robot.vx_r, vy_r=a.robot.vy_r,
            )

            if nav_info.reached:
                ev = a.on_goal_reached(sim_time)
                if ev:
                    latest_msg = ev

        # 5. Audit pairwise robot-to-robot truth collisions
        for i in range(len(self.agents)):
            for j in range(i + 1, len(self.agents)):
                ai, aj = self.agents[i], self.agents[j]
                if math.hypot(ai.robot.x - aj.robot.x, ai.robot.y - aj.robot.y) < (ai.robot.radius + aj.robot.radius - 0.01):
                    self.robot_robot_collision_count += 1
                    ai.logger.collision_count += 1
                    aj.logger.collision_count += 1

        self.active_alerts = alerts
        if latest_msg:
            self.last_event_message = latest_msg
        return latest_msg

    # ------------------------------------------------------------------
    # Fleet Aggregates & Reset
    # ------------------------------------------------------------------
    def total_deliveries(self) -> int:
        return sum(a.deliveries_completed for a in self.agents)

    def total_collisions(self) -> int:
        return sum(a.logger.collision_count for a in self.agents)

    def total_replans(self) -> int:
        return sum(a.navigator.replan_count for a in self.agents)

    def reset(self) -> None:
        self.occ_grid.reset()
        self.robot_robot_collision_count = 0
        self.active_alerts.clear()
        self.last_event_message = ""
        self._map_tick_counter = 0
        self.pickup_queue.clear()
        for a in self.agents:
            a.reset()
        self.env.reset_people(robot_positions=self.get_robot_positions())
        self.refresh_all_lidars(force_map_update=True)
