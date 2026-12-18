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
    ) -> None:
        self.env = env
        self.global_costmap = global_costmap
        self.occ_grid = LidarOccupancyGrid()
        self.algorithm = "A*" if algorithm.upper() == "A*" else "Dijkstra"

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
            )
            self.agents.append(agent)

        self.selected_idx: int = 0
        self.robot_robot_collision_count: int = 0
        self.active_alerts: List[str] = []
        self.last_event_message: str = ""
        self._map_tick_counter: int = 0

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

    def get_robot_positions(self) -> List[Tuple[float, float]]:
        return [a.robot.position for a in self.agents]

    def select_robot(self, idx: int) -> RobotAgent:
        if 0 <= idx < len(self.agents):
            self.selected_idx = idx
        return self.selected_agent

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
    # Kitchen Pickup / Return Slot Allocation (Prevents Multi-Robot Pile-Up)
    # ------------------------------------------------------------------
    def get_pickup_slot(self, agent_idx: int) -> Tuple[float, float]:
        """
        Assign Kitchen Pickup apron slot with anti-congestion staging:
          - If < KITCHEN_APRON_MAX_ACTIVE robots are already targeting inner apron slots (0, 1),
            assign the first free slot from slot 0 onward.
          - Otherwise steer the 3rd+ arriving robot to outer staging slots (2, 3, 4) first
            so Kitchen_Apron never jams!
        """
        inner_active = 0
        for j, peer in enumerate(self.agents):
            if j == agent_idx:
                continue
            if peer.state in ("TO_PICKUP", "LOADING") and (16.0 <= peer.robot.x <= 19.2 and 13.1 <= peer.robot.y <= 15.2):
                inner_active += 1
            elif peer.navigator.goal is not None and (16.0 <= peer.navigator.goal[0] <= 19.2 and 13.5 <= peer.navigator.goal[1] <= 15.2):
                inner_active += 1

        slots = cfg.KITCHEN_WAIT_SLOTS
        ordered = (slots[2:] + slots[:2]) if inner_active >= cfg.KITCHEN_APRON_MAX_ACTIVE else slots
        for slot in ordered:
            occupied = False
            for j, peer in enumerate(self.agents):
                if j == agent_idx:
                    continue
                if math.hypot(peer.robot.x - slot[0], peer.robot.y - slot[1]) < 0.95:
                    occupied = True
                    break
                if peer.navigator.goal is not None and math.hypot(peer.navigator.goal[0] - slot[0], peer.navigator.goal[1] - slot[1]) < 0.75:
                    occupied = True
                    break
            if not occupied:
                return slot
        return cfg.KITCHEN_PICKUP_POINT

    def _pick_return_target(self, agent: RobotAgent) -> Tuple[float, float]:
        """
        Smart Kitchen Staging after serving a table:
          - Battery <= 25% -> always return directly to dedicated Charging Dock S1..S5.
          - Battery >= 55% -> stage at first free Kitchen staging slot (up to 2 warm robots near Pass Counter!)
            cutting next-order dispatch response time by 5-10 s!
          - Otherwise -> return cleanly to dedicated home dock S1..S5.
        """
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
        slot = self.get_pickup_slot(self.selected_idx)
        return a.assign_table_delivery(table_spec, slot, sim_time)

    def dispatch_demo_5_robots(self, sim_time: float) -> str:
        """Dispatch all 5 robots simultaneously to 5 distinct zones (VIP 1, VIP 2, Patio P1, B5, B9)."""
        dispatched = 0
        for i, a in enumerate(self.agents):
            if a.mode != "AUTO":
                a.set_mode("AUTO", sim_time=sim_time)
            if a.robot.battery_pct <= cfg.BATTERY_LOW_WARN:
                a.send_to_charge(sim_time, reason="Pin yếu <= 20%")
                continue
            tbl_lbl = cfg.STAGE2_DEMO_TABLES[i % len(cfg.STAGE2_DEMO_TABLES)]
            tbl = self.env.get_table_by_label(tbl_lbl)
            slot = self.get_pickup_slot(i)
            ok, _ = a.assign_table_delivery(tbl, slot, sim_time)
            if ok:
                dispatched += 1
        return f"Đã điều phối đồng thời {dispatched}/{len(self.agents)} robot phục vụ!"

    # ------------------------------------------------------------------
    # Multi-Robot Priority Yield & Anti-Deadlock Coordinator (V2V Only)
    # ------------------------------------------------------------------
    def _compute_priority_overrides(self, dt: float) -> Tuple[Dict[int, Optional[float]], Dict[int, bool]]:
        """
        Compute courteous V2V speed caps (`v_max_override`) and anti-deadlock escape triggers
        exclusively between robots (zero pedestrian access):
          1. Stationary P0 peers (CHARGING / IDLE / LOADING / SERVING): NEVER hard-freeze (v=0)!
             Apply gentle caution speed (0.55 m/s within 1.05 m) so arriving robots dock smoothly
             into adjacent 1.20 m Charging Bays S1-S5 & Kitchen slots via LiDAR DWA.
          2. Moving peers: Higher `(priority, -robot_id)` keeps right-of-way; lower-priority
             converging robot yields and replans after 1.5 s.
          3. Mutual-Stall Anti-Starvation Escape: If BOTH converging peers are stalled >= 1.35 s
             (e.g. doorway deadlock in VIP 1/2 or Patio Archway), temporarily flip right-of-way
             for 2.6 s + force local-costmap replan so the blocking robot clears the choke point!
        """
        v_caps: Dict[int, Optional[float]] = {i: None for i in range(len(self.agents))}
        force_replans: Dict[int, bool] = {i: False for i in range(len(self.agents))}
        yielding_flags: Dict[int, str] = {i: "" for i in range(len(self.agents))}

        n = len(self.agents)
        # 1. Update per-robot progress/stall timers & scoped escape timers
        for a in self.agents:
            a.escape_timer_s = max(0.0, a.escape_timer_s - dt)
            if a.escape_timer_s <= 0.0:
                a.escape_peer_id = None
            if not a.is_moving_mission():
                a.stuck_anchor_xy = None
                a.stuck_s = 0.0
                continue
            if a.stuck_anchor_xy is None:
                a.stuck_anchor_xy = a.robot.position
                a.stuck_s = 0.0
            elif math.hypot(a.robot.x - a.stuck_anchor_xy[0], a.robot.y - a.stuck_anchor_xy[1]) >= 0.14:
                a.stuck_anchor_xy = a.robot.position
                a.stuck_s = 0.0
            else:
                a.stuck_s += dt

        # 2. Pairwise V2V right-of-way evaluation
        for i in range(n):
            ai = self.agents[i]
            if not ai.is_moving_mission():
                continue
            pi = ai.get_priority()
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
                # Never hard-freeze next to docked/idle robots (lets S1-S5 & Kitchen dock smoothly!).
                # If a MANUAL robot directly blocks our swept lane within 1.55 m, trigger fast replan around!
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

                # Case B: Moving peer — scoped mutual-stall escape (never overrides innocent higher-priority robots!)
                pj = aj.get_priority()
                if ai.escape_timer_s > 0.0 and ai.escape_peer_id == aj.robot_id:
                    continue  # ai temporarily holds scoped escape right-of-way over THIS knotted peer only!
                elif aj.escape_timer_s > 0.0 and aj.escape_peer_id == ai.robot_id:
                    peer_has_row = True
                else:
                    peer_has_row = (pj > pi) or (pj == pi and aj.robot_id < ai.robot_id)

                if not peer_has_row:
                    continue

                cj, sj = math.cos(aj.robot.theta), math.sin(aj.robot.theta)
                head_on = (ci * cj + si * sj) < -0.50
                lat_in_peer = abs(-dx * sj + dy * cj)

                # Mutual-stall anti-starvation escape:
                # Faster doorway escape (1.05 s) when head-on in tight choke point, else 1.60 s!
                # Scoped strictly to (ai, aj) so innocent third robots (e.g. P3/P4 carrying food) are NEVER frozen!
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
                # Skip yield when safely offset in a parallel lane (and for head-on, require BOTH lanes clear!)
                if (lat >= 0.88 and lat_in_peer >= 0.88) or (not head_on and lat >= 0.88):
                    continue
                ang_i_to_j = abs(normalize_angle(math.atan2(dy, dx) - ai.robot.theta))
                if ang_i_to_j > math.radians(70.0):
                    continue

                vix = ai.robot.v * ci
                viy = ai.robot.v * si
                vjx = aj.robot.v * cj
                vjy = aj.robot.v * sj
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
            if yielding_flags[i]:
                a.yield_timer_s += dt
                if a.yield_timer_s >= cfg.MULTI_ROBOT_DEADLOCK_REPLAN_S:
                    force_replans[i] = True
                    a.yield_timer_s = 0.0
            else:
                a.yield_timer_s = max(0.0, a.yield_timer_s - 0.5 * dt)

        return v_caps, force_replans

    # ------------------------------------------------------------------
    # Main Simulation Tick (Fixed DT = 0.05 s)
    # ------------------------------------------------------------------
    def step(
        self,
        dt: float,
        sim_time: float,
        manual_cmd: Tuple[float, float] = (0.0, 0.0),
    ) -> Optional[str]:
        """Advance humans, 5-robot LiDAR scans, priority DWA/Manual controls & audits."""
        # 1. Step humans with ALL 5 robot circles (humans yield/stop if robot can't avoid!)
        self.env.step_pedestrians(dt, robot_circles=self.get_robot_circles())

        # 2. Scan LiDAR for all 5 robots (other robots visible strictly through LiDAR!)
        self.refresh_all_lidars()

        # 3. Compute V2V inter-robot priority yield overrides
        v_caps, force_replans = self._compute_priority_overrides(dt)

        latest_msg: Optional[str] = None
        alerts: List[str] = []

        # 4. Step each robot agent
        for i, a in enumerate(self.agents):
            # Battery monitoring in AUTO mode
            batt_msg = a.check_and_trigger_auto_charge(sim_time)
            if batt_msg:
                latest_msg = batt_msg
            if a.robot.battery_pct <= cfg.BATTERY_LOW_WARN and a.state != "CHARGING":
                alerts.append(f"{a.name}: {a.robot.battery_pct:.0f}% -> {a.home_dock_label}")

            if a.mode == "MANUAL":
                # Manual keyboard driving strictly obeys differential drive kinematics & 1-step V_d!
                # Pre-test candidate pose BEFORE step(dt) so walls never corrupt trail or over-drain battery.
                v_des, w_des = manual_cmd if i == self.selected_idx else (0.0, 0.0)
                prev_vl, prev_vr, prev_v, prev_w = a.robot.v_l, a.robot.v_r, a.robot.v, a.robot.omega
                a.robot.set_velocity_vw(v_des, w_des, dt=dt)
                cand_x = a.robot.x + a.robot.v * math.cos(a.robot.theta) * dt
                cand_y = a.robot.y + a.robot.v * math.sin(a.robot.theta) * dt

                col_static, _ = self.env.check_robot_collision(cand_x, cand_y, a.robot.radius, include_pedestrians=False)
                col_peer = any(
                    math.hypot(cand_x - p.robot.x, cand_y - p.robot.y) < (a.robot.radius + p.robot.radius - 0.01)
                    for j, p in enumerate(self.agents) if j != i
                )
                if col_static or col_peer:
                    # Restore pre-tick velocity then apply exact 1-step V_d brake toward (0, 0) without penetrating!
                    a.robot.v_l, a.robot.v_r, a.robot.v, a.robot.omega = prev_vl, prev_vr, prev_v, prev_w
                    a.robot.set_velocity_vw(0.0, 0.0, dt=dt)
                    a.robot._update_battery(dt)
                    dx, dy = 0.0, 0.0
                    a.manual_contact_warn = True
                    a.navigator.last_status = f"MANUAL ({a.name}: Chạm vật cản!)"
                else:
                    dx, dy, _ = a.robot.step(dt)
                    a.manual_contact_warn = False
                    a.navigator.last_status = f"MANUAL ({a.name}: WASD/Mũi tên)"

                col_any, _ = self.env.check_robot_collision(a.robot.x, a.robot.y, a.robot.radius)
                a.logger.record_step(
                    sim_time=sim_time, dt=dt, dx=dx, dy=dy,
                    v=a.robot.v, omega=a.robot.omega,
                    min_lidar_range=a.last_scan.min_range if a.last_scan else cfg.LIDAR_MAX_RANGE,
                    collided_truth=col_any or col_static or col_peer,
                    replanned=False,
                )
                continue

            # AUTO mode dwell states (LOADING / SERVING / CHARGING)
            if a.state in ("LOADING", "SERVING", "CHARGING"):
                was_charging = (a.state == "CHARGING")
                ret_xy = self._pick_return_target(a)
                ev = a.step_dwell_timers(dt, sim_time, ret_xy)
                if ev:
                    latest_msg = ev
                dx, dy = 0.0, 0.0
                if not was_charging:
                    a.robot.set_velocity_vw(0.0, 0.0, dt=dt)
                    dx, dy, _ = a.robot.step(dt)
                a.logger.record_step(
                    sim_time=sim_time, dt=dt, dx=dx, dy=dy,
                    v=a.robot.v, omega=a.robot.omega,
                    min_lidar_range=a.last_scan.min_range if a.last_scan else cfg.LIDAR_MAX_RANGE,
                    collided_truth=False,
                    replanned=False,
                )
                continue

            # AUTO active navigation states
            scan = a.last_scan
            hits = scan.hit_points_world if scan is not None else np.empty((0, 2), dtype=np.float64)
            nav_info = a.navigator.compute_control(
                pose=a.robot.pose,
                vel=(a.robot.v, a.robot.omega),
                lidar_hits_world=hits,
                sim_time=sim_time,
                v_max_override=v_caps[i],
                force_replan=force_replans[i],
            )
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
        for a in self.agents:
            a.reset()
        self.env.reset_people(robot_positions=self.get_robot_positions())
        self.refresh_all_lidars(force_map_update=True)
