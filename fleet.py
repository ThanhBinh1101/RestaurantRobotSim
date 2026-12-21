"""
fleet.py — Quản lý đội robot (1..8 robot, thêm/bớt khi đang chạy).

  - Mỗi robot chỉ "thấy" tường, bàn ghế, người và robot khác qua LiDAR của chính nó
    (`Lidar2D.scan(..., dynamic_circles=...)`); planner không bao giờ nhận toạ độ người.
  - Các robot cùng cập nhật một bản đồ chiếm dụng (occupancy grid, log-odds) từ LiDAR.
  - Khi hai robot gặp nhau, robot ưu tiên thấp nhường đường:
      Pin nguy cấp (5) > Mang món VIP / Lái tay (4) > Mang món (3)
      > Tới bếp / về sạc (2) > Quay về (1) > Đứng chờ (0)
    hoà thì robot số nhỏ hơn được đi trước; nhường quá lâu thì tự lập lại đường.
"""

from typing import Dict, List, Optional, Tuple
import math
import numpy as np

import config as cfg
from costmap import GlobalCostmap, LidarOccupancyGrid
from environment import RestaurantEnvironment
from kinematics import normalize_angle
from lidar import LidarScan
from localization import LikelihoodField, MCLLocalizer
from robot_agent import RobotAgent


class FleetManager:
    """Điều phối nhiều robot, bản đồ LiDAR chung và luật nhường đường."""

    def __init__(
        self,
        env: RestaurantEnvironment,
        global_costmap: GlobalCostmap,
        num_robots: int = cfg.FLEET_INITIAL_ROBOTS,
        algorithm: str = "A*",
        robot_kind: str = cfg.ROBOT_KIND,
    ) -> None:
        self.env = env
        self.global_costmap = global_costmap
        self.occ_grid = LidarOccupancyGrid()
        self.algorithm = "A*" if algorithm.upper() == "A*" else "Dijkstra"
        self.robot_kind = "DIFF" if robot_kind == "DIFF" else "OMNI"

        self.agents: List[RobotAgent] = []
        count = max(cfg.FLEET_MIN_ROBOTS, min(int(num_robots), cfg.FLEET_MAX_ROBOTS))
        for bay_idx in range(count):
            self.agents.append(self._make_agent(bay_idx))

        self.selected_idx: int = 0
        self.robot_robot_collision_count: int = 0
        self.active_alerts: List[str] = []
        self.last_event_message: str = ""
        self._map_tick_counter: int = 0

        # Perform initial LiDAR sweep for all robots (force full map update)
        self.refresh_all_lidars(force_map_update=True)

    def _make_agent(self, bay_idx: int) -> RobotAgent:
        agent = RobotAgent(
            robot_id=bay_idx + 1,
            bay_idx=bay_idx,
            color_rgb=cfg.ROBOT_FLEET_COLORS[bay_idx % len(cfg.ROBOT_FLEET_COLORS)],
            global_costmap=self.global_costmap,
            algorithm=self.algorithm,
            lidar_seed=cfg.DEFAULT_LIDAR_SEED + bay_idx * 17,
            robot_kind=self.robot_kind,
        )
        if cfg.LOCALIZATION_ENABLED:
            agent.localizer = MCLLocalizer(
                LikelihoodField.for_aabbs(self.env.static_aabbs),
                agent.lidar._rel_angles,
                agent.robot.pose,
                seed=cfg.DEFAULT_LIDAR_SEED + 1000 + bay_idx * 31,
            )
        return agent

    @staticmethod
    def _scan_in_estimated_frame(scan: LidarScan, pose: Tuple[float, float, float], rel_angles: np.ndarray) -> LidarScan:
        """LiDAR chỉ đo khoảng cách trong hệ robot; đổi sang hệ bản đồ bằng tư thế ƯỚC LƯỢNG."""
        x, y, th = pose
        ang = (th + rel_angles + math.pi) % (2.0 * math.pi) - math.pi
        ends = np.column_stack((x + scan.ranges * np.cos(ang), y + scan.ranges * np.sin(ang)))
        return LidarScan(
            origin=(float(x), float(y)), theta=float(th), angles_world=ang, ranges=scan.ranges,
            hit_mask=scan.hit_mask, hit_points_world=ends[scan.hit_mask], ray_endpoints=ends,
            min_range=scan.min_range,
        )

    # ------------------------------------------------------------------
    # Thêm / bớt robot khi đang chạy
    # ------------------------------------------------------------------
    def add_robot(self) -> Tuple[Optional[RobotAgent], str]:
        """Thêm một robot vào ô đỗ còn trống ở khu tập kết cạnh bếp."""
        if len(self.agents) >= cfg.FLEET_MAX_ROBOTS:
            return None, f"Đã đủ tối đa {cfg.FLEET_MAX_ROBOTS} robot"
        used = {a.bay_idx for a in self.agents}
        for bay_idx in range(cfg.FLEET_MAX_ROBOTS):
            if bay_idx in used:
                continue
            bx, by = cfg.ROBOT_BAYS[bay_idx]
            blocked = any(
                math.hypot(a.robot.x - bx, a.robot.y - by) < a.robot.radius + cfg.ROBOT_RADIUS + 0.15
                for a in self.agents
            ) or any(
                math.hypot(p.x - bx, p.y - by) < p.radius + cfg.ROBOT_RADIUS + 0.10
                for p in self.env.pedestrians if p.state != "SEATED"
            )
            if blocked:
                continue
            agent = self._make_agent(bay_idx)
            self.agents.append(agent)
            self.agents.sort(key=lambda a: a.robot_id)
            self.selected_idx = self.agents.index(agent)
            self.refresh_all_lidars(force_map_update=True)
            return agent, f"Thêm {agent.name} tại ô {agent.home_label} (tổng {len(self.agents)} robot)"
        return None, "Các ô đỗ trống đang bị chắn, thử lại sau"

    def remove_robot(self, idx: Optional[int] = None) -> Tuple[Optional[RobotAgent], str]:
        """Bớt robot đang chọn. Bàn nó đang phục vụ sẽ được trả về hàng chờ."""
        if len(self.agents) <= cfg.FLEET_MIN_ROBOTS:
            return None, f"Phải còn ít nhất {cfg.FLEET_MIN_ROBOTS} robot"
        i = self.selected_idx if idx is None else idx
        if not 0 <= i < len(self.agents):
            return None, "Chưa chọn robot"
        agent = self.agents.pop(i)
        self.selected_idx = min(i, len(self.agents) - 1)
        return agent, f"Bớt {agent.name} (còn {len(self.agents)} robot)"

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
            a.navigator.set_algorithm(self.algorithm, current_pose=a.est_pose, sim_time=sim_time)
            if a.navigator.current_plan and a.navigator.current_plan.success:
                a.logger.start_mission(
                    a.navigator.algorithm,
                    sim_time,
                    a.navigator.current_plan.nodes_expanded,
                    a.navigator.current_plan.planning_time_ms,
                )
        return self.algorithm

    def toggle_robot_kind(self) -> str:
        """Đổi cả đội giữa omni 3 bánh và vi sai 2 bánh (giữ nguyên vị trí và việc đang làm)."""
        self.robot_kind = "DIFF" if self.robot_kind == "OMNI" else "OMNI"
        for a in self.agents:
            a.set_robot_kind(self.robot_kind)
        return self.robot_kind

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
            # Mô phỏng vật lý: tia LiDAR bắn từ vị trí THẬT của robot
            scan = a.lidar.scan(a.robot.x, a.robot.y, a.robot.theta, self.env.static_aabbs, dyn)
            if a.localizer is not None:
                a.localizer.step(a.robot.pose, scan.ranges, a.lidar.max_range)
                scan = self._scan_in_estimated_frame(scan, a.localizer.pose, a.lidar._rel_angles)
            a.last_scan = scan
            if do_map:
                ox, oy = scan.origin
                self.occ_grid.update(ox, oy, scan.ray_endpoints, scan.hit_mask)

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
                ci, si = math.cos(ai.robot.heading), math.sin(ai.robot.heading)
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

                cj, sj = math.cos(aj.robot.heading), math.sin(aj.robot.heading)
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
                ang_i_to_j = abs(normalize_angle(math.atan2(dy, dx) - ai.robot.heading))
                if ang_i_to_j > math.radians(70.0):
                    continue

                vix, viy = ai.robot.vel_world
                vjx, vjy = aj.robot.vel_world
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
        manual_cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0),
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
                alerts.append(f"{a.name}: pin {a.robot.battery_pct:.0f}%")

            if a.mode == "MANUAL":
                # Manual keyboard driving strictly obeys differential drive kinematics & 1-step V_d!
                # Pre-test candidate pose BEFORE step(dt) so walls never corrupt trail or over-drain battery.
                fwd_des, left_des, w_des = manual_cmd if i == self.selected_idx else (0.0, 0.0, 0.0)
                prev_state = a.robot.save_velocity_state()
                a.robot.set_velocity_body(fwd_des, left_des, w_des, dt=dt)
                vwx, vwy = a.robot.vel_world
                cand_x = a.robot.x + vwx * dt
                cand_y = a.robot.y + vwy * dt

                col_static, _ = self.env.check_robot_collision(cand_x, cand_y, a.robot.radius, include_pedestrians=False)
                col_peer = any(
                    math.hypot(cand_x - p.robot.x, cand_y - p.robot.y) < (a.robot.radius + p.robot.radius - 0.01)
                    for j, p in enumerate(self.agents) if j != i
                )
                if col_static or col_peer:
                    # Restore pre-tick velocity then apply exact 1-step V_d brake toward (0, 0) without penetrating!
                    a.robot.restore_velocity_state(prev_state)
                    a.robot.set_velocity_world(0.0, 0.0, 0.0, dt=dt)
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
                ev = a.step_dwell_timers(dt, sim_time)
                if ev:
                    latest_msg = ev
                a.robot.set_velocity_world(0.0, 0.0, 0.0, dt=dt)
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
                pose=a.est_pose,
                vel=a.robot.vel3,
                lidar_hits_world=hits,
                sim_time=sim_time,
                v_max_override=v_caps[i],
                force_replan=force_replans[i],
            )
            a.robot.set_velocity_world(nav_info.vx_cmd, nav_info.vy_cmd, nav_info.omega_cmd, dt=dt)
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
        self.selected_idx = 0
        self.env.reset_people(robot_positions=self.get_robot_positions())
        self.refresh_all_lidars(force_map_update=True)
