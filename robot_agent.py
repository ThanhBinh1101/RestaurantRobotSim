"""
robot_agent.py — Individual Serving Robot Agent (Stage 2: Multi-Robot Fleet).

Encapsulates one autonomous/manual differential-drive robot (`R1`..`R5`) with:
  - Dedicated 2D Differential Drive kinematics + battery model (`DifferentialRobot`)
  - Dedicated 360-deg LiDAR sensor (`Lidar2D`)
  - Dedicated Global-Local Navigator (`GlobalLocalNavigator`: A*/Dijkstra + DWA + Re-plan)
  - Dedicated telemetry logger (`SimulationLogger`)
  - Mode switching: AUTO (Kitchen <-> Table round-trip + auto-charge) vs MANUAL (keyboard)
  - Low-battery warning (<= 20%) & automatic return to dedicated Charging Dock (S1..S5)
  - Dynamic priority level for multi-robot narrow-aisle conflict resolution
"""

from typing import Dict, List, Optional, Tuple, Union
import math

import config as cfg
from costmap import GlobalCostmap
from kinematics import DifferentialRobot, OmniRobot
from lidar import Lidar2D, LidarScan
from logger import SimulationLogger
from planners import GlobalLocalNavigator, GlobalPlanResult


class RobotAgent:
    """Single serving robot entity inside the 5-robot restaurant fleet."""

    def __init__(
        self,
        robot_id: int,
        start_pose: Tuple[float, float, float],
        home_dock_idx: int,
        home_dock_xy: Tuple[float, float],
        color_rgb: Tuple[int, int, int],
        global_costmap: GlobalCostmap,
        algorithm: str = "A*",
        lidar_seed: int = cfg.DEFAULT_LIDAR_SEED,
        smart_battery: bool = False,
        robot_type: str = cfg.ROBOT_TYPE_DIFF,
    ) -> None:
        self.robot_id = int(robot_id)
        self.name = f"R{self.robot_id}"
        self.start_pose = start_pose
        self.home_dock_idx = int(home_dock_idx)
        self.home_dock_label = f"S{self.home_dock_idx + 1}"
        self.home_dock_xy = (float(home_dock_xy[0]), float(home_dock_xy[1]))
        self.active_dock_label: str = self.home_dock_label
        self.active_dock_xy: Tuple[float, float] = self.home_dock_xy
        self.smart_battery: bool = bool(smart_battery)
        self.color_rgb = color_rgb
        self.robot_type: str = (
            cfg.ROBOT_TYPE_OMNI if str(robot_type).upper() == cfg.ROBOT_TYPE_OMNI else cfg.ROBOT_TYPE_DIFF
        )

        self.robot: Union[DifferentialRobot, OmniRobot] = (
            OmniRobot(*start_pose) if self.robot_type == cfg.ROBOT_TYPE_OMNI else DifferentialRobot(*start_pose)
        )
        self.lidar = Lidar2D(seed=lidar_seed)
        self.navigator = GlobalLocalNavigator(global_costmap, algorithm=algorithm)
        self.navigator.set_kinematics_mode(self.robot_type)
        self.logger = SimulationLogger()
        self.last_scan: Optional[LidarScan] = None

        self.mode: str = "AUTO"           # "AUTO" | "MANUAL"
        self.state: str = "IDLE"          # IDLE | TO_PICKUP | LOADING | DELIVERING | SERVING | RETURNING | GOING_TO_CHARGE | CHARGING | NAVIGATING | MANUAL
        self.target_table_label: Optional[str] = None
        self.target_table_xy: Optional[Tuple[float, float]] = None
        self.target_is_vip: bool = False
        self.active_order_id: Optional[int] = None
        self.active_order_ids: List[int] = []            # Primary stop order IDs (1 or batched same-table!)
        self.carrying_dish_code: Optional[str] = None
        self.secondary_stop: Optional[Dict[str, object]] = None  # Package 2 Multi-Tray 2nd nearby table stop!
        self.secondary_dish_code: Optional[str] = None
        self.last_completed_order_ids: List[int] = []
        self.last_completed_table_label: Optional[str] = None
        self.high_load_mode: bool = False

        self.state_timer_s: float = 0.0
        self.deliveries_completed: int = 0
        self.low_battery_warned: bool = False
        self.yield_timer_s: float = 0.0
        self.stuck_anchor_xy: Optional[Tuple[float, float]] = None
        self.stuck_s: float = 0.0
        self.watchdog_anchor_xy: Optional[Tuple[float, float]] = None
        self.watchdog_stuck_s: float = 0.0
        self.escape_timer_s: float = 0.0
        self.escape_peer_id: Optional[int] = None
        self.escape_all_peers: bool = False
        self.backoff_timer_s: float = 0.0
        self.pickup_queue_rank: int = -1       # 0 = at PICKUP counter (authorized to load!); >=1 = ordered wait slot
        self.pickup_waiting_in_queue: bool = False
        self.last_yield_reason: str = ""
        self.last_alert: str = ""
        self.manual_contact_warn: bool = False

    # ------------------------------------------------------------------
    # Priority & State Inspection
    # ------------------------------------------------------------------
    @property
    def low_warn_pct(self) -> float:
        return cfg.SMART_BATTERY_LOW_WARN if self.smart_battery else cfg.BATTERY_LOW_WARN

    @property
    def crit_pct(self) -> float:
        if not self.smart_battery:
            return cfg.BATTERY_CRITICAL
        # Distance-aware dynamic critical floor: farther from charging bay -> abort & return earlier!
        d_dock = math.hypot(self.robot.x - self.active_dock_xy[0], self.robot.y - self.active_dock_xy[1])
        return min(34.0, max(cfg.SMART_BATTERY_CRITICAL, d_dock * cfg.SMART_BATTERY_EST_PCT_PER_M + 14.0))

    @property
    def peak_resume_pct(self) -> float:
        if self.smart_battery:
            return cfg.SMART_BATTERY_HIGHLOAD_RESUME_PCT if self.high_load_mode else cfg.SMART_BATTERY_PEAK_RESUME_PCT
        return cfg.BATTERY_PEAK_RESUME_LEVEL

    def set_robot_type(self, new_type: str) -> str:
        """Hot-swap robot kinematics (DIFF 2-wheel <-> OMNI 3-wheel) preserving pose, battery & active mission!"""
        target_t = cfg.ROBOT_TYPE_OMNI if str(new_type).upper() == cfg.ROBOT_TYPE_OMNI else cfg.ROBOT_TYPE_DIFF
        if target_t == self.robot_type:
            return self.robot_type
        old = self.robot
        new_r: Union[DifferentialRobot, OmniRobot] = (
            OmniRobot(old.x, old.y, old.theta)
            if target_t == cfg.ROBOT_TYPE_OMNI
            else DifferentialRobot(old.x, old.y, old.theta)
        )
        new_r.battery_pct = float(old.battery_pct)
        new_r.total_battery_consumed_pct = float(old.total_battery_consumed_pct)
        new_r.carrying_food = bool(old.carrying_food)
        new_r.is_charging = bool(old.is_charging)
        new_r.trail = list(old.trail)
        new_r.odom_x = float(old.odom_x)
        new_r.odom_y = float(old.odom_y)
        new_r.odom_theta = float(old.odom_theta)
        new_r.odom_trail = list(old.odom_trail)
        # Preserve smooth current motion across live DIFF <-> OMNI hot-swap (zero mid-flight jerk!)
        if target_t == cfg.ROBOT_TYPE_OMNI:
            new_r.set_velocity_omni(old.vx_r, old.vy_r, old.omega)
        else:
            new_r.set_velocity_vw(old.vx_r, old.omega)
        self.robot = new_r
        self.robot_type = target_t
        self.navigator.set_kinematics_mode(target_t)
        return self.robot_type

    def get_all_bound_order_ids(self) -> List[int]:
        """Return every order_id currently assigned to this robot (primary + optional 2nd tray stop)."""
        ids: List[int] = []
        if self.active_order_ids:
            ids.extend(self.active_order_ids)
        elif self.active_order_id is not None:
            ids.append(self.active_order_id)
        if self.secondary_stop is not None:
            ids.extend(int(oid) for oid in self.secondary_stop.get("order_ids", []))
        return ids

    def clear_all_orders(self) -> None:
        self.active_order_id = None
        self.active_order_ids = []
        self.carrying_dish_code = None
        self.secondary_stop = None
        self.secondary_dish_code = None

    def get_priority(self) -> int:
        """
        Multi-robot right-of-way priority:
          5: Emergency critical battery (<= 18% smart / <= 10% std) heading to charger
          4: Carrying hot VIP dish, Manual human-driven robot, OR Smart low-battery GOING_TO_CHARGE!
          3: Carrying regular / patio dish
          2: Heading to Kitchen Pickup (or standard <=20% charge)
          1: Returning empty / direct point navigation
          0: Idle / Loading / Serving / Charging
        """
        if self.mode == "MANUAL":
            return cfg.PRIORITY_MANUAL_ROBOT
        if self.state == "GOING_TO_CHARGE":
            if self.robot.battery_pct <= self.crit_pct:
                return cfg.PRIORITY_EMERGENCY_BATTERY
            return cfg.PRIORITY_CARRYING_VIP if self.smart_battery else cfg.PRIORITY_TO_PICKUP
        if self.robot.carrying_food or self.state == "DELIVERING":
            return cfg.PRIORITY_CARRYING_VIP if self.target_is_vip else cfg.PRIORITY_CARRYING_REGULAR
        if self.state == "TO_PICKUP":
            return cfg.PRIORITY_TO_PICKUP
        if self.state in ("RETURNING", "NAVIGATING"):
            return cfg.PRIORITY_RETURNING_EMPTY
        return cfg.PRIORITY_IDLE_OR_CHARGING

    def is_moving_mission(self) -> bool:
        if self.mode != "AUTO":
            return False
        if self.state == "TO_PICKUP" and self.pickup_waiting_in_queue:
            return False
        return self.state in (
            "TO_PICKUP", "DELIVERING", "RETURNING", "GOING_TO_CHARGE", "NAVIGATING"
        )

    def is_available_for_dispatch(self, allow_peak_charging: bool = False) -> bool:
        if self.mode != "AUTO" or self.robot.carrying_food:
            return False
        min_disp = cfg.SMART_BATTERY_MIN_DISPATCH_PCT if self.smart_battery else cfg.BATTERY_LOW_WARN
        if self.state in ("IDLE", "RETURNING") and self.robot.battery_pct > min_disp:
            return True
        if allow_peak_charging and self.state == "CHARGING" and self.robot.battery_pct >= self.peak_resume_pct:
            return True
        return False

    # ------------------------------------------------------------------
    # Mode Switching & Mission Commands
    # ------------------------------------------------------------------
    def set_mode(
        self,
        mode: str,
        sim_time: float = 0.0,
        return_home_xy: Optional[Tuple[float, float]] = None,
        emergency_dock_override: Optional[Tuple[str, Tuple[float, float]]] = None,
    ) -> None:
        new_mode = "MANUAL" if mode.upper() == "MANUAL" else "AUTO"
        if new_mode == self.mode:
            return
        self.mode = new_mode
        # Clear ALL transient navigation, anti-deadlock & queue timers on mode switch
        self.yield_timer_s = 0.0
        self.stuck_anchor_xy = None
        self.stuck_s = 0.0
        self.watchdog_anchor_xy = None
        self.watchdog_stuck_s = 0.0
        self.escape_timer_s = 0.0
        self.escape_peer_id = None
        self.escape_all_peers = False
        self.backoff_timer_s = 0.0
        self.pickup_queue_rank = -1
        self.pickup_waiting_in_queue = False
        self.last_yield_reason = ""
        self.manual_contact_warn = False
        self.navigator.dwa.reset_state()
        self.navigator.local_costmap.reset()

        # Preserve smooth 1-step V_d deceleration across AUTO <-> MANUAL (zero instantaneous acceleration spikes!)
        if new_mode == "MANUAL":
            self.robot.is_charging = False
            self.navigator.clear_goal()
            self.state = "MANUAL"
            hint = "WASD dịch + QE xoay" if self.robot_type == cfg.ROBOT_TYPE_OMNI else "WASD/Mũi tên"
            self.navigator.last_status = f"MANUAL ({self.name}: {hint})"
        else:
            # Resume AUTO cleanly: reset mission flags, check dock/battery, or return cleanly from aisle!
            self.state = "IDLE"
            self.target_table_label = None
            self.target_table_xy = None
            self.target_is_vip = False
            self.robot.carrying_food = False
            self.carrying_dish_code = None
            self.secondary_stop = None
            self.secondary_dish_code = None
            self.navigator.clear_goal()
            self.navigator.last_status = "Sẵn sàng (AUTO)"

            # 1. If already parked on home Charging Dock with <90% battery -> immediately resume CHARGING!
            if (
                math.hypot(self.robot.x - self.home_dock_xy[0], self.robot.y - self.home_dock_xy[1])
                <= cfg.DOCK_ARRIVAL_DIST
                and self.robot.battery_pct < cfg.BATTERY_RESUME_LEVEL
            ):
                self.active_dock_label = self.home_dock_label
                self.active_dock_xy = self.home_dock_xy
                self.state = "CHARGING"
                self.robot.is_charging = True
                self.navigator.last_status = f"Đang sạc tại {self.active_dock_label}"
                return

            # 2. If battery low/critical -> immediately head to charging dock!
            self.check_and_trigger_auto_charge(sim_time, emergency_dock_override=emergency_dock_override)
            if self.state in ("GOING_TO_CHARGE", "CHARGING"):
                return

            # 3. If interactive UI return target provided and robot was driven into the dining hall,
            #    plan a smooth RETURNING trip right away (still immediately dispatchable for orders!).
            if return_home_xy is not None:
                d_ret = math.hypot(self.robot.x - return_home_xy[0], self.robot.y - return_home_xy[1])
                d_pk = math.hypot(self.robot.x - cfg.KITCHEN_PICKUP_POINT[0], self.robot.y - cfg.KITCHEN_PICKUP_POINT[1])
                if d_ret > 0.85 and d_pk > 0.75:
                    res = self._plan_to(return_home_xy, sim_time)
                    if res.success:
                        self.state = "RETURNING"
                        self.navigator.last_status = "AUTO: Tự quay về Bếp/Trạm"

    def toggle_mode(
        self,
        sim_time: float = 0.0,
        return_home_xy: Optional[Tuple[float, float]] = None,
        emergency_dock_override: Optional[Tuple[str, Tuple[float, float]]] = None,
    ) -> str:
        self.set_mode(
            "MANUAL" if self.mode == "AUTO" else "AUTO",
            sim_time=sim_time,
            return_home_xy=return_home_xy,
            emergency_dock_override=emergency_dock_override,
        )
        return self.mode

    def _plan_to(
        self,
        goal_xy: Tuple[float, float],
        sim_time: float,
        use_local_costmap: bool = False,
    ) -> GlobalPlanResult:
        res = self.navigator.set_goal(
            self.robot.position,
            goal_xy,
            sim_time=sim_time,
            use_local_costmap=use_local_costmap,
        )
        if res.success:
            self.logger.start_mission(
                self.navigator.algorithm,
                sim_time,
                res.nodes_expanded,
                res.planning_time_ms,
            )
        return res

    def assign_table_delivery(
        self,
        table_spec: cfg.TableSpec,
        pickup_xy: Tuple[float, float],
        sim_time: float,
        allow_peak_resume: bool = False,
        queue_rank: int = 0,
    ) -> Tuple[bool, str]:
        """Assign an AUTO round-trip mission: Ordered Kitchen PICKUP -> Table -> Return."""
        if self.mode != "AUTO":
            return False, f"{self.name} đang ở chế độ MANUAL!"
        min_charge = self.peak_resume_pct if allow_peak_resume else cfg.BATTERY_RESUME_LEVEL
        if self.state == "CHARGING" and self.robot.battery_pct < min_charge:
            return False, f"{self.name} đang sạc ({self.robot.battery_pct:.0f}% < {int(min_charge)}%)!"
        if self.robot.battery_pct <= self.low_warn_pct:
            self.send_to_charge(sim_time, reason=f"Pin yếu <= {int(self.low_warn_pct)}%")
            return False, f"{self.name} pin yếu ({self.robot.battery_pct:.0f}%) -> đang về sạc {self.active_dock_label}!"

        # Strict Counter Rule: ONLY a robot at Queue Rank 0 AND physically at KITCHEN_PICKUP_POINT may LOAD food!
        at_exact_pickup = (
            queue_rank == 0
            and math.hypot(self.robot.x - cfg.KITCHEN_PICKUP_POINT[0], self.robot.y - cfg.KITCHEN_PICKUP_POINT[1])
            <= cfg.PICKUP_ARRIVAL_DIST
        )
        if at_exact_pickup:
            self.robot.is_charging = False
            self.robot.carrying_food = False
            self.target_table_label = table_spec.label
            self.target_table_xy = table_spec.service_point
            self.target_is_vip = bool(table_spec.is_vip)
            self.pickup_queue_rank = 0
            self.pickup_waiting_in_queue = False
            self.state = "LOADING"
            self.state_timer_s = cfg.KITCHEN_LOAD_TIME_S
            self.navigator.clear_goal()
            self.navigator.last_status = f"Nhận món tại PICKUP -> {table_spec.label}"
            return True, f"{self.name} nhận món tại quầy PICKUP -> {table_spec.label}"

        # Preview plan first so an unreachable Kitchen path never corrupts current mission state
        preview = self.navigator.preview_plan(self.robot.position, pickup_xy)
        if not preview.success:
            return False, f"{self.name}: Không tìm thấy đường về Bếp"

        self.robot.is_charging = False
        self.robot.carrying_food = False
        res = self._plan_to(pickup_xy, sim_time)
        if res.success:
            self.target_table_label = table_spec.label
            self.target_table_xy = table_spec.service_point
            self.target_is_vip = bool(table_spec.is_vip)
            self.pickup_queue_rank = int(queue_rank)
            self.pickup_waiting_in_queue = False
            self.state = "TO_PICKUP"
            if queue_rank == 0:
                self.navigator.last_status = f"Đến quầy PICKUP ({table_spec.label})"
            else:
                self.navigator.last_status = f"Xếp hàng PICKUP #{queue_rank + 1} ({table_spec.label})"
            return True, f"{self.name}: Bếp -> {table_spec.label}"
        return False, f"{self.name}: Không tìm thấy đường về Bếp"

    def send_to_point(self, goal_xy: Tuple[float, float], sim_time: float) -> Tuple[bool, str]:
        """Direct point-to-point navigation (open floor, Pass Counter, or Dock click)."""
        if self.mode != "AUTO":
            return False, f"{self.name} đang ở chế độ MANUAL!"
        if self.state == "CHARGING" and self.robot.battery_pct < cfg.BATTERY_RESUME_LEVEL:
            return False, f"{self.name} đang sạc ({self.robot.battery_pct:.0f}% < 90%)!"
        # Preview path first so an unreachable click (Kitchen / WC) NEVER kills an active mission!
        preview = self.navigator.preview_plan(self.robot.position, goal_xy)
        if not preview.success:
            return False, "No Global Path (Unreachable)"

        self.robot.is_charging = False
        self.robot.carrying_food = False
        self.carrying_dish_code = None
        self.secondary_stop = None
        self.secondary_dish_code = None
        res = self._plan_to(goal_xy, sim_time)
        if res.success:
            self.target_table_label = None
            self.target_table_xy = None
            self.target_is_vip = False
            self.state = "NAVIGATING"
            return True, f"{self.name} -> ({goal_xy[0]:.1f}, {goal_xy[1]:.1f})"
        return False, "No Global Path (Unreachable)"

    def send_to_charge(
        self,
        sim_time: float,
        reason: str = "",
        dock_override: Optional[Tuple[str, Tuple[float, float]]] = None,
    ) -> Tuple[bool, str]:
        """Send robot directly to its dedicated Charging Dock S1..S5 (or nearest free bay in emergency!)."""
        if self.mode != "AUTO":
            self.set_mode("AUTO", sim_time=sim_time)
        self.robot.carrying_food = False
        self.carrying_dish_code = None
        self.secondary_stop = None
        self.secondary_dish_code = None
        self.target_table_label = None
        self.target_table_xy = None
        self.target_is_vip = False
        self.pickup_queue_rank = -1
        self.pickup_waiting_in_queue = False

        if dock_override is not None:
            self.active_dock_label, self.active_dock_xy = dock_override[0], (
                float(dock_override[1][0]),
                float(dock_override[1][1]),
            )
        else:
            self.active_dock_label = self.home_dock_label
            self.active_dock_xy = self.home_dock_xy

        if math.hypot(self.robot.x - self.active_dock_xy[0], self.robot.y - self.active_dock_xy[1]) <= cfg.DOCK_ARRIVAL_DIST:
            self.state = "CHARGING"
            self.robot.is_charging = True
            self.navigator.clear_goal()
            self.navigator.last_status = f"Đang sạc tại {self.active_dock_label}"
            return True, f"{self.name} đang sạc tại {self.active_dock_label}"

        res = self._plan_to(self.active_dock_xy, sim_time)
        if res.success:
            self.state = "GOING_TO_CHARGE"
            self.robot.is_charging = False
            alert = f"CẢNH BÁO PIN YẾU: {self.name} ({self.robot.battery_pct:.0f}%) -> Về sạc {self.active_dock_label}!"
            if reason:
                self.last_alert = alert
            self.navigator.last_status = f"Về trạm sạc {self.active_dock_label}"
            return True, alert if reason else f"{self.name} -> Trạm sạc {self.active_dock_label}"
        return False, f"{self.name}: Không tìm thấy đường về {self.active_dock_label}"

    def check_and_trigger_auto_charge(
        self,
        sim_time: float,
        emergency_dock_override: Optional[Tuple[str, Tuple[float, float]]] = None,
    ) -> Optional[str]:
        """
        Monitor battery thresholds in AUTO mode:
          - <= low_warn_pct (28% smart / 20% std): emit warning ONCE; divert immediately if empty
            (finish active drop-off/serving first, then charge right away).
          - <= crit_pct (18% smart / 10% std): emergency immediate abort to nearest free charging dock with P5!
        """
        if self.mode != "AUTO":
            return None
        batt = self.robot.battery_pct
        if self.state == "CHARGING":
            return None
        if self.state == "GOING_TO_CHARGE":
            # If already heading to a deep bay and battery drops to emergency critical, divert to nearest free bay!
            if (
                self.smart_battery
                and batt <= self.crit_pct
                and emergency_dock_override is not None
                and emergency_dock_override[0] != self.active_dock_label
            ):
                d_cur = math.hypot(self.robot.x - self.active_dock_xy[0], self.robot.y - self.active_dock_xy[1])
                d_new = math.hypot(self.robot.x - emergency_dock_override[1][0], self.robot.y - emergency_dock_override[1][1])
                if d_new + 1.2 < d_cur:
                    _, msg = self.send_to_charge(sim_time, reason="Cứu pin khẩn -> trạm gần nhất", dock_override=emergency_dock_override)
                    return msg
            return None

        if batt <= self.crit_pct:
            self.low_battery_warned = True
            _, msg = self.send_to_charge(
                sim_time,
                reason=f"Pin nguy cấp <= {int(self.crit_pct)}%",
                dock_override=emergency_dock_override if self.smart_battery else None,
            )
            return msg

        if batt <= self.low_warn_pct:
            first_warn = not self.low_battery_warned
            if first_warn:
                self.low_battery_warned = True
                self.last_alert = f"CẢNH BÁO PIN YẾU: {self.name} ({batt:.0f}%) -> Về sạc {self.home_dock_label}!"
            # If not actively delivering or completing table serving dwell, divert to charger immediately!
            if not self.robot.carrying_food and self.state not in ("DELIVERING", "SERVING"):
                _, msg = self.send_to_charge(sim_time, reason=f"Pin yếu <= {int(self.low_warn_pct)}%")
                return msg
            return self.last_alert if first_warn else None
        return None

    def trigger_test_low_battery(self, sim_time: float) -> str:
        """Drop battery to 18% so the user can immediately verify low-battery warning & auto-recharge."""
        self.robot.battery_pct = min(self.robot.battery_pct, cfg.TEST_LOW_BATTERY_PCT)
        self.low_battery_warned = False
        if self.mode == "MANUAL":
            # Cleanly reset manual state (clears carrying_food, target_*, manual_contact_warn)
            self.set_mode("AUTO", sim_time=sim_time)
            if self.state in ("GOING_TO_CHARGE", "CHARGING"):
                return self.last_alert or f"{self.name} -> Về sạc {self.home_dock_label}"
        if self.state == "CHARGING":
            self.robot.is_charging = True
            self.last_alert = f"CẢNH BÁO PIN YẾU: {self.name} ({self.robot.battery_pct:.0f}%) đang sạc tại {self.home_dock_label}"
            return self.last_alert
        msg = self.check_and_trigger_auto_charge(sim_time)
        return msg or f"{self.name} pin {self.robot.battery_pct:.0f}%"

    def on_goal_reached(self, sim_time: float) -> Optional[str]:
        """Advance AUTO state machine when navigator reaches the current waypoint/goal."""
        self.logger.finish_mission(sim_time)

        if self.state == "TO_PICKUP":
            # STRICT COUNTER RULE: Only load food when Rank 0 AND physically standing at KITCHEN_PICKUP_POINT!
            dist_pickup = math.hypot(
                self.robot.x - cfg.KITCHEN_PICKUP_POINT[0],
                self.robot.y - cfg.KITCHEN_PICKUP_POINT[1],
            )
            if self.pickup_queue_rank == 0 and dist_pickup <= cfg.PICKUP_ARRIVAL_DIST + 0.12:
                self.state = "LOADING"
                self.state_timer_s = cfg.KITCHEN_LOAD_TIME_S
                self.pickup_waiting_in_queue = False
                self.navigator.last_status = f"Nhận món tại PICKUP ({self.target_table_label})"
            else:
                # Reached ordered queue slot #2, #3, #4... -> hold politely in line until turn advances!
                self.pickup_waiting_in_queue = True
                self.navigator.clear_goal()
                pos_num = max(1, self.pickup_queue_rank + 1)
                self.navigator.last_status = f"Xếp hàng lấy món (#{pos_num})"
            return None

        if self.state == "DELIVERING":
            self.state = "SERVING"
            self.state_timer_s = cfg.TABLE_SERVE_TIME_S
            served_tbl = self.target_table_label
            # Record completed stop orders for OrderDispatcher synchronization (supports 2-stop multi-tray!)
            if self.active_order_ids:
                self.last_completed_order_ids = list(self.active_order_ids)
            elif self.active_order_id is not None:
                self.last_completed_order_ids = [self.active_order_id]
            else:
                self.last_completed_order_ids = []
            self.last_completed_table_label = served_tbl
            self.active_order_ids = []
            self.active_order_id = None
            if self.secondary_stop is None:
                self.robot.carrying_food = False
                self.carrying_dish_code = None
            else:
                # Keep 2nd stop's dish visibly on tray while handing off Stop 1!
                self.robot.carrying_food = True
                self.carrying_dish_code = str(self.secondary_stop.get("dish_code", "M1"))
                self.secondary_dish_code = None
            self.deliveries_completed += 1
            self.navigator.last_status = f"Đã giao bàn {served_tbl}!"
            return f"{self.name} hoàn thành phục vụ {served_tbl}"

        if self.state == "RETURNING":
            post_thresh = cfg.SMART_BATTERY_POST_SERVE_CHARGE if self.smart_battery else cfg.BATTERY_LOW_WARN
            if self.robot.battery_pct <= post_thresh:
                _, msg = self.send_to_charge(sim_time, reason="Pin yếu sau khi giao")
                return msg
            # If returned to home dock, start charging when below BATTERY_RESUME_LEVEL (90%)
            if math.hypot(self.robot.x - self.home_dock_xy[0], self.robot.y - self.home_dock_xy[1]) <= cfg.DOCK_ARRIVAL_DIST:
                self.active_dock_label = self.home_dock_label
                self.active_dock_xy = self.home_dock_xy
                if self.robot.battery_pct < cfg.BATTERY_RESUME_LEVEL:
                    self.state = "CHARGING"
                    self.robot.is_charging = True
                    self.navigator.last_status = f"Đang sạc tại {self.active_dock_label}"
                else:
                    self.state = "IDLE"
                    self.robot.is_charging = False
                    self.navigator.last_status = f"Sẵn sàng ({self.active_dock_label})"
            else:
                self.state = "IDLE"
                self.navigator.last_status = "Sẵn sàng tại Bếp"
            return None

        if self.state == "GOING_TO_CHARGE":
            self.state = "CHARGING"
            self.robot.is_charging = True
            self.navigator.last_status = f"Đang sạc tại {self.active_dock_label}"
            return f"{self.name} đã vào trạm sạc {self.active_dock_label}"

        if self.state == "NAVIGATING":
            if math.hypot(self.robot.x - self.home_dock_xy[0], self.robot.y - self.home_dock_xy[1]) <= cfg.DOCK_ARRIVAL_DIST:
                if self.robot.battery_pct < cfg.BATTERY_RESUME_LEVEL:
                    self.state = "CHARGING"
                    self.robot.is_charging = True
                    self.navigator.last_status = f"Đang sạc tại {self.home_dock_label}"
                    return None
            self.state = "IDLE"
            self.navigator.last_status = "Goal Reached!"
            return None

        return None

    def step_dwell_timers(
        self,
        dt: float,
        sim_time: float,
        return_target_xy: Tuple[float, float],
    ) -> Optional[str]:
        """Advance LOADING, SERVING, and CHARGING state timers cleanly (strict 1-step V_d braking)."""
        if self.state == "LOADING":
            self.state_timer_s -= dt
            if self.state_timer_s <= 0.0:
                self.robot.carrying_food = True
                self.pickup_queue_rank = -1
                self.pickup_waiting_in_queue = False
                if self.target_table_xy is not None:
                    res = self._plan_to(self.target_table_xy, sim_time)
                    if res.success:
                        self.state = "DELIVERING"
                        self.navigator.last_status = f"Đang giao -> {self.target_table_label}"
                    else:
                        self.robot.carrying_food = False
                        self.state = "IDLE"
                else:
                    self.state = "IDLE"
            return None

        if self.state == "SERVING":
            self.state_timer_s -= dt
            if self.state_timer_s <= 0.0:
                # Package 2 Multi-Tray: if carrying a 2nd nearby table's order, head DIRECTLY to Stop 2!
                if self.secondary_stop is not None and self.robot.battery_pct > self.crit_pct:
                    nxt = self.secondary_stop
                    self.secondary_stop = None
                    self.secondary_dish_code = None
                    nxt_xy = nxt["table_xy"]
                    res2 = self._plan_to(nxt_xy, sim_time)
                    if res2.success:
                        self.target_table_label = str(nxt["table_label"])
                        self.target_table_xy = (float(nxt_xy[0]), float(nxt_xy[1]))
                        self.target_is_vip = bool(nxt["is_vip"])
                        o_ids = [int(oid) for oid in nxt["order_ids"]]
                        self.active_order_ids = o_ids
                        self.active_order_id = o_ids[0] if o_ids else None
                        self.carrying_dish_code = str(nxt.get("dish_code", "M1"))
                        self.robot.carrying_food = True
                        self.state = "DELIVERING"
                        self.navigator.last_status = f"Khay 2 -> giao tiếp {self.target_table_label}"
                        return f"{self.name} chuyển tiếp khay 2 -> {self.target_table_label}"
                    # Fallback if Stop 2 unreachable: clear cleanly so dispatcher requeues it
                    self.robot.carrying_food = False
                    self.carrying_dish_code = None

                self.target_table_label = None
                self.target_table_xy = None
                self.target_is_vip = False
                self.robot.carrying_food = False
                self.carrying_dish_code = None
                self.secondary_stop = None
                self.secondary_dish_code = None
                post_thresh = cfg.SMART_BATTERY_POST_SERVE_CHARGE if self.smart_battery else cfg.BATTERY_LOW_WARN
                if self.robot.battery_pct <= post_thresh:
                    _, msg = self.send_to_charge(sim_time, reason="Pin yếu sau khi phục vụ")
                    return msg
                res = self._plan_to(return_target_xy, sim_time)
                if res.success:
                    self.state = "RETURNING"
                    self.navigator.last_status = "Đang quay về Bếp/Trạm"
                else:
                    self.state = "IDLE"
            return None

        if self.state == "CHARGING":
            self.robot.is_charging = True
            if self.robot_type == cfg.ROBOT_TYPE_OMNI:
                self.robot.set_velocity_omni(0.0, 0.0, 0.0, dt=dt)
            else:
                self.robot.set_velocity_vw(0.0, 0.0, dt=dt)
            self.robot.step(dt)
            if self.robot.battery_pct >= cfg.BATTERY_RESUME_LEVEL:
                done_lbl = self.active_dock_label
                self.active_dock_label = self.home_dock_label
                self.active_dock_xy = self.home_dock_xy
                self.robot.is_charging = False
                self.low_battery_warned = False
                self.last_alert = ""
                self.state = "IDLE"
                self.navigator.last_status = f"Pin đầy ({self.robot.battery_pct:.0f}%) — Sẵn sàng"
                return f"{self.name} sạc xong ({self.robot.battery_pct:.0f}%) tại {done_lbl}!"
            self.navigator.last_status = f"Đang sạc {self.active_dock_label} ({self.robot.battery_pct:.0f}%)"
            return None

        return None

    def reset(self) -> None:
        self.robot.reset(*self.start_pose)
        self.navigator.reset()
        self.logger.reset()
        self.mode = "AUTO"
        self.state = "IDLE"
        self.target_table_label = None
        self.target_table_xy = None
        self.target_is_vip = False
        self.active_order_id = None
        self.active_order_ids = []
        self.carrying_dish_code = None
        self.secondary_stop = None
        self.secondary_dish_code = None
        self.last_completed_order_ids = []
        self.last_completed_table_label = None
        self.high_load_mode = False
        self.state_timer_s = 0.0
        self.deliveries_completed = 0
        self.low_battery_warned = False
        self.yield_timer_s = 0.0
        self.stuck_anchor_xy = None
        self.stuck_s = 0.0
        self.watchdog_anchor_xy = None
        self.watchdog_stuck_s = 0.0
        self.active_dock_label = self.home_dock_label
        self.active_dock_xy = self.home_dock_xy
        self.escape_timer_s = 0.0
        self.escape_peer_id = None
        self.escape_all_peers = False
        self.backoff_timer_s = 0.0
        self.pickup_queue_rank = -1
        self.pickup_waiting_in_queue = False
        self.last_yield_reason = ""
        self.last_alert = ""
        self.manual_contact_warn = False
        self.last_scan = None
