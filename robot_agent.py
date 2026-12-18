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

from typing import Optional, Tuple
import math

import config as cfg
from costmap import GlobalCostmap
from kinematics import DifferentialRobot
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
    ) -> None:
        self.robot_id = int(robot_id)
        self.name = f"R{self.robot_id}"
        self.start_pose = start_pose
        self.home_dock_idx = int(home_dock_idx)
        self.home_dock_label = f"S{self.home_dock_idx + 1}"
        self.home_dock_xy = (float(home_dock_xy[0]), float(home_dock_xy[1]))
        self.color_rgb = color_rgb

        self.robot = DifferentialRobot(*start_pose)
        self.lidar = Lidar2D(seed=lidar_seed)
        self.navigator = GlobalLocalNavigator(global_costmap, algorithm=algorithm)
        self.logger = SimulationLogger()
        self.last_scan: Optional[LidarScan] = None

        self.mode: str = "AUTO"           # "AUTO" | "MANUAL"
        self.state: str = "IDLE"          # IDLE | TO_PICKUP | LOADING | DELIVERING | SERVING | RETURNING | GOING_TO_CHARGE | CHARGING | NAVIGATING | MANUAL
        self.target_table_label: Optional[str] = None
        self.target_table_xy: Optional[Tuple[float, float]] = None
        self.target_is_vip: bool = False
        self.active_order_id: Optional[int] = None
        self.carrying_dish_code: Optional[str] = None

        self.state_timer_s: float = 0.0
        self.deliveries_completed: int = 0
        self.low_battery_warned: bool = False
        self.yield_timer_s: float = 0.0
        self.stuck_anchor_xy: Optional[Tuple[float, float]] = None
        self.stuck_s: float = 0.0
        self.escape_timer_s: float = 0.0
        self.escape_peer_id: Optional[int] = None
        self.last_yield_reason: str = ""
        self.last_alert: str = ""
        self.manual_contact_warn: bool = False

    # ------------------------------------------------------------------
    # Priority & State Inspection
    # ------------------------------------------------------------------
    def get_priority(self) -> int:
        """
        Multi-robot right-of-way priority:
          5: Emergency critical battery (<= 10%) heading to charger
          4: Carrying hot VIP dish OR Manual human-driven robot
          3: Carrying regular / patio dish
          2: Heading to Kitchen Pickup OR low-battery (<= 20%) returning to charger
          1: Returning empty / direct point navigation
          0: Idle / Loading / Serving / Charging
        """
        if self.mode == "MANUAL":
            return cfg.PRIORITY_MANUAL_ROBOT
        if self.state == "GOING_TO_CHARGE" and self.robot.battery_pct <= cfg.BATTERY_CRITICAL:
            return cfg.PRIORITY_EMERGENCY_BATTERY
        if self.robot.carrying_food or self.state == "DELIVERING":
            return cfg.PRIORITY_CARRYING_VIP if self.target_is_vip else cfg.PRIORITY_CARRYING_REGULAR
        if self.state in ("TO_PICKUP", "GOING_TO_CHARGE"):
            return cfg.PRIORITY_TO_PICKUP
        if self.state in ("RETURNING", "NAVIGATING"):
            return cfg.PRIORITY_RETURNING_EMPTY
        return cfg.PRIORITY_IDLE_OR_CHARGING

    def is_moving_mission(self) -> bool:
        return self.mode == "AUTO" and self.state in (
            "TO_PICKUP", "DELIVERING", "RETURNING", "GOING_TO_CHARGE", "NAVIGATING"
        )

    def is_available_for_dispatch(self, allow_peak_charging: bool = False) -> bool:
        if self.mode != "AUTO" or self.robot.carrying_food:
            return False
        if self.state in ("IDLE", "RETURNING") and self.robot.battery_pct > cfg.BATTERY_LOW_WARN:
            return True
        if allow_peak_charging and self.state == "CHARGING" and self.robot.battery_pct >= cfg.BATTERY_PEAK_RESUME_LEVEL:
            return True
        return False

    # ------------------------------------------------------------------
    # Mode Switching & Mission Commands
    # ------------------------------------------------------------------
    def set_mode(self, mode: str, sim_time: float = 0.0) -> None:
        new_mode = "MANUAL" if mode.upper() == "MANUAL" else "AUTO"
        if new_mode == self.mode:
            return
        self.mode = new_mode
        self.yield_timer_s = 0.0
        self.last_yield_reason = ""
        self.manual_contact_warn = False
        if new_mode == "MANUAL":
            self.robot.is_charging = False
            self.navigator.clear_goal()
            self.state = "MANUAL"
            self.navigator.last_status = f"MANUAL ({self.name}: WASD/Arrows)"
        else:
            # Resume AUTO cleanly in IDLE (or auto-charge if low battery)
            self.state = "IDLE"
            self.target_table_label = None
            self.target_table_xy = None
            self.target_is_vip = False
            self.robot.carrying_food = False
            self.carrying_dish_code = None
            self.navigator.clear_goal()
            self.navigator.last_status = "Idle (Auto)"
            self.check_and_trigger_auto_charge(sim_time)

    def toggle_mode(self, sim_time: float = 0.0) -> str:
        self.set_mode("MANUAL" if self.mode == "AUTO" else "AUTO", sim_time=sim_time)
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
    ) -> Tuple[bool, str]:
        """Assign an AUTO round-trip mission: Kitchen Pickup -> Table -> Return."""
        if self.mode != "AUTO":
            return False, f"{self.name} đang ở chế độ MANUAL!"
        min_charge = cfg.BATTERY_PEAK_RESUME_LEVEL if allow_peak_resume else cfg.BATTERY_RESUME_LEVEL
        if self.state == "CHARGING" and self.robot.battery_pct < min_charge:
            return False, f"{self.name} đang sạc ({self.robot.battery_pct:.0f}% < {int(min_charge)}%)!"
        if self.robot.battery_pct <= cfg.BATTERY_LOW_WARN:
            self.send_to_charge(sim_time, reason="Pin yếu <= 20%")
            return False, f"{self.name} pin yếu ({self.robot.battery_pct:.0f}%) -> đang về sạc {self.home_dock_label}!"

        # If already right at Kitchen Pickup, load immediately and head straight to table!
        if math.hypot(self.robot.x - pickup_xy[0], self.robot.y - pickup_xy[1]) <= cfg.PICKUP_ARRIVAL_DIST:
            self.robot.is_charging = False
            self.robot.carrying_food = False
            self.target_table_label = table_spec.label
            self.target_table_xy = table_spec.service_point
            self.target_is_vip = bool(table_spec.is_vip)
            self.state = "LOADING"
            self.state_timer_s = cfg.KITCHEN_LOAD_TIME_S
            self.navigator.clear_goal()
            self.navigator.last_status = f"Nhận món -> {table_spec.label}"
            return True, f"{self.name} nhận món tại Bếp -> {table_spec.label}"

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
            self.state = "TO_PICKUP"
            self.navigator.last_status = f"Về Bếp lấy món ({table_spec.label})"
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
        res = self._plan_to(goal_xy, sim_time)
        if res.success:
            self.target_table_label = None
            self.target_table_xy = None
            self.target_is_vip = False
            self.state = "NAVIGATING"
            return True, f"{self.name} -> ({goal_xy[0]:.1f}, {goal_xy[1]:.1f})"
        return False, "No Global Path (Unreachable)"

    def send_to_charge(self, sim_time: float, reason: str = "") -> Tuple[bool, str]:
        """Send robot directly to its dedicated Charging Dock S1..S5."""
        if self.mode != "AUTO":
            self.set_mode("AUTO", sim_time=sim_time)
        self.robot.carrying_food = False
        self.carrying_dish_code = None
        self.target_table_label = None
        self.target_table_xy = None
        self.target_is_vip = False

        if math.hypot(self.robot.x - self.home_dock_xy[0], self.robot.y - self.home_dock_xy[1]) <= cfg.DOCK_ARRIVAL_DIST:
            self.state = "CHARGING"
            self.robot.is_charging = True
            self.navigator.clear_goal()
            self.navigator.last_status = f"Đang sạc tại {self.home_dock_label}"
            return True, f"{self.name} đang sạc tại {self.home_dock_label}"

        res = self._plan_to(self.home_dock_xy, sim_time)
        if res.success:
            self.state = "GOING_TO_CHARGE"
            self.robot.is_charging = False
            alert = f"CẢNH BÁO PIN YẾU: {self.name} ({self.robot.battery_pct:.0f}%) -> Về sạc {self.home_dock_label}!"
            if reason:
                self.last_alert = alert
            self.navigator.last_status = f"Về trạm sạc {self.home_dock_label}"
            return True, alert if reason else f"{self.name} -> Trạm sạc {self.home_dock_label}"
        return False, f"{self.name}: Không tìm thấy đường về {self.home_dock_label}"

    def check_and_trigger_auto_charge(self, sim_time: float) -> Optional[str]:
        """
        Monitor battery thresholds in AUTO mode:
          - <= 20% (LOW_WARN): emit warning ONCE; divert immediately if empty (finish active drop-off/serving first)
          - <= 10% (CRITICAL): emergency immediate abort to home charging dock with Priority 5!
        """
        if self.mode != "AUTO":
            return None
        batt = self.robot.battery_pct
        if self.state in ("GOING_TO_CHARGE", "CHARGING"):
            return None

        if batt <= cfg.BATTERY_CRITICAL:
            self.low_battery_warned = True
            _, msg = self.send_to_charge(sim_time, reason="Pin nguy cấp <= 10%")
            return msg

        if batt <= cfg.BATTERY_LOW_WARN:
            first_warn = not self.low_battery_warned
            if first_warn:
                self.low_battery_warned = True
                self.last_alert = f"CẢNH BÁO PIN YẾU: {self.name} ({batt:.0f}%) -> Về sạc {self.home_dock_label}!"
            # If not actively delivering or completing table serving dwell, divert to charger immediately!
            if not self.robot.carrying_food and self.state not in ("DELIVERING", "SERVING"):
                _, msg = self.send_to_charge(sim_time, reason="Pin yếu <= 20%")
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
            self.state = "LOADING"
            self.state_timer_s = cfg.KITCHEN_LOAD_TIME_S
            self.navigator.last_status = f"Đang nhận món ({self.target_table_label})"
            return None

        if self.state == "DELIVERING":
            self.state = "SERVING"
            self.state_timer_s = cfg.TABLE_SERVE_TIME_S
            self.robot.carrying_food = False
            self.carrying_dish_code = None
            self.deliveries_completed += 1
            self.navigator.last_status = f"Đã giao bàn {self.target_table_label}!"
            return f"{self.name} hoàn thành phục vụ {self.target_table_label}"

        if self.state == "RETURNING":
            if self.robot.battery_pct <= cfg.BATTERY_LOW_WARN:
                _, msg = self.send_to_charge(sim_time, reason="Pin yếu sau khi giao")
                return msg
            # If returned to home dock, start charging when below BATTERY_RESUME_LEVEL (90%)
            if math.hypot(self.robot.x - self.home_dock_xy[0], self.robot.y - self.home_dock_xy[1]) <= cfg.DOCK_ARRIVAL_DIST:
                if self.robot.battery_pct < cfg.BATTERY_RESUME_LEVEL:
                    self.state = "CHARGING"
                    self.robot.is_charging = True
                    self.navigator.last_status = f"Đang sạc tại {self.home_dock_label}"
                else:
                    self.state = "IDLE"
                    self.robot.is_charging = False
                    self.navigator.last_status = f"Sẵn sàng ({self.home_dock_label})"
            else:
                self.state = "IDLE"
                self.navigator.last_status = "Sẵn sàng tại Bếp"
            return None

        if self.state == "GOING_TO_CHARGE":
            self.state = "CHARGING"
            self.robot.is_charging = True
            self.navigator.last_status = f"Đang sạc tại {self.home_dock_label}"
            return f"{self.name} đã vào trạm sạc {self.home_dock_label}"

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
                self.target_table_label = None
                self.target_table_xy = None
                self.target_is_vip = False
                if self.robot.battery_pct <= cfg.BATTERY_LOW_WARN:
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
            self.robot.set_velocity_vw(0.0, 0.0, dt=dt)
            self.robot.step(dt)
            if self.robot.battery_pct >= cfg.BATTERY_RESUME_LEVEL:
                self.robot.is_charging = False
                self.low_battery_warned = False
                self.last_alert = ""
                self.state = "IDLE"
                self.navigator.last_status = f"Pin đầy ({self.robot.battery_pct:.0f}%) — Sẵn sàng"
                return f"{self.name} sạc xong ({self.robot.battery_pct:.0f}%) tại {self.home_dock_label}!"
            self.navigator.last_status = f"Đang sạc {self.home_dock_label} ({self.robot.battery_pct:.0f}%)"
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
        self.carrying_dish_code = None
        self.state_timer_s = 0.0
        self.deliveries_completed = 0
        self.low_battery_warned = False
        self.yield_timer_s = 0.0
        self.stuck_anchor_xy = None
        self.stuck_s = 0.0
        self.escape_timer_s = 0.0
        self.escape_peer_id = None
        self.last_yield_reason = ""
        self.last_alert = ""
        self.manual_contact_warn = False
        self.last_scan = None
