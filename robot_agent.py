"""
robot_agent.py — Một robot phục vụ (R1..R8).

Mỗi robot có riêng:
  - Mô hình động học: omni 3 bánh (`OmniRobot`, mặc định) hoặc vi sai 2 bánh (`DifferentialRobot`) + pin
  - LiDAR 2D 360° (`Lidar2D`)
  - Bộ điều hướng: A*/Dijkstra (toàn cục) + Lookahead + DWA (cục bộ) + lập lại đường khi kẹt
  - Ô đỗ riêng ở KHU TẬP KẾT cạnh nhà bếp (K1..K8): chờ việc và sạc pin tại đây

Chế độ:
  - AUTO  : Bếp -> Bàn -> quay về ô đỗ ở bếp (tự về sạc khi pin <= 20%)
  - MANUAL: người dùng lái bằng phím WASD / mũi tên

Máy trạng thái AUTO:
  IDLE -> TO_PICKUP -> LOADING -> DELIVERING -> SERVING -> RETURNING -> IDLE
  (pin yếu) -> GOING_TO_CHARGE -> CHARGING -> IDLE
"""

from typing import Optional, Tuple
import math

import config as cfg
from costmap import GlobalCostmap
from kinematics import normalize_angle
from kinematics_omni import make_robot
from lidar import Lidar2D, LidarScan
from localization import MCLLocalizer
from logger import SimulationLogger
from planners import GlobalLocalNavigator, GlobalPlanResult

STATE_TEXT = {
    "IDLE": "Chờ việc",
    "TO_PICKUP": "Tới bếp lấy món",
    "LOADING": "Nhận món",
    "DELIVERING": "Mang món tới bàn",
    "SERVING": "Đang phục vụ",
    "RETURNING": "Về bếp",
    "GOING_TO_CHARGE": "Về sạc",
    "CHARGING": "Đang sạc",
    "NAVIGATING": "Đi tới điểm chọn",
    "MANUAL": "Lái tay",
}


class RobotAgent:
    def __init__(
        self,
        robot_id: int,
        bay_idx: int,
        color_rgb: Tuple[int, int, int],
        global_costmap: GlobalCostmap,
        algorithm: str = "A*",
        lidar_seed: int = cfg.DEFAULT_LIDAR_SEED,
        robot_kind: str = cfg.ROBOT_KIND,
    ) -> None:
        self.robot_id = int(robot_id)
        self.name = f"R{self.robot_id}"
        self.bay_idx = int(bay_idx)
        self.home_label = f"S{self.bay_idx + 1}"
        self.home_xy: Tuple[float, float] = cfg.ROBOT_BAYS[self.bay_idx]
        self.start_front = cfg.FLEET_START_POSES[self.bay_idx]   # (x, y, hướng mũi robot)
        self.color_rgb = color_rgb

        self.robot_kind = robot_kind
        self.robot = make_robot(robot_kind, *self.start_front)
        self.robot.is_charging = True
        self.lidar = Lidar2D(seed=lidar_seed)
        self.navigator = GlobalLocalNavigator(global_costmap, algorithm=algorithm, robot_kind=robot_kind)
        self.logger = SimulationLogger()
        self.last_scan: Optional[LidarScan] = None
        # Gắn bởi FleetManager. None -> robot dùng vị trí thật (không mô phỏng định vị)
        self.localizer: Optional[MCLLocalizer] = None

        self.mode: str = "AUTO"
        self.state: str = "IDLE"
        self.target_table_label: Optional[str] = None
        self.target_table_xy: Optional[Tuple[float, float]] = None
        self.target_is_vip: bool = False
        self.active_call_id: Optional[int] = None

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
    # Trạng thái
    # ------------------------------------------------------------------
    @property
    def state_text(self) -> str:
        return STATE_TEXT.get(self.state, self.state)

    @property
    def start_pose(self) -> Tuple[float, float, float]:
        """Tư thế ở ô đỗ theo quy ước θ của loại robot hiện tại."""
        x, y, front = self.start_front
        return (x, y, normalize_angle(front - self.robot.FRONT_OFFSET))

    def set_robot_kind(self, kind: str) -> None:
        """Đổi loại robot tại chỗ: giữ vị trí, hướng mũi, pin, việc đang làm."""
        if kind == self.robot_kind:
            return
        old = self.robot
        new = make_robot(kind, old.x, old.y, old.front_angle)
        new.battery_pct = old.battery_pct
        new.carrying_food = old.carrying_food
        new.is_charging = old.is_charging
        new.trail = list(old.trail)
        self.robot = new
        self.robot_kind = kind
        self.navigator.set_robot_kind(kind)
        if self.localizer is not None:
            self.localizer.reset(new.pose)

    @property
    def est_pose(self) -> Tuple[float, float, float]:
        """Tư thế robot TỰ ước lượng (odometry + MCL). Bộ điều hướng chỉ dùng giá trị này."""
        return self.localizer.pose if self.localizer is not None else self.robot.pose

    @property
    def est_position(self) -> Tuple[float, float]:
        p = self.est_pose
        return (p[0], p[1])

    def is_at_home(self) -> bool:
        x, y = self.est_position
        return math.hypot(x - self.home_xy[0], y - self.home_xy[1]) <= cfg.DOCK_ARRIVAL_DIST

    def get_priority(self) -> int:
        """Độ ưu tiên khi hai robot gặp nhau (số lớn được đi trước)."""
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

    def is_available_for_dispatch(self) -> bool:
        return (
            self.mode == "AUTO"
            and not self.robot.carrying_food
            and self.active_call_id is None
            and self.state in ("IDLE", "RETURNING")
            and self.robot.battery_pct > cfg.BATTERY_LOW_WARN
        )

    # ------------------------------------------------------------------
    # Lệnh
    # ------------------------------------------------------------------
    def _clear_target(self) -> None:
        self.target_table_label = None
        self.target_table_xy = None
        self.target_is_vip = False

    def set_mode(self, mode: str, sim_time: float = 0.0) -> None:
        new_mode = "MANUAL" if mode.upper() == "MANUAL" else "AUTO"
        if new_mode == self.mode:
            return
        self.mode = new_mode
        self.yield_timer_s = 0.0
        self.last_yield_reason = ""
        self.manual_contact_warn = False
        self.navigator.clear_goal()
        self.robot.carrying_food = False
        self._clear_target()
        if new_mode == "MANUAL":
            self.robot.is_charging = False
            self.state = "MANUAL"
            self.navigator.last_status = "Lái tay (WASD / mũi tên)"
        else:
            self.state = "IDLE"
            self.robot.is_charging = self.is_at_home()
            self.navigator.last_status = "Chờ việc"
            self.check_and_trigger_auto_charge(sim_time)

    def toggle_mode(self, sim_time: float = 0.0) -> str:
        self.set_mode("MANUAL" if self.mode == "AUTO" else "AUTO", sim_time=sim_time)
        return self.mode

    def _plan_to(self, goal_xy: Tuple[float, float], sim_time: float) -> GlobalPlanResult:
        res = self.navigator.set_goal(self.est_position, goal_xy, sim_time=sim_time)
        if res.success:
            self.logger.start_mission(self.navigator.algorithm, sim_time, res.nodes_expanded, res.planning_time_ms)
        return res

    def assign_table_delivery(
        self, table_spec: cfg.TableSpec, pickup_xy: Tuple[float, float], sim_time: float,
    ) -> Tuple[bool, str]:
        """Giao việc AUTO: tới quầy ra món lấy món -> mang tới bàn -> về bếp."""
        if self.mode != "AUTO":
            return False, f"{self.name} đang lái tay"
        if self.robot.battery_pct <= cfg.BATTERY_LOW_WARN:
            self.send_to_charge(sim_time, reason="Pin yếu")
            return False, f"{self.name} pin yếu ({self.robot.battery_pct:.0f}%), đang về sạc"

        self.robot.is_charging = False
        self.robot.carrying_food = False
        self.target_table_label = table_spec.label
        self.target_table_xy = table_spec.service_point
        self.target_is_vip = bool(table_spec.is_vip)

        ex, ey = self.est_position
        if math.hypot(ex - pickup_xy[0], ey - pickup_xy[1]) <= cfg.PICKUP_ARRIVAL_DIST:
            self.state = "LOADING"
            self.state_timer_s = cfg.KITCHEN_LOAD_TIME_S
            self.navigator.clear_goal()
            self.navigator.last_status = f"Nhận món cho {table_spec.label}"
            return True, f"{self.name} nhận món -> {table_spec.label}"

        res = self._plan_to(pickup_xy, sim_time)
        if res.success:
            self.state = "TO_PICKUP"
            self.navigator.last_status = f"Tới bếp lấy món ({table_spec.label})"
            return True, f"{self.name}: Bếp -> {table_spec.label}"
        self._clear_target()
        return False, f"{self.name}: không tìm được đường tới bếp"

    def send_to_point(self, goal_xy: Tuple[float, float], sim_time: float) -> Tuple[bool, str]:
        """Đi thẳng tới một điểm bấm trên bản đồ (chỉ khi robot đang rảnh)."""
        if self.mode != "AUTO":
            return False, f"{self.name} đang lái tay"
        if self.active_call_id is not None:
            return False, f"{self.name} đang phục vụ bàn {self.target_table_label}"
        preview = self.navigator.preview_plan(self.est_position, goal_xy)
        if not preview.success:
            return False, "Không có đường tới điểm này"
        self.robot.is_charging = False
        self.robot.carrying_food = False
        self._clear_target()
        res = self._plan_to(goal_xy, sim_time)
        if res.success:
            self.state = "NAVIGATING"
            return True, f"{self.name} -> ({goal_xy[0]:.1f}, {goal_xy[1]:.1f})"
        return False, "Không có đường tới điểm này"

    def send_home(self, sim_time: float) -> Tuple[bool, str]:
        """Về ô đỗ của mình ở khu bếp."""
        if self.mode != "AUTO":
            self.set_mode("AUTO", sim_time)
        if self.is_at_home():
            self.state = "IDLE"
            self.robot.is_charging = True
            self.navigator.clear_goal()
            return True, f"{self.name} đang ở ô {self.home_label}"
        self.robot.is_charging = False
        res = self._plan_to(self.home_xy, sim_time)
        if res.success:
            self.state = "RETURNING"
            self.navigator.last_status = f"Về ô {self.home_label}"
            return True, f"{self.name} về ô {self.home_label}"
        self.state = "IDLE"
        return False, f"{self.name}: không tìm được đường về {self.home_label}"

    def send_to_charge(self, sim_time: float, reason: str = "") -> Tuple[bool, str]:
        if self.mode != "AUTO":
            self.set_mode("AUTO", sim_time=sim_time)
        self.robot.carrying_food = False
        self._clear_target()
        if self.is_at_home():
            self.state = "CHARGING"
            self.robot.is_charging = True
            self.navigator.clear_goal()
            return True, f"{self.name} đang sạc tại {self.home_label}"
        res = self._plan_to(self.home_xy, sim_time)
        if res.success:
            self.state = "GOING_TO_CHARGE"
            self.robot.is_charging = False
            msg = f"{self.name} pin {self.robot.battery_pct:.0f}% -> về sạc tại {self.home_label}"
            if reason:
                self.last_alert = msg
            self.navigator.last_status = f"Về sạc {self.home_label}"
            return True, msg
        return False, f"{self.name}: không tìm được đường về {self.home_label}"

    def check_and_trigger_auto_charge(self, sim_time: float) -> Optional[str]:
        """Pin <= 20%: về sạc sau khi giao xong món đang mang. Pin <= 10%: về sạc ngay."""
        if self.mode != "AUTO" or self.state in ("GOING_TO_CHARGE", "CHARGING"):
            return None
        batt = self.robot.battery_pct
        if batt <= cfg.BATTERY_CRITICAL:
            self.low_battery_warned = True
            return self.send_to_charge(sim_time, reason="Pin nguy cấp")[1]
        if batt <= cfg.BATTERY_LOW_WARN:
            first = not self.low_battery_warned
            self.low_battery_warned = True
            if not self.robot.carrying_food and self.state not in ("DELIVERING", "SERVING"):
                return self.send_to_charge(sim_time, reason="Pin yếu")[1]
            if first:
                self.last_alert = f"{self.name} pin yếu ({batt:.0f}%) — sẽ về sạc sau khi giao món"
                return self.last_alert
        return None

    def trigger_test_low_battery(self, sim_time: float) -> str:
        """Phím [B]: hạ pin xuống 18% để thử tính năng tự về sạc."""
        self.robot.battery_pct = min(self.robot.battery_pct, cfg.TEST_LOW_BATTERY_PCT)
        self.low_battery_warned = False
        if self.mode == "MANUAL":
            self.set_mode("AUTO", sim_time=sim_time)
        if self.state == "CHARGING":
            return f"{self.name} đang sạc ({self.robot.battery_pct:.0f}%)"
        return self.check_and_trigger_auto_charge(sim_time) or f"{self.name} pin {self.robot.battery_pct:.0f}%"

    # ------------------------------------------------------------------
    # Cập nhật máy trạng thái
    # ------------------------------------------------------------------
    def _arrive_home(self) -> None:
        self.robot.is_charging = True
        if self.robot.battery_pct <= cfg.BATTERY_LOW_WARN:
            self.state = "CHARGING"
            self.navigator.last_status = f"Đang sạc tại {self.home_label}"
        else:
            self.state = "IDLE"
            self.navigator.last_status = f"Chờ việc tại {self.home_label}"

    def on_goal_reached(self, sim_time: float) -> Optional[str]:
        self.logger.finish_mission(sim_time)
        if self.state == "TO_PICKUP":
            self.state = "LOADING"
            self.state_timer_s = cfg.KITCHEN_LOAD_TIME_S
            self.navigator.last_status = f"Nhận món ({self.target_table_label})"
            return None
        if self.state == "DELIVERING":
            self.state = "SERVING"
            self.state_timer_s = cfg.TABLE_SERVE_TIME_S
            self.robot.carrying_food = False
            self.deliveries_completed += 1
            self.navigator.last_status = f"Đã tới bàn {self.target_table_label}"
            return f"{self.name} đã phục vụ bàn {self.target_table_label}"
        if self.state == "RETURNING":
            if self.is_at_home():
                self._arrive_home()
            else:
                self.state = "IDLE"
            return None
        if self.state == "GOING_TO_CHARGE":
            self.state = "CHARGING"
            self.robot.is_charging = True
            self.navigator.last_status = f"Đang sạc tại {self.home_label}"
            return f"{self.name} đã về sạc tại {self.home_label}"
        if self.state == "NAVIGATING":
            if self.is_at_home():
                self._arrive_home()
            else:
                self.state = "IDLE"
                self.navigator.last_status = "Đã tới điểm chọn"
        return None

    def step_dwell_timers(self, dt: float, sim_time: float) -> Optional[str]:
        """Cập nhật các trạng thái đứng yên: LOADING, SERVING, CHARGING."""
        if self.state == "LOADING":
            self.state_timer_s -= dt
            if self.state_timer_s <= 0.0:
                self.robot.carrying_food = True
                if self.target_table_xy is not None and self._plan_to(self.target_table_xy, sim_time).success:
                    self.state = "DELIVERING"
                    self.navigator.last_status = f"Mang món tới {self.target_table_label}"
                else:
                    self.robot.carrying_food = False
                    self.state = "IDLE"
            return None

        if self.state == "SERVING":
            self.state_timer_s -= dt
            if self.state_timer_s <= 0.0:
                self._clear_target()
                if self.robot.battery_pct <= cfg.BATTERY_LOW_WARN:
                    return self.send_to_charge(sim_time, reason="Pin yếu")[1]
                self.send_home(sim_time)
            return None

        if self.state == "CHARGING":
            self.robot.is_charging = True
            if self.robot.battery_pct >= cfg.BATTERY_RESUME_LEVEL:
                self.low_battery_warned = False
                self.last_alert = ""
                self.state = "IDLE"
                self.navigator.last_status = f"Chờ việc tại {self.home_label}"
                return f"{self.name} đã sạc xong ({self.robot.battery_pct:.0f}%)"
            self.navigator.last_status = f"Đang sạc {self.robot.battery_pct:.0f}%"
        return None

    def reset(self) -> None:
        self.robot.reset(*self.start_pose)
        self.robot.is_charging = True
        if self.localizer is not None:
            self.localizer.reset(self.start_pose)
        self.navigator.reset()
        self.logger.reset()
        self.mode = "AUTO"
        self.state = "IDLE"
        self._clear_target()
        self.active_call_id = None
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
