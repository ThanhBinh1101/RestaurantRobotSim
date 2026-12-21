"""
kinematics_omni.py — Động học robot omni 3 bánh (theo tài liệu "Kinematics of Omni Robot").

Quy ước (đúng như hình 1 của tài liệu):
  - Hệ toạ độ thế giới R_0 = (O_0, x_0, y_0), đơn vị mét.
  - Hệ robot R_R = (O_R, x_R, y_R); θ là góc từ x_0 tới x_R. Mũi tam giác hướng theo +y_R.
  - Ba bánh omni A1, A2, A3 cách tâm O_R một khoảng d (công thức 1), đặt ở các góc
        α1 = 30°, α2 = 150°, α3 = 270° (A3 ở cạnh đáy).
    Mỗi bánh đẩy theo phương tiếp tuyến (ngược chiều kim đồng hồ):
        u_i = (-sin α_i, cos α_i)  ->  u1 = (-1/2, √3/2), u2 = (-1/2, -√3/2), u3 = (1, 0)
    và v_i = ω_i · r  (công thức 2, r là bán kính bánh).

Động học nghịch (trong hệ robot) — mỗi bánh nhận thành phần vận tốc theo phương của nó cộng phần quay:
        v_i = u_i · v_R + d·ω
        ┌v1┐   ┌ -1/2   √3/2   d ┐ ┌v_xR┐
        │v2│ = │ -1/2  -√3/2   d │ │v_yR│
        └v3┘   └   1     0     d ┘ └ ω  ┘

Động học thuận — nghịch đảo đúng của ma trận trên:
        v_xR = (2/3)(-v1/2 - v2/2 + v3)
        v_yR = (2/3)(√3/2·v1 - √3/2·v2)
        ω    = (v1 + v2 + v3) / (3d)
  Ghi chú: công thức (3) trong tài liệu cộng trực tiếp các vector bánh nên thiếu hệ số 2/3
  (ví dụ đi ngang 1 m/s: v1 = v2 = -0.5, v3 = 1 -> công thức (3) cho v_xR = 1.5 m/s);
  ω ở (3) chia 3 nhưng ở (5) chia d, đúng phải là chia 3d. Ở đây dùng ma trận chính xác
  để động học thuận và nghịch khớp nhau tuyệt đối (kiểm thử: sai số < 1e-12).

Chuyển sang hệ thế giới và tích phân (công thức 4):
        v_/R0 = R_0R · v_/RR,   R_0R = [[cos θ, -sin θ], [sin θ, cos θ]]
        x(t) = x(t-1) + v_x·dt,  y(t) = y(t-1) + v_y·dt,  θ(t) = θ(t-1) + ω·dt
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import math
import numpy as np

import config as cfg
from kinematics import DifferentialRobot, normalize_angle

SQRT3_2 = math.sqrt(3.0) / 2.0
WHEEL_ANGLES = (math.radians(30.0), math.radians(150.0), math.radians(270.0))
# Hướng đẩy của từng bánh trong hệ robot: u_i = (-sin α_i, cos α_i)
WHEEL_DIRS = np.array([[-math.sin(a), math.cos(a)] for a in WHEEL_ANGLES], dtype=np.float64)
# Mũi robot (+y_R) lệch +90° so với x_R
FRONT_OFFSET = math.pi / 2.0


def jacobian_inverse(d: float = cfg.OMNI_WHEEL_DIST) -> np.ndarray:
    """Ma trận J_R^-1 (3x3): [v1, v2, v3] = J_R^-1 · [v_xR, v_yR, ω]."""
    return np.column_stack((WHEEL_DIRS, np.full(3, d)))


def inverse_kinematics(vx_r: float, vy_r: float, omega: float, d: float = cfg.OMNI_WHEEL_DIST) -> Tuple[float, float, float]:
    """Vận tốc trong hệ robot (v_xR, v_yR, ω) -> vận tốc dài 3 bánh (v1, v2, v3)."""
    v1 = -0.5 * vx_r + SQRT3_2 * vy_r + d * omega
    v2 = -0.5 * vx_r - SQRT3_2 * vy_r + d * omega
    v3 = vx_r + d * omega
    return float(v1), float(v2), float(v3)


def forward_kinematics(v1: float, v2: float, v3: float, d: float = cfg.OMNI_WHEEL_DIST) -> Tuple[float, float, float]:
    """Vận tốc dài 3 bánh (v1, v2, v3) -> vận tốc trong hệ robot (v_xR, v_yR, ω)."""
    vx_r = (2.0 / 3.0) * (-0.5 * v1 - 0.5 * v2 + v3)
    vy_r = (2.0 / 3.0) * (SQRT3_2 * v1 - SQRT3_2 * v2)
    omega = (v1 + v2 + v3) / (3.0 * d)
    return float(vx_r), float(vy_r), float(omega)


def forward_kinematics_document(v1: float, v2: float, v3: float, d: float = cfg.OMNI_WHEEL_DIST) -> Tuple[float, float, float]:
    """Công thức (3) nguyên văn trong tài liệu — chỉ để so sánh, không dùng để mô phỏng."""
    return (-0.5 * v1 - 0.5 * v2 + v3, SQRT3_2 * v1 - SQRT3_2 * v2, (v1 + v2 + v3) / d)


def body_to_world(vx_r: float, vy_r: float, theta: float) -> Tuple[float, float]:
    """v_/R0 = R_0R · v_/RR."""
    c, s = math.cos(theta), math.sin(theta)
    return vx_r * c - vy_r * s, vx_r * s + vy_r * c


def world_to_body(vx: float, vy: float, theta: float) -> Tuple[float, float]:
    """v_/RR = R_0R^T · v_/R0."""
    c, s = math.cos(theta), math.sin(theta)
    return vx * c + vy * s, -vx * s + vy * c


def world_jacobian(theta: float, d: float = cfg.OMNI_WHEEL_DIST) -> np.ndarray:
    """Ma trận J (công thức 5) với hệ số đúng: [v_x, v_y, ω]_/R0 = J · [v1, v2, v3]."""
    jinv = jacobian_inverse(d)
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rot @ np.linalg.inv(jinv)


def clip_wheel_speeds(v1: float, v2: float, v3: float, v_wheel_max: float = cfg.OMNI_WHEEL_MAX_SPEED) -> Tuple[float, float, float]:
    """Bánh nào vượt giới hạn thì co cả ba theo cùng tỉ lệ (giữ nguyên hướng chuyển động)."""
    peak = max(abs(v1), abs(v2), abs(v3))
    if peak <= v_wheel_max or peak < 1e-12:
        return v1, v2, v3
    k = v_wheel_max / peak
    return v1 * k, v2 * k, v3 * k


@dataclass
class OmniRobot:
    """Robot omni 3 bánh: trạng thái, động học, hình dạng tam giác và pin."""

    x: float = cfg.DEFAULT_ROBOT_POSE[0]
    y: float = cfg.DEFAULT_ROBOT_POSE[1]
    theta: float = cfg.DEFAULT_ROBOT_POSE[2]
    wheel_dist: float = cfg.OMNI_WHEEL_DIST
    wheel_radius: float = cfg.OMNI_WHEEL_RADIUS
    radius: float = cfg.ROBOT_RADIUS

    v1: float = 0.0
    v2: float = 0.0
    v3: float = 0.0
    vx_r: float = 0.0       # vận tốc trong hệ robot
    vy_r: float = 0.0
    omega: float = 0.0

    battery_pct: float = cfg.BATTERY_MAX
    carrying_food: bool = False
    is_charging: bool = False

    trail: List[Tuple[float, float]] = field(default_factory=list)
    max_trail_len: int = cfg.ROBOT_TRAIL_MAX_LEN

    KIND = "OMNI"
    FRONT_OFFSET = FRONT_OFFSET   # mũi robot theo +y_R

    def __post_init__(self) -> None:
        self.theta = normalize_angle(self.theta)
        self.trail.append((self.x, self.y))

    # ------------------------------------------------------------------
    @property
    def pose(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.theta)

    @property
    def position(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def vel_world(self) -> Tuple[float, float]:
        return body_to_world(self.vx_r, self.vy_r, self.theta)

    @property
    def vel3(self) -> Tuple[float, float, float]:
        """(v_x, v_y, ω) trong hệ thế giới."""
        vx, vy = self.vel_world
        return (vx, vy, self.omega)

    @property
    def wheel_speeds(self) -> Tuple[float, ...]:
        return (self.v1, self.v2, self.v3)

    @property
    def v(self) -> float:
        """Tốc độ tịnh tiến |v| (m/s)."""
        return math.hypot(self.vx_r, self.vy_r)

    @property
    def front_angle(self) -> float:
        """Hướng mũi robot (+y_R) trong hệ thế giới."""
        return normalize_angle(self.theta + FRONT_OFFSET)

    @property
    def heading(self) -> float:
        """Hướng đang di chuyển; đứng yên thì lấy hướng mũi robot."""
        if self.v > 0.05:
            vx, vy = self.vel_world
            return math.atan2(vy, vx)
        return self.front_angle

    @property
    def wheel_angular_speeds(self) -> Tuple[float, float, float]:
        """ω_i = v_i / r (rad/s)."""
        r = self.wheel_radius
        return self.v1 / r, self.v2 / r, self.v3 / r

    @property
    def circumradius(self) -> float:
        """Tam giác đều có bán kính nội tiếp d -> bán kính ngoại tiếp 2d."""
        return 2.0 * self.wheel_dist

    # ------------------------------------------------------------------
    def save_velocity_state(self) -> tuple:
        return (self.v1, self.v2, self.v3, self.vx_r, self.vy_r, self.omega)

    def restore_velocity_state(self, st: tuple) -> None:
        self.v1, self.v2, self.v3, self.vx_r, self.vy_r, self.omega = st

    def set_wheel_velocities(self, v1: float, v2: float, v3: float) -> None:
        """Đặt trực tiếp vận tốc dài 3 bánh (m/s), có giới hạn tốc độ bánh."""
        self.v1, self.v2, self.v3 = clip_wheel_speeds(v1, v2, v3)
        self.vx_r, self.vy_r, self.omega = forward_kinematics(self.v1, self.v2, self.v3, self.wheel_dist)

    def set_velocity_body(self, v_fwd: float, v_left: float, omega: float, dt: Optional[float] = None) -> None:
        """Lái tay: tiến theo mũi robot (+y_R), sang trái (-x_R), quay ω."""
        f = self.front_angle
        vx = v_fwd * math.cos(f) - v_left * math.sin(f)
        vy = v_fwd * math.sin(f) + v_left * math.cos(f)
        self.set_velocity_world(vx, vy, omega, dt=dt)

    def set_velocity_world(self, vx: float, vy: float, omega: float, dt: Optional[float] = None) -> Tuple[float, float, float]:
        """
        Đặt vận tốc mong muốn trong hệ thế giới (v_x, v_y, ω).
        1. Giới hạn |v| <= v_max, |ω| <= ω_max và tốc độ từng bánh (động học nghịch -> co -> động học thuận).
        2. Nếu có dt: giới hạn gia tốc |Δv| <= a_max·dt, |Δω| <= dω_max·dt.
        Tập vận tốc bánh cho phép là tập lồi nên điểm nằm giữa vận tốc hiện tại và mục tiêu vẫn hợp lệ.
        """
        sp = math.hypot(vx, vy)
        if sp > cfg.ROBOT_MAX_SPEED:
            vx, vy = vx * cfg.ROBOT_MAX_SPEED / sp, vy * cfg.ROBOT_MAX_SPEED / sp
        w_t = float(np.clip(omega, -cfg.ROBOT_MAX_YAW_RATE, cfg.ROBOT_MAX_YAW_RATE))
        bx, by = world_to_body(vx, vy, self.theta)
        bx, by, w_t = forward_kinematics(*clip_wheel_speeds(*inverse_kinematics(bx, by, w_t, self.wheel_dist)), self.wheel_dist)
        vx, vy = body_to_world(bx, by, self.theta)
        if dt is not None and dt > 0.0:
            cvx, cvy = self.vel_world
            dvx, dvy = vx - cvx, vy - cvy
            dv = math.hypot(dvx, dvy)
            dv_max = cfg.ROBOT_MAX_ACCEL * dt
            if dv > dv_max:
                vx, vy = cvx + dvx * dv_max / dv, cvy + dvy * dv_max / dv
            dw_max = cfg.ROBOT_MAX_DYAW_RATE * dt
            w_t = float(np.clip(w_t, self.omega - dw_max, self.omega + dw_max))
            # Giới hạn riêng (v) và (ω) có thể ghép thành điểm vượt tốc độ bánh: lùi đều (Δv, Δω)
            # về phía vận tốc hiện tại (luôn hợp lệ) cho tới khi hợp lệ -> không vượt giới hạn gia tốc.
            cur = np.array([self.vx_r, self.vy_r, self.omega])
            bx, by = world_to_body(vx, vy, self.theta)
            tgt = np.array([bx, by, w_t])
            if max(abs(w) for w in inverse_kinematics(*tgt, self.wheel_dist)) > cfg.OMNI_WHEEL_MAX_SPEED:
                lo, hi = 0.0, 1.0
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    p = cur + mid * (tgt - cur)
                    if max(abs(w) for w in inverse_kinematics(*p, self.wheel_dist)) <= cfg.OMNI_WHEEL_MAX_SPEED:
                        lo = mid
                    else:
                        hi = mid
                tgt = cur + lo * (tgt - cur)
            self.set_wheel_velocities(*inverse_kinematics(*tgt, self.wheel_dist))
            return self.v1, self.v2, self.v3
        vx_r, vy_r = world_to_body(vx, vy, self.theta)
        self.set_wheel_velocities(*inverse_kinematics(vx_r, vy_r, w_t, self.wheel_dist))
        return self.v1, self.v2, self.v3

    def step(self, dt: float) -> Tuple[float, float, float]:
        """Tích phân Euler một bước (công thức 4). Trả về độ dời (dx, dy, dθ) trong hệ thế giới."""
        if self.battery_pct <= 0.0 and not self.is_charging:
            self.set_velocity_world(0.0, 0.0, 0.0, dt=dt)
        self.vx_r, self.vy_r, self.omega = forward_kinematics(self.v1, self.v2, self.v3, self.wheel_dist)
        vx, vy = body_to_world(self.vx_r, self.vy_r, self.theta)
        dx, dy, dtheta = vx * dt, vy * dt, self.omega * dt

        self.x += dx
        self.y += dy
        self.theta = normalize_angle(self.theta + dtheta)
        self._update_battery(dt)

        if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) >= cfg.ROBOT_TRAIL_MIN_STEP:
            self.trail.append((self.x, self.y))
            if len(self.trail) > self.max_trail_len:
                self.trail.pop(0)
        return dx, dy, dtheta

    def _update_battery(self, dt: float) -> None:
        if self.is_charging:
            self.battery_pct = min(cfg.BATTERY_MAX, self.battery_pct + cfg.BATTERY_CHARGE_RATE * dt)
        else:
            drain = (
                cfg.BATTERY_IDLE_DRAIN
                + cfg.BATTERY_MOTION_V_DRAIN * self.v
                + cfg.BATTERY_MOTION_W_DRAIN * abs(self.omega)
                + (cfg.BATTERY_CARRY_DRAIN if self.carrying_food else 0.0)
            )
            self.battery_pct = max(0.0, self.battery_pct - drain * dt)

    def stop(self) -> None:
        self.v1 = self.v2 = self.v3 = 0.0
        self.vx_r = self.vy_r = self.omega = 0.0

    def reset(self, x: float, y: float, theta: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.theta = normalize_angle(theta)
        self.stop()
        self.battery_pct = cfg.BATTERY_MAX
        self.carrying_food = False
        self.is_charging = False
        self.trail = [(self.x, self.y)]

    def get_corners(self) -> np.ndarray:
        """3 đỉnh tam giác (hệ thế giới). Đỉnh nằm ở 90°, 210°, 330° trong hệ robot (đối diện các bánh)."""
        rc = self.circumradius
        out = np.empty((3, 2), dtype=np.float64)
        for k, a in enumerate((math.radians(90.0), math.radians(210.0), math.radians(330.0))):
            out[k] = (self.x + rc * math.cos(self.theta + a), self.y + rc * math.sin(self.theta + a))
        return out

    def get_wheel_positions(self) -> np.ndarray:
        """Vị trí 3 bánh A1, A2, A3 (hệ thế giới)."""
        d = self.wheel_dist
        return np.array([(self.x + d * math.cos(self.theta + a), self.y + d * math.sin(self.theta + a)) for a in WHEEL_ANGLES])


def make_robot(kind: str, x: float, y: float, front_angle: float):
    """Tạo robot theo loại ("OMNI" | "DIFF"), mũi robot hướng `front_angle`."""
    if kind == "DIFF":
        return DifferentialRobot(x, y, theta=front_angle)
    return OmniRobot(x, y, theta=normalize_angle(front_angle - FRONT_OFFSET))
