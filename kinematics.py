"""
kinematics.py — Động học robot vi sai 2 bánh (tuỳ chọn thứ hai; mặc định là omni, xem kinematics_omni.py).

Strictly follows the HCMUTE Mobile Robotics course conventions
(`Kinematics of 2D differential Robot.pdf`, `Robot.py` in BTH1–BTH5):
  - Right-handed world frame R_0 = (O_0, x_0, y_0) in meters
  - Robot forward axis +x_R, heading theta in [-pi, pi)
  - Forward kinematics:  v = (v_l + v_r) / 2,   omega = (v_r - v_l) / L
  - Inverse kinematics:  v_l = v - omega * L/2, v_r = v + omega * L/2
  - Non-holonomic constraint: x_dot * sin(theta) - y_dot * cos(theta) = 0
  - Discrete Euler update:
        x_{k+1} = x_k + v * cos(theta_k) * dt
        y_{k+1} = y_k + v * sin(theta_k) * dt
        theta_{k+1} = normalize_angle(theta_k + omega * dt)
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import math
import numpy as np

import config as cfg


def normalize_angle(angle: float) -> float:
    """Wrap angle (rad) to [-pi, pi)."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def forward_kinematics(v_l: float, v_r: float, wheelbase: float) -> Tuple[float, float]:
    """Compute robot linear velocity v (m/s) and angular velocity omega (rad/s)."""
    v = 0.5 * (v_l + v_r)
    omega = (v_r - v_l) / wheelbase
    return float(v), float(omega)


def inverse_kinematics(v: float, omega: float, wheelbase: float) -> Tuple[float, float]:
    """Compute left and right wheel linear velocities (v_l, v_r) in m/s."""
    half_l = 0.5 * wheelbase
    v_l = v - omega * half_l
    v_r = v + omega * half_l
    return float(v_l), float(v_r)


def clip_wheel_velocities(
    v_l: float,
    v_r: float,
    wheelbase: float = cfg.ROBOT_WHEELBASE,
    v_min: float = cfg.ROBOT_MIN_SPEED,
    v_max: float = cfg.ROBOT_MAX_SPEED,
    w_max: float = cfg.ROBOT_MAX_YAW_RATE,
) -> Tuple[float, float]:
    """Enforce physical robot velocity bounds (v_min, v_max, w_max) and wheel limits."""
    v, omega = forward_kinematics(v_l, v_r, wheelbase)
    v = float(np.clip(v, v_min, v_max))
    omega = float(np.clip(omega, -w_max, w_max))
    v_l_c, v_r_c = inverse_kinematics(v, omega, wheelbase)
    max_wheel = max(abs(v_max), abs(v_min))
    v_l_c = float(np.clip(v_l_c, -max_wheel, max_wheel))
    v_r_c = float(np.clip(v_r_c, -max_wheel, max_wheel))
    return v_l_c, v_r_c


def non_holonomic_residual(dx: float, dy: float, theta: float) -> float:
    """
    Evaluate lateral slip residual dx*sin(theta) - dy*cos(theta).
    Must be identically 0.0 for ideal non-holonomic rolling without slip.
    """
    return float(dx * math.sin(theta) - dy * math.cos(theta))


def icr_radius(v_l: float, v_r: float, wheelbase: float) -> Optional[float]:
    """
    Instantaneous Center of Rotation radius R = (L/2) * (v_r + v_l) / (v_r - v_l).
    Returns None (infinity) for straight-line motion (v_r == v_l).
    """
    diff = v_r - v_l
    if abs(diff) < 1e-9:
        return None
    return float(0.5 * wheelbase * (v_r + v_l) / diff)


@dataclass
class DifferentialRobot:
    """2D Differential Drive Robot state, kinematics, footprint, and battery tracker."""

    x: float = cfg.DEFAULT_ROBOT_POSE[0]
    y: float = cfg.DEFAULT_ROBOT_POSE[1]
    theta: float = cfg.DEFAULT_ROBOT_POSE[2]
    wheelbase: float = cfg.ROBOT_WHEELBASE
    length: float = cfg.ROBOT_LENGTH
    width: float = cfg.ROBOT_WIDTH
    radius: float = cfg.ROBOT_RADIUS

    v_l: float = 0.0
    v_r: float = 0.0
    v: float = 0.0
    omega: float = 0.0

    battery_pct: float = cfg.BATTERY_MAX
    carrying_food: bool = False
    is_charging: bool = False

    trail: List[Tuple[float, float]] = field(default_factory=list)
    max_trail_len: int = cfg.ROBOT_TRAIL_MAX_LEN

    KIND = "DIFF"
    FRONT_OFFSET = 0.0      # mũi robot trùng trục x_R

    def __post_init__(self) -> None:
        self.theta = normalize_angle(self.theta)
        self.trail.append((self.x, self.y))

    # --- Giao diện chung với OmniRobot ---------------------------------
    @property
    def vel_world(self) -> Tuple[float, float]:
        return (self.v * math.cos(self.theta), self.v * math.sin(self.theta))

    @property
    def vel3(self) -> Tuple[float, float, float]:
        """(v_x, v_y, ω) trong hệ thế giới."""
        vx, vy = self.vel_world
        return (vx, vy, self.omega)

    @property
    def front_angle(self) -> float:
        return self.theta

    @property
    def heading(self) -> float:
        return self.theta

    @property
    def wheel_speeds(self) -> Tuple[float, ...]:
        return (self.v_l, self.v_r)

    def save_velocity_state(self) -> tuple:
        return (self.v_l, self.v_r, self.v, self.omega)

    def restore_velocity_state(self, st: tuple) -> None:
        self.v_l, self.v_r, self.v, self.omega = st

    def set_velocity_world(self, vx: float, vy: float, omega: float, dt: Optional[float] = None) -> None:
        """Robot vi sai chỉ đi được theo hướng mũi: lấy hình chiếu của (v_x, v_y) lên hướng θ."""
        v = vx * math.cos(self.theta) + vy * math.sin(self.theta)
        self.set_velocity_vw(v, omega, dt=dt)

    def set_velocity_body(self, v_fwd: float, v_left: float, omega: float, dt: Optional[float] = None) -> None:
        """Lái tay: tiến/lùi + quay (không đi ngang được)."""
        self.set_velocity_vw(v_fwd, omega, dt=dt)

    @property
    def pose(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.theta)

    @property
    def position(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def circumradius(self) -> float:
        return 0.5 * math.hypot(self.length, self.width)

    def set_velocity_vw(
        self,
        v_cmd: float,
        omega_cmd: float,
        dt: Optional[float] = None,
    ) -> Tuple[float, float]:
        """
        Set desired (v, omega) via inverse kinematics with physical actuator bounds.
        If `dt` is provided, also enforces physical acceleration slew limits (a_max, dw_max).
        """
        v_t = float(np.clip(v_cmd, cfg.ROBOT_MIN_SPEED, cfg.ROBOT_MAX_SPEED))
        w_t = float(np.clip(omega_cmd, -cfg.ROBOT_MAX_YAW_RATE, cfg.ROBOT_MAX_YAW_RATE))
        if dt is not None and dt > 0.0:
            dv_max = cfg.ROBOT_MAX_ACCEL * dt
            dw_max = cfg.ROBOT_MAX_DYAW_RATE * dt
            v_t = float(np.clip(v_t, self.v - dv_max, self.v + dv_max))
            w_t = float(np.clip(w_t, self.omega - dw_max, self.omega + dw_max))

            # Convex projection onto wheel-speed diamond preserves BOTH wheel limits AND 1-step V_d!
            max_w = max(abs(cfg.ROBOT_MAX_SPEED), abs(cfg.ROBOT_MIN_SPEED))
            vl0, vr0 = inverse_kinematics(self.v, self.omega, self.wheelbase)
            vlt, vrt = inverse_kinematics(v_t, w_t, self.wheelbase)
            lam = 1.0
            for u0, ut in ((vl0, vlt), (vr0, vrt)):
                du = ut - u0
                if ut > max_w and du > 1e-12:
                    lam = min(lam, max(0.0, (max_w - u0) / du))
                elif ut < -max_w and du < -1e-12:
                    lam = min(lam, max(0.0, (-max_w - u0) / du))
            v_t = self.v + lam * (v_t - self.v)
            w_t = self.omega + lam * (w_t - self.omega)

        v_l, v_r = inverse_kinematics(v_t, w_t, self.wheelbase)
        self.v_l, self.v_r = clip_wheel_velocities(v_l, v_r, self.wheelbase)
        self.v, self.omega = forward_kinematics(self.v_l, self.v_r, self.wheelbase)
        return self.v_l, self.v_r

    def set_wheel_velocities(self, v_l: float, v_r: float) -> None:
        """Directly set wheel linear velocities (m/s) within physical bounds."""
        self.v_l, self.v_r = clip_wheel_velocities(v_l, v_r, self.wheelbase)
        self.v, self.omega = forward_kinematics(self.v_l, self.v_r, self.wheelbase)

    def step(self, dt: float) -> Tuple[float, float, float]:
        """
        Advance robot pose by dt using course Euler integration and update battery.
        Returns displacement (dx, dy, dtheta).
        """
        self.v, self.omega = forward_kinematics(self.v_l, self.v_r, self.wheelbase)
        if self.battery_pct <= 0.0 and not self.is_charging:
            self.set_velocity_vw(0.0, 0.0, dt=dt)

        dx = self.v * math.cos(self.theta) * dt
        dy = self.v * math.sin(self.theta) * dt
        dtheta = self.omega * dt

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
                + cfg.BATTERY_MOTION_V_DRAIN * abs(self.v)
                + cfg.BATTERY_MOTION_W_DRAIN * abs(self.omega)
                + (cfg.BATTERY_CARRY_DRAIN if self.carrying_food else 0.0)
            )
            self.battery_pct = max(0.0, self.battery_pct - drain * dt)

    def stop(self) -> None:
        self.v_l = 0.0
        self.v_r = 0.0
        self.v = 0.0
        self.omega = 0.0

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
        """Return 4 world-frame chassis corners as shape (4, 2) array."""
        hl = 0.5 * self.length
        hw = 0.5 * self.width
        local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
        c, s = math.cos(self.theta), math.sin(self.theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return (rot @ local.T).T + np.array([self.x, self.y], dtype=np.float64)
