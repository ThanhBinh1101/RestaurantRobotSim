"""
kinematics.py — 2D Differential Drive & 3-Wheel Omni-Directional Robot Kinematics & Energy Models.

Strictly follows the HCMUTE Mobile Robotics course conventions:
  1. 2D Differential Drive (`Kinematics of 2D differential Robot.pdf`, `Robot.py` BTH1–BTH5):
     - Forward kinematics:  v = (v_l + v_r) / 2,   omega = (v_r - v_l) / L
     - Inverse kinematics:  v_l = v - omega * L/2, v_r = v + omega * L/2
     - Non-holonomic constraint: x_dot * sin(theta) - y_dot * cos(theta) = 0
  2. 3-Wheel Symmetric Omni-Directional Robot (`Kinematics of Omni Robot.pdf`, Eq. 1–6):
     - 3 wheels spaced 120 deg at distance d from center O_R, linear wheel speeds v_1, v_2, v_3:
       Robot frame R_R:
           v_xR  = -0.5 * v_1 - 0.5 * v_2 + v_3
           v_yR  = (sqrt(3)/2) * v_1 - (sqrt(3)/2) * v_2
           omega = (v_1 + v_2 + v_3) / d
       World frame R_0 (Eq. 5–6):
           [v_x, v_y, omega]^T = J(theta) * [v_1, v_2, v_3]^T
           [v_1, v_2, v_3]^T   = J(theta)^(-1) * [v_x, v_y, omega]^T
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

    x: float = cfg.STAGE1_ROBOT_START[0]
    y: float = cfg.STAGE1_ROBOT_START[1]
    theta: float = cfg.STAGE1_ROBOT_START[2]
    wheelbase: float = cfg.ROBOT_WHEELBASE
    length: float = cfg.ROBOT_LENGTH
    width: float = cfg.ROBOT_WIDTH
    radius: float = cfg.ROBOT_RADIUS

    v_l: float = 0.0
    v_r: float = 0.0
    v: float = 0.0
    omega: float = 0.0
    robot_type: str = cfg.ROBOT_TYPE_DIFF

    battery_pct: float = cfg.BATTERY_MAX
    total_battery_consumed_pct: float = 0.0
    carrying_food: bool = False
    is_charging: bool = False

    trail: List[Tuple[float, float]] = field(default_factory=list)
    max_trail_len: int = cfg.ROBOT_TRAIL_MAX_LEN
    # Wheel-Encoder Odometry Dead-Reckoning State (Course Ch. 1 & 3)
    odom_x: float = 0.0
    odom_y: float = 0.0
    odom_theta: float = 0.0
    odom_noise_rel: float = cfg.ODOM_ENC_NOISE_REL
    odom_seed: int = cfg.ODOM_DEFAULT_SEED
    odom_trail: List[Tuple[float, float]] = field(default_factory=list)
    _odom_rng: object = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.theta = normalize_angle(self.theta)
        self.trail.append((self.x, self.y))
        self.reset_odometry(self.x, self.y, self.theta, seed=self.odom_seed)

    def reset_odometry(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        theta: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Reset wheel-encoder Odometry estimate to initial/calibrated pose."""
        self.odom_x = float(self.x if x is None else x)
        self.odom_y = float(self.y if y is None else y)
        self.odom_theta = normalize_angle(self.theta if theta is None else theta)
        if seed is not None:
            self.odom_seed = int(seed)
        self._odom_rng = np.random.default_rng(self.odom_seed)
        self.odom_trail = [(self.odom_x, self.odom_y)]

    @property
    def odom_pose(self) -> Tuple[float, float, float]:
        return (self.odom_x, self.odom_y, self.odom_theta)

    @property
    def odom_position(self) -> Tuple[float, float]:
        return (self.odom_x, self.odom_y)

    @property
    def odom_error_m(self) -> float:
        return float(math.hypot(self.odom_x - self.x, self.odom_y - self.y))

    @property
    def odom_heading_err_deg(self) -> float:
        return float(abs(math.degrees(normalize_angle(self.odom_theta - self.theta))))

    @property
    def vx_r(self) -> float:
        return float(self.v)

    @property
    def vy_r(self) -> float:
        return 0.0

    @property
    def vx_w(self) -> float:
        return float(self.v * math.cos(self.theta))

    @property
    def vy_w(self) -> float:
        return float(self.v * math.sin(self.theta))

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

        # Update Differential-Drive Wheel-Encoder Odometry (Midpoint dead-reckoning):
        #   ds_L = v_L_enc * dt, ds_R = v_R_enc * dt
        #   ds = (ds_L + ds_R)/2, dth = (ds_R - ds_L)/L
        #   x_hat += ds * cos(th_hat + 0.5*dth), y_hat += ds * sin(th_hat + 0.5*dth)
        v_l_enc = self.v_l
        v_r_enc = self.v_r
        if self.odom_noise_rel > 0.0 and self._odom_rng is not None:
            if abs(self.v_l) > 1e-4:
                v_l_enc += float(self._odom_rng.normal(0.0, self.odom_noise_rel * abs(self.v_l)))
            if abs(self.v_r) > 1e-4:
                v_r_enc += float(self._odom_rng.normal(0.0, self.odom_noise_rel * abs(self.v_r)))
        ds_l = v_l_enc * dt
        ds_r = v_r_enc * dt
        ds = 0.5 * (ds_l + ds_r)
        dth_o = (ds_r - ds_l) / self.wheelbase
        th_mid = self.odom_theta + 0.5 * dth_o
        self.odom_x += ds * math.cos(th_mid)
        self.odom_y += ds * math.sin(th_mid)
        self.odom_theta = normalize_angle(self.odom_theta + dth_o)
        if not self.odom_trail or math.hypot(self.odom_x - self.odom_trail[-1][0], self.odom_y - self.odom_trail[-1][1]) >= cfg.ROBOT_TRAIL_MIN_STEP:
            self.odom_trail.append((self.odom_x, self.odom_y))
            if len(self.odom_trail) > cfg.ODOM_TRAIL_MAX_LEN:
                self.odom_trail.pop(0)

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
            drain_step = drain * dt
            actual_used = min(self.battery_pct, drain_step)
            self.total_battery_consumed_pct += actual_used
            self.battery_pct = max(0.0, self.battery_pct - drain_step)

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
        self.total_battery_consumed_pct = 0.0
        self.carrying_food = False
        self.is_charging = False
        self.trail = [(self.x, self.y)]
        self.reset_odometry(self.x, self.y, self.theta)

    def get_corners(self) -> np.ndarray:
        """Return 4 world-frame chassis corners as shape (4, 2) array."""
        hl = 0.5 * self.length
        hw = 0.5 * self.width
        local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
        c, s = math.cos(self.theta), math.sin(self.theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return (rot @ local.T).T + np.array([self.x, self.y], dtype=np.float64)


# ===========================================================================
# 3-Wheel Symmetric Omni-Directional Robot (`Kinematics of Omni Robot.pdf`)
# ===========================================================================
_SQRT3_HALF: float = 0.5 * math.sqrt(3.0)
_INV_SQRT3: float = 1.0 / math.sqrt(3.0)


def omni_jacobian(theta: float, d: float = cfg.OMNI_WHEEL_DIST) -> np.ndarray:
    """
    Exact 3x3 world-frame forward kinematic Jacobian J(theta) from `Kinematics of Omni Robot.pdf` Eq. (5):
        [vx, vy, omega]^T_{/R0} = J(theta) @ [v1, v2, v3]^T
    """
    c, s = math.cos(theta), math.sin(theta)
    inv_d = 1.0 / float(d)
    return np.array(
        [
            [-0.5 * c - _SQRT3_HALF * s, -0.5 * c + _SQRT3_HALF * s, c],
            [-0.5 * s + _SQRT3_HALF * c, -0.5 * s - _SQRT3_HALF * c, s],
            [inv_d, inv_d, inv_d],
        ],
        dtype=np.float64,
    )


def omni_forward_kinematics_robot(
    v1: float, v2: float, v3: float, d: float = cfg.OMNI_WHEEL_DIST
) -> Tuple[float, float, float]:
    """Forward kinematics in robot frame R_R (Eq. 3, corrected omega = (v1+v2+v3)/d)."""
    vx_r = -0.5 * v1 - 0.5 * v2 + v3
    vy_r = _SQRT3_HALF * v1 - _SQRT3_HALF * v2
    omega = (v1 + v2 + v3) / float(d)
    return float(vx_r), float(vy_r), float(omega)


def omni_forward_kinematics_world(
    v1: float, v2: float, v3: float, theta: float, d: float = cfg.OMNI_WHEEL_DIST
) -> Tuple[float, float, float]:
    """Forward kinematics in world frame R_0 via R_0R(theta) (Eq. 4–5)."""
    vx_r, vy_r, omega = omni_forward_kinematics_robot(v1, v2, v3, d)
    c, s = math.cos(theta), math.sin(theta)
    vx = vx_r * c - vy_r * s
    vy = vx_r * s + vy_r * c
    return float(vx), float(vy), float(omega)


def omni_inverse_kinematics_robot(
    vx_r: float, vy_r: float, omega: float, d: float = cfg.OMNI_WHEEL_DIST
) -> Tuple[float, float, float]:
    """Closed-form exact inverse kinematics in robot frame R_R: [v1, v2, v3]^T = J_R^(-1) [vx_r, vy_r, omega]^T."""
    rot_term = (float(d) / 3.0) * omega
    v1 = (-vx_r / 3.0) + (_INV_SQRT3 * vy_r) + rot_term
    v2 = (-vx_r / 3.0) - (_INV_SQRT3 * vy_r) + rot_term
    v3 = (2.0 * vx_r / 3.0) + rot_term
    return float(v1), float(v2), float(v3)


def omni_inverse_kinematics_world(
    vx: float, vy: float, omega: float, theta: float, d: float = cfg.OMNI_WHEEL_DIST
) -> Tuple[float, float, float]:
    """Exact world-frame inverse kinematics (Eq. 6): [v1, v2, v3]^T = J(theta)^(-1) [vx, vy, omega]^T."""
    c, s = math.cos(theta), math.sin(theta)
    vx_r = vx * c + vy * s
    vy_r = -vx * s + vy * c
    return omni_inverse_kinematics_robot(vx_r, vy_r, omega, d)


@dataclass
class OmniRobot:
    """
    Holonomic 3-Wheel Symmetric Omni-Directional Robot (`Kinematics of Omni Robot.pdf`).
    Duck-type compatible with `DifferentialRobot` (same radius 0.35 m, battery & trail API)
    while supporting omnidirectional translation (vx_r, vy_r) + independent yaw omega.
    """

    x: float = cfg.STAGE1_ROBOT_START[0]
    y: float = cfg.STAGE1_ROBOT_START[1]
    theta: float = cfg.STAGE1_ROBOT_START[2]
    wheel_dist: float = cfg.OMNI_WHEEL_DIST
    radius: float = cfg.ROBOT_RADIUS
    wheelbase: float = cfg.ROBOT_WHEELBASE  # kept for common inspection API

    v1: float = 0.0
    v2: float = 0.0
    v3: float = 0.0
    vx_r: float = 0.0
    vy_r: float = 0.0
    v: float = 0.0          # translational speed norm ||(vx_r, vy_r)|| (m/s)
    omega: float = 0.0
    v_l: float = 0.0        # compatibility mirror
    v_r: float = 0.0        # compatibility mirror
    robot_type: str = cfg.ROBOT_TYPE_OMNI

    battery_pct: float = cfg.BATTERY_MAX
    total_battery_consumed_pct: float = 0.0
    carrying_food: bool = False
    is_charging: bool = False

    trail: List[Tuple[float, float]] = field(default_factory=list)
    max_trail_len: int = cfg.ROBOT_TRAIL_MAX_LEN
    # 3-Wheel Omni Encoder Odometry Dead-Reckoning State (`Kinematics of Omni Robot.pdf` Eq. 3-5)
    odom_x: float = 0.0
    odom_y: float = 0.0
    odom_theta: float = 0.0
    odom_noise_rel: float = cfg.ODOM_ENC_NOISE_REL
    odom_seed: int = cfg.ODOM_DEFAULT_SEED
    odom_trail: List[Tuple[float, float]] = field(default_factory=list)
    _odom_rng: object = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.theta = normalize_angle(self.theta)
        self.trail.append((self.x, self.y))
        self.reset_odometry(self.x, self.y, self.theta, seed=self.odom_seed)

    def reset_odometry(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        theta: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Reset 3-wheel Omni Odometry estimate to initial/calibrated pose."""
        self.odom_x = float(self.x if x is None else x)
        self.odom_y = float(self.y if y is None else y)
        self.odom_theta = normalize_angle(self.theta if theta is None else theta)
        if seed is not None:
            self.odom_seed = int(seed)
        self._odom_rng = np.random.default_rng(self.odom_seed)
        self.odom_trail = [(self.odom_x, self.odom_y)]

    @property
    def odom_pose(self) -> Tuple[float, float, float]:
        return (self.odom_x, self.odom_y, self.odom_theta)

    @property
    def odom_position(self) -> Tuple[float, float]:
        return (self.odom_x, self.odom_y)

    @property
    def odom_error_m(self) -> float:
        return float(math.hypot(self.odom_x - self.x, self.odom_y - self.y))

    @property
    def odom_heading_err_deg(self) -> float:
        return float(abs(math.degrees(normalize_angle(self.odom_theta - self.theta))))

    @property
    def pose(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.theta)

    @property
    def position(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def vx_w(self) -> float:
        return float(self.vx_r * math.cos(self.theta) - self.vy_r * math.sin(self.theta))

    @property
    def vy_w(self) -> float:
        return float(self.vx_r * math.sin(self.theta) + self.vy_r * math.cos(self.theta))

    def set_velocity_omni(
        self,
        vx_r_cmd: float,
        vy_r_cmd: float,
        omega_cmd: float,
        dt: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """
        Command robot-frame holonomic velocity (vx_r, vy_r, omega) via exact inverse kinematics
        with 1-step acceleration-ball slew limits and physical omni-wheel speed bounds.
        """
        vx_t = float(vx_r_cmd)
        vy_t = float(vy_r_cmd)
        spd_t = math.hypot(vx_t, vy_t)
        if spd_t > cfg.OMNI_MAX_SPEED:
            scale = cfg.OMNI_MAX_SPEED / spd_t
            vx_t *= scale
            vy_t *= scale
        w_t = float(np.clip(omega_cmd, -cfg.OMNI_MAX_YAW_RATE, cfg.OMNI_MAX_YAW_RATE))

        if dt is not None and dt > 0.0:
            dv_max = cfg.OMNI_MAX_ACCEL * dt
            dw_max = cfg.OMNI_MAX_DYAW_RATE * dt
            dvx = vx_t - self.vx_r
            dvy = vy_t - self.vy_r
            dnorm = math.hypot(dvx, dvy)
            if dnorm > dv_max and dnorm > 1e-12:
                sc = dv_max / dnorm
                vx_t = self.vx_r + dvx * sc
                vy_t = self.vy_r + dvy * sc
            w_t = float(np.clip(w_t, self.omega - dw_max, self.omega + dw_max))

            # Convex projection onto per-wheel actuator limits preserves 1-step accel ball!
            w0 = omni_inverse_kinematics_robot(self.vx_r, self.vy_r, self.omega, self.wheel_dist)
            wt = omni_inverse_kinematics_robot(vx_t, vy_t, w_t, self.wheel_dist)
            lam = 1.0
            max_w = cfg.OMNI_MAX_WHEEL_SPEED
            for u0, ut in zip(w0, wt):
                du = ut - u0
                if ut > max_w and du > 1e-12:
                    lam = min(lam, max(0.0, (max_w - u0) / du))
                elif ut < -max_w and du < -1e-12:
                    lam = min(lam, max(0.0, (-max_w - u0) / du))
            vx_t = self.vx_r + lam * (vx_t - self.vx_r)
            vy_t = self.vy_r + lam * (vy_t - self.vy_r)
            w_t = self.omega + lam * (w_t - self.omega)

        v1, v2, v3 = omni_inverse_kinematics_robot(vx_t, vy_t, w_t, self.wheel_dist)
        peak = max(abs(v1), abs(v2), abs(v3))
        if peak > cfg.OMNI_MAX_WHEEL_SPEED and peak > 1e-12:
            sc = cfg.OMNI_MAX_WHEEL_SPEED / peak
            v1, v2, v3 = v1 * sc, v2 * sc, v3 * sc
        self.v1, self.v2, self.v3 = float(v1), float(v2), float(v3)
        self.vx_r, self.vy_r, self.omega = omni_forward_kinematics_robot(self.v1, self.v2, self.v3, self.wheel_dist)
        self.v = float(math.hypot(self.vx_r, self.vy_r))
        return self.v1, self.v2, self.v3

    def set_velocity_vw(
        self,
        v_cmd: float,
        omega_cmd: float,
        dt: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Backward-compatible wrapper commanding pure forward/reverse (vx_r=v_cmd, vy_r=0)."""
        self.set_velocity_omni(v_cmd, 0.0, omega_cmd, dt=dt)
        return self.v1, self.v2

    def step(self, dt: float) -> Tuple[float, float, float]:
        """Advance Omni robot pose by dt using exact world-frame forward kinematics (Eq. 4–5)."""
        self.vx_r, self.vy_r, self.omega = omni_forward_kinematics_robot(self.v1, self.v2, self.v3, self.wheel_dist)
        self.v = float(math.hypot(self.vx_r, self.vy_r))
        if self.battery_pct <= 0.0 and not self.is_charging:
            self.set_velocity_omni(0.0, 0.0, 0.0, dt=dt)

        vx_w, vy_w, omega = omni_forward_kinematics_world(self.v1, self.v2, self.v3, self.theta, self.wheel_dist)
        dx = vx_w * dt
        dy = vy_w * dt
        dtheta = omega * dt

        self.x += dx
        self.y += dy
        self.theta = normalize_angle(self.theta + dtheta)

        # Update 3-Wheel Symmetric Omni Encoder Odometry (Eq. 3-5 with midpoint heading):
        v1_e, v2_e, v3_e = self.v1, self.v2, self.v3
        if self.odom_noise_rel > 0.0 and self._odom_rng is not None:
            if abs(v1_e) > 1e-4:
                v1_e += float(self._odom_rng.normal(0.0, self.odom_noise_rel * abs(v1_e)))
            if abs(v2_e) > 1e-4:
                v2_e += float(self._odom_rng.normal(0.0, self.odom_noise_rel * abs(v2_e)))
            if abs(v3_e) > 1e-4:
                v3_e += float(self._odom_rng.normal(0.0, self.odom_noise_rel * abs(v3_e)))
        ovx_r, ovy_r, ow = omni_forward_kinematics_robot(v1_e, v2_e, v3_e, self.wheel_dist)
        th_mid = self.odom_theta + 0.5 * ow * dt
        c_m, s_m = math.cos(th_mid), math.sin(th_mid)
        self.odom_x += (ovx_r * c_m - ovy_r * s_m) * dt
        self.odom_y += (ovx_r * s_m + ovy_r * c_m) * dt
        self.odom_theta = normalize_angle(self.odom_theta + ow * dt)
        if not self.odom_trail or math.hypot(self.odom_x - self.odom_trail[-1][0], self.odom_y - self.odom_trail[-1][1]) >= cfg.ROBOT_TRAIL_MIN_STEP:
            self.odom_trail.append((self.odom_x, self.odom_y))
            if len(self.odom_trail) > cfg.ODOM_TRAIL_MAX_LEN:
                self.odom_trail.pop(0)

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
            drain_step = drain * dt
            actual_used = min(self.battery_pct, drain_step)
            self.total_battery_consumed_pct += actual_used
            self.battery_pct = max(0.0, self.battery_pct - drain_step)

    def stop(self) -> None:
        self.v1 = self.v2 = self.v3 = 0.0
        self.vx_r = self.vy_r = self.v = self.omega = 0.0

    def reset(self, x: float, y: float, theta: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.theta = normalize_angle(theta)
        self.stop()
        self.battery_pct = cfg.BATTERY_MAX
        self.total_battery_consumed_pct = 0.0
        self.carrying_food = False
        self.is_charging = False
        self.trail = [(self.x, self.y)]
        self.reset_odometry(self.x, self.y, self.theta)
