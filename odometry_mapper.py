"""
odometry_mapper.py — Pre-Service Full-Restaurant Initial Map Builder (Robot 1 Odometry + LiDAR).

Workflow before restaurant service opens:
  1. WAIT_FOR_SCAN : Occupancy grid starts completely blank (P = 0.5 unknown).
                     User clicks [QUÉT BẢN ĐỒ BAN ĐẦU (R1 ODOMETRY)] to launch R1.
  2. SCANNING      : R1 autonomously traverses all 19 full-coverage waypoints spanning every
                     navigable room (Charging S1-S5, Bar, VIP 1 all corners, West B1-B6,
                     VIP 2 all corners, Entrance & Reception, Center B7-B12, Outdoor Patio P1-P3)
                     using A*/Dijkstra + Lookahead + LiDAR-only DWA (both DIFF and OMNI!).
                     The Occupancy Grid (`occ_grid`) is built EXCLUSIVELY from R1's Wheel-Encoder
                     Odometry pose (x_hat, y_hat, theta_hat) + R1's 360-deg LiDAR polar readings.
  3. SCAN_COMPLETE : Full restaurant map (~98-100% of scannable area) is built and locked!
                     User inspects the finished map and clicks [CHẠY MÔ PHỎNG PHỤC VỤ] to open!
  4. SERVICE       : Normal 5-robot Hoi An restaurant service using the scanned map.

STRICT SENSOR ISOLATION: Zero imports of `environment.py` and zero ground-truth human access.
"""

from typing import List, Optional, Tuple
import math
import numpy as np

import config as cfg
from costmap import LidarOccupancyGrid
from robot_agent import RobotAgent


class InitialMapScanner:
    """State machine orchestrating R1's initial Odometry + LiDAR full-restaurant map build."""

    WAIT_FOR_SCAN = "WAIT_FOR_SCAN"
    SCANNING = "SCANNING"
    SCAN_COMPLETE = "SCAN_COMPLETE"
    SERVICE = "SERVICE"

    def __init__(
        self,
        r1_agent: RobotAgent,
        occ_grid: LidarOccupancyGrid,
        waypoints: Tuple[Tuple[str, Tuple[float, float]], ...] = cfg.MAPPING_R1_TOUR_WAYPOINTS,
    ) -> None:
        self.r1 = r1_agent
        self.occ_grid = occ_grid
        self.waypoints: List[Tuple[str, Tuple[float, float]]] = list(waypoints)

        self.phase: str = self.WAIT_FOR_SCAN
        self.wp_idx: int = 0
        self.speed_mult: int = cfg.MAPPING_DEFAULT_SPEED_MULT
        self.scan_time_s: float = 0.0
        self.scan_distance_m: float = 0.0
        self.peak_odom_error_m: float = 0.0
        self.final_coverage_pct: float = 0.0
        self.pure_map_view: bool = False  # Toggle [B] to view crisp full-contrast Occupancy Grid

    @property
    def is_pre_service(self) -> bool:
        return self.phase != self.SERVICE

    @property
    def current_zone_name(self) -> str:
        if 0 <= self.wp_idx < len(self.waypoints):
            return self.waypoints[self.wp_idx][0]
        return "Hoàn tất"

    @property
    def total_waypoints(self) -> int:
        return len(self.waypoints)

    @property
    def coverage_pct(self) -> float:
        return self.occ_grid.get_scannable_coverage_pct()

    def reset_to_wait(self) -> None:
        """Reset Occupancy Grid to blank (0%) & park R1 at Kitchen Pickup awaiting [QUÉT MAP]."""
        self.occ_grid.reset()
        self.r1.reset()
        self.r1.robot.reset(*self.r1.start_pose)
        self.r1.robot.reset_odometry(*self.r1.start_pose, seed=cfg.ODOM_DEFAULT_SEED)
        self.phase = self.WAIT_FOR_SCAN
        self.wp_idx = 0
        self.scan_time_s = 0.0
        self.scan_distance_m = 0.0
        self.peak_odom_error_m = 0.0
        self.final_coverage_pct = 0.0
        self.pure_map_view = False
        self.r1.navigator.last_status = "Chờ bấm [QUÉT BẢN ĐỒ] để R1 chạy Odometry vẽ map"

    def start_scan(self, sim_time: float = 0.0) -> str:
        """Start R1's autonomous Odometry + LiDAR full-restaurant mapping tour from scratch."""
        self.occ_grid.reset()
        self.r1.set_mode("AUTO", sim_time=sim_time)
        self.r1.robot.reset(*self.r1.start_pose)
        self.r1.robot.reset_odometry(*self.r1.start_pose, seed=cfg.ODOM_DEFAULT_SEED)
        self.r1.logger.reset()
        self.r1.navigator.reset()
        self.phase = self.SCANNING
        self.wp_idx = 0
        self.scan_time_s = 0.0
        self.scan_distance_m = 0.0
        self.peak_odom_error_m = 0.0
        self.final_coverage_pct = 0.0
        self._plan_current_waypoint(sim_time)
        return f"Bắt đầu quét bản đồ nhà hàng bằng R1 ({self.r1.robot_type} + Odometry + LiDAR)!"

    def cycle_speed(self) -> int:
        order = (1, 2, 3, 5)
        idx = order.index(self.speed_mult) if self.speed_mult in order else 2
        self.speed_mult = order[(idx + 1) % len(order)]
        return self.speed_mult

    def complete_and_open_service(self) -> str:
        """Transition cleanly from SCAN_COMPLETE (or skip) into full 5-robot restaurant service."""
        self.phase = self.SERVICE
        self.pure_map_view = False
        self.r1.robot.battery_pct = cfg.BATTERY_MAX
        self.r1.robot.total_battery_consumed_pct = 0.0
        self.r1.logger.reset()
        self.r1.state = "IDLE"
        self.r1.navigator.clear_goal()
        self.r1.navigator.last_status = "Bản đồ sẵn sàng — Phục vụ!"
        cov = self.coverage_pct
        if cov >= 1.0:
            return f"Mở cửa nhà hàng! Đã nạp bản đồ quét ({cov:.1f}%) — Bật AutoSim 5 Robot!"
        return "Mở cửa nhà hàng ngay (bỏ qua quét trước) — 5 Robot sẽ quét LiDAR trong lúc phục vụ!"

    def _plan_current_waypoint(self, sim_time: float) -> bool:
        if self.wp_idx >= len(self.waypoints):
            return False
        z_name, tgt_xy = self.waypoints[self.wp_idx]
        res = self.r1._plan_to(tgt_xy, sim_time=sim_time, use_local_costmap=False)
        if res.success:
            self.r1.state = "NAVIGATING"
            self.r1.navigator.last_status = f"Quét Map ({self.wp_idx + 1}/{len(self.waypoints)}): {z_name}"
            return True
        return False

    def _update_occ_grid_from_r1_odometry(self) -> None:
        """Project R1's latest LiDAR polar scan through R1's Wheel-Encoder Odometry pose onto occ_grid."""
        scan = self.r1.last_scan
        if scan is None:
            return
        ox, oy, oth = self.r1.robot.odom_pose
        # Exact robot-frame beam angles recovered from scan (theta-invariant polar reading)
        rel_ang = (scan.angles_world - scan.theta + math.pi) % (2.0 * math.pi) - math.pi
        self.occ_grid.update_from_odometry(ox, oy, oth, rel_ang, scan.ranges, scan.hit_mask)

    def step_scan_tick(
        self,
        dt: float,
        sim_time: float,
        static_aabbs: np.ndarray,
        peer_circles: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """
        Advance one fixed physics/Odometry/LiDAR mapping tick for R1 ONLY (no customers yet!).
        Returns a Vietnamese completion toast once the entire restaurant is mapped.
        """
        if self.phase != self.SCANNING:
            return None

        # 1. Scan 360-deg LiDAR from R1's physical position (seeing static restaurant + parked R2-R5)
        r = self.r1.robot
        scan = self.r1.lidar.scan(r.x, r.y, r.theta, static_aabbs, peer_circles)
        self.r1.last_scan = scan

        # 2. Build Occupancy Grid STRICTLY using R1's Wheel-Encoder Odometry pose + polar LiDAR!
        self._update_occ_grid_from_r1_odometry()

        # 3. Check current waypoint arrival (smooth continuous chaining so R1 glides room-to-room!)
        if self.wp_idx < len(self.waypoints):
            _, tgt_xy = self.waypoints[self.wp_idx]
            d_wp = math.hypot(r.x - tgt_xy[0], r.y - tgt_xy[1])
            tol = cfg.GOAL_TOLERANCE if self.wp_idx == len(self.waypoints) - 1 else cfg.MAPPING_WAYPOINT_TOL
            if d_wp <= tol or self.r1.navigator.goal is None:
                self.wp_idx += 1
                if self.wp_idx >= len(self.waypoints):
                    # Tour finished! Brake cleanly & lock finished map for user review
                    if self.r1.robot_type == cfg.ROBOT_TYPE_OMNI:
                        r.set_velocity_omni(0.0, 0.0, 0.0)
                    else:
                        r.set_velocity_vw(0.0, 0.0)
                    self.r1.state = "IDLE"
                    self.r1.navigator.clear_goal()
                    self.final_coverage_pct = self.coverage_pct
                    self.phase = self.SCAN_COMPLETE
                    self.r1.navigator.last_status = f"Quét xong {self.final_coverage_pct:.1f}% bản đồ!"
                    return (
                        f"HOÀN TẤT QUÉT BẢN ĐỒ ({self.final_coverage_pct:.1f}% | "
                        f"Odom sai số {r.odom_error_m:.2f}m) — Bấm [CHẠY MÔ PHỎNG] để mở quán!"
                    )
                self._plan_current_waypoint(sim_time)

        # 4. Run Global-Local Navigator (A*/Dijkstra + Lookahead + LiDAR-only DWA — DIFF or OMNI!)
        is_omni = (self.r1.robot_type == cfg.ROBOT_TYPE_OMNI)
        nav_info = self.r1.navigator.compute_control(
            pose=r.pose,
            vel=(r.v, r.omega),
            lidar_hits_world=scan.hit_points_world,
            sim_time=sim_time,
            vel_xy=(r.vx_r, r.vy_r) if is_omni else None,
        )
        if is_omni:
            r.set_velocity_omni(nav_info.v_cmd, nav_info.vy_cmd, nav_info.omega_cmd, dt=dt)
        else:
            r.set_velocity_vw(nav_info.v_cmd, nav_info.omega_cmd, dt=dt)

        # Keep battery above 25% during pre-opening mapping calibration so the tour never aborts mid-scan
        if r.battery_pct < 28.0:
            r.battery_pct = 28.0

        dx, dy, _ = r.step(dt)
        self.scan_time_s += dt
        self.scan_distance_m += math.hypot(dx, dy)
        self.peak_odom_error_m = max(self.peak_odom_error_m, r.odom_error_m)
        self.r1.navigator.last_status = f"Quét Map ({min(self.wp_idx + 1, len(self.waypoints))}/{len(self.waypoints)}): {self.current_zone_name}"
        return None
