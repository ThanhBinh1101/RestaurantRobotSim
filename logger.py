"""
logger.py — Simulation Telemetry & Performance Metrics Recorder for BTL Reports.

Tracks completion time, total distance, velocity smoothness (RMS delta-v and
delta-omega), LiDAR near-miss events, ground-truth collisions (QA audit),
re-planning count, and global planner statistics (nodes expanded & time).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import csv
import math

import config as cfg


@dataclass
class MissionRecord:
    algorithm: str
    start_time: float
    end_time: float = 0.0
    distance_m: float = 0.0
    nodes_expanded: int = 0
    planning_time_ms: float = 0.0
    replan_count: int = 0
    near_miss_count: int = 0
    collision_count: int = 0
    dv_sq_sum: float = 0.0
    dw_sq_sum: float = 0.0
    samples: int = 0
    completed: bool = False

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    @property
    def rms_dv(self) -> float:
        return math.sqrt(self.dv_sq_sum / max(1, self.samples))

    @property
    def rms_dw(self) -> float:
        return math.sqrt(self.dw_sq_sum / max(1, self.samples))


class SimulationLogger:
    """Lightweight real-time metrics tracker with CSV export support."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_distance_m: float = 0.0
        self.near_miss_count: int = 0
        self.collision_count: int = 0
        self.replan_count: int = 0
        self.completed_missions: List[MissionRecord] = []
        self._active: Optional[MissionRecord] = None

        self._prev_v: float = 0.0
        self._prev_vx: float = 0.0
        self._prev_vy: float = 0.0
        self._prev_w: float = 0.0
        self._in_near_miss: bool = False
        self._in_collision: bool = False
        self._dv_sq_total: float = 0.0
        self._dw_sq_total: float = 0.0
        self._sample_count: int = 0

    def start_mission(
        self,
        algorithm: str,
        sim_time: float,
        nodes_expanded: int,
        planning_time_ms: float,
    ) -> None:
        self._active = MissionRecord(
            algorithm=algorithm,
            start_time=sim_time,
            end_time=sim_time,
            nodes_expanded=nodes_expanded,
            planning_time_ms=planning_time_ms,
        )

    def record_step(
        self,
        sim_time: float,
        dt: float,
        dx: float,
        dy: float,
        v: float,
        omega: float,
        min_lidar_range: float,
        collided_truth: bool,
        replanned: bool,
        vx_r: Optional[float] = None,
        vy_r: Optional[float] = None,
    ) -> None:
        step_dist = math.hypot(dx, dy)
        self.total_distance_m += step_dist

        if vx_r is not None and vy_r is not None:
            # Exact 2D translational acceleration norm (captures lateral acceleration for Omni; equals |dv/dt| for Diff!)
            dv = math.hypot(vx_r - self._prev_vx, vy_r - self._prev_vy) / max(dt, 1e-6)
            self._prev_vx = float(vx_r)
            self._prev_vy = float(vy_r)
        else:
            dv = (v - self._prev_v) / max(dt, 1e-6)
        dw = (omega - self._prev_w) / max(dt, 1e-6)
        self._prev_v = v
        self._prev_w = omega
        self._dv_sq_total += dv * dv
        self._dw_sq_total += dw * dw
        self._sample_count += 1

        enter_thresh = cfg.ROBOT_RADIUS + cfg.NEAR_MISS_MARGIN
        exit_thresh = enter_thresh + 0.04  # Hysteresis against 0.02 m LiDAR Gaussian noise chatter
        if not self._in_near_miss and min_lidar_range < enter_thresh:
            self.near_miss_count += 1
            if self._active is not None:
                self._active.near_miss_count += 1
            self._in_near_miss = True
        elif self._in_near_miss and min_lidar_range > exit_thresh:
            self._in_near_miss = False

        if collided_truth and not self._in_collision:
            self.collision_count += 1
            if self._active is not None:
                self._active.collision_count += 1
        self._in_collision = collided_truth

        if replanned:
            self.replan_count += 1
            if self._active is not None:
                self._active.replan_count += 1

        if self._active is not None:
            self._active.end_time = sim_time
            self._active.distance_m += step_dist
            self._active.dv_sq_sum += dv * dv
            self._active.dw_sq_sum += dw * dw
            self._active.samples += 1

    def finish_mission(self, sim_time: float) -> Optional[MissionRecord]:
        if self._active is None:
            return None
        self._active.end_time = sim_time
        self._active.completed = True
        rec = self._active
        self.completed_missions.append(rec)
        self._active = None
        return rec

    @property
    def overall_rms_dv(self) -> float:
        return math.sqrt(self._dv_sq_total / max(1, self._sample_count))

    @property
    def overall_rms_dw(self) -> float:
        return math.sqrt(self._dw_sq_total / max(1, self._sample_count))

    def export_missions_csv(self, filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with filepath.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "algorithm", "duration_s", "distance_m", "nodes_expanded",
                "planning_time_ms", "replan_count", "near_miss_count",
                "collision_count", "rms_dv", "rms_dw", "completed",
            ])
            for m in self.completed_missions:
                writer.writerow([
                    m.algorithm,
                    f"{m.duration_s:.3f}",
                    f"{m.distance_m:.3f}",
                    m.nodes_expanded,
                    f"{m.planning_time_ms:.3f}",
                    m.replan_count,
                    m.near_miss_count,
                    m.collision_count,
                    f"{m.rms_dv:.4f}",
                    f"{m.rms_dw:.4f}",
                    m.completed,
                ])
