"""
lidar.py — Vectorized Analytical 2D LiDAR Sensor Simulator.

Computes exact ray-AABB (slab method) and ray-circle intersections against
static obstacles and dynamic circular obstacles (pedestrians, other robots),
adds zero-mean Gaussian range noise N(0, sigma^2), and emits ONLY noisy
point-cloud/range readings. Downstream planners NEVER see ground-truth objects.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import math
import numpy as np

import config as cfg


@dataclass(frozen=True)
class LidarScan:
    """Immutable sensor reading emitted by Lidar2D.scan()."""

    origin: Tuple[float, float]
    theta: float
    angles_world: np.ndarray        # (B,) wrapped ray angles in [-pi, pi) (rad)
    ranges: np.ndarray              # (B,) measured ranges (m), max_range on miss
    hit_mask: np.ndarray            # (B,) boolean mask of rays that hit an obstacle
    hit_points_world: np.ndarray    # (N, 2) world coordinates of noisy hit points
    ray_endpoints: np.ndarray       # (B, 2) world endpoints of all beams (for rendering)
    min_range: float                # Minimum measured range across all beams (m)


class Lidar2D:
    """360-degree 2D LiDAR sensor using vectorized NumPy analytical raycasting."""

    def __init__(
        self,
        num_beams: int = cfg.LIDAR_NUM_BEAMS,
        max_range: float = cfg.LIDAR_MAX_RANGE,
        min_range: float = cfg.LIDAR_MIN_RANGE,
        noise_std: float = cfg.LIDAR_NOISE_STD,
        seed: Optional[int] = None,
    ) -> None:
        self.num_beams = int(num_beams)
        self.max_range = float(max_range)
        self.min_range = float(min_range)
        self.noise_std = float(noise_std)
        self._rel_angles = np.linspace(-math.pi, math.pi, self.num_beams, endpoint=False)
        self._rng = np.random.default_rng(seed)
        # Cached bounding-sphere metadata for static AABBs (3x faster range-culled raycasting)
        self._aabb_cache_key: Optional[Tuple[int, Tuple[int, ...]]] = None
        self._aabb_cx: Optional[np.ndarray] = None
        self._aabb_cy: Optional[np.ndarray] = None
        self._aabb_rad: Optional[np.ndarray] = None

    def scan(
        self,
        x: float,
        y: float,
        theta: float,
        static_aabbs: np.ndarray,
        dynamic_circles: Optional[np.ndarray] = None,
    ) -> LidarScan:
        """
        Cast 360-degree rays from (x, y, theta).

        Parameters
        ----------
        static_aabbs : np.ndarray of shape (M, 4) -> [xmin, ymin, xmax, ymax]
        dynamic_circles : np.ndarray of shape (K, 3) -> [cx, cy, radius] or None
        """
        angles_w = (theta + self._rel_angles + math.pi) % (2.0 * math.pi) - math.pi
        dx = np.cos(angles_w)  # (B,)
        dy = np.sin(angles_w)  # (B,)

        best_t = np.full(self.num_beams, self.max_range, dtype=np.float64)

        # 1. Exact vectorized ray vs AABB slab intersection (pre-culled to max_range bounding spheres!)
        if static_aabbs is not None and len(static_aabbs) > 0:
            key = (id(static_aabbs), static_aabbs.shape)
            if self._aabb_cache_key != key:
                self._aabb_cache_key = key
                self._aabb_cx = 0.5 * (static_aabbs[:, 0] + static_aabbs[:, 2])
                self._aabb_cy = 0.5 * (static_aabbs[:, 1] + static_aabbs[:, 3])
                hw = 0.5 * (static_aabbs[:, 2] - static_aabbs[:, 0])
                hh = 0.5 * (static_aabbs[:, 3] - static_aabbs[:, 1])
                self._aabb_rad = np.hypot(hw, hh) + self.max_range
            assert self._aabb_cx is not None and self._aabb_cy is not None and self._aabb_rad is not None
            d2_box = (self._aabb_cx - x) ** 2 + (self._aabb_cy - y) ** 2
            near_mask = d2_box <= (self._aabb_rad * self._aabb_rad)
            if np.any(near_mask):
                t_aabb = self._raycast_aabbs(x, y, dx, dy, static_aabbs[near_mask])
                best_t = np.minimum(best_t, t_aabb)

        # 2. Exact vectorized ray vs circle intersection (pedestrians, other robots)
        if dynamic_circles is not None and len(dynamic_circles) > 0:
            t_circ = self._raycast_circles(x, y, dx, dy, dynamic_circles)
            best_t = np.minimum(best_t, t_circ)

        hit_mask = best_t < (self.max_range - 1e-9)

        # 3. Apply realistic Gaussian range noise and unconditionally enforce [min_range, max_range]
        noisy_ranges = best_t.copy()
        if np.any(hit_mask):
            if self.noise_std > 0.0:
                noise = self._rng.normal(0.0, self.noise_std, size=int(np.sum(hit_mask)))
                noisy_ranges[hit_mask] = best_t[hit_mask] + noise
            noisy_ranges[hit_mask] = np.clip(noisy_ranges[hit_mask], self.min_range, self.max_range)

        end_x = x + noisy_ranges * dx
        end_y = y + noisy_ranges * dy
        ray_endpoints = np.column_stack((end_x, end_y))
        hit_points = ray_endpoints[hit_mask]
        min_r = float(np.min(noisy_ranges)) if self.num_beams > 0 else self.max_range

        return LidarScan(
            origin=(float(x), float(y)),
            theta=float(theta),
            angles_world=angles_w,
            ranges=noisy_ranges,
            hit_mask=hit_mask,
            hit_points_world=hit_points,
            ray_endpoints=ray_endpoints,
            min_range=min_r,
        )

    def _raycast_aabbs(
        self,
        ox: float,
        oy: float,
        dx: np.ndarray,
        dy: np.ndarray,
        aabbs: np.ndarray,
    ) -> np.ndarray:
        """Vectorized Kay-Kajiya slab method: (B, 1) rays vs (1, M) boxes."""
        eps = 1e-12
        safe_dx = np.where(np.abs(dx) < eps, np.where(dx >= 0, eps, -eps), dx)[:, None]
        safe_dy = np.where(np.abs(dy) < eps, np.where(dy >= 0, eps, -eps), dy)[:, None]

        inv_dx = 1.0 / safe_dx
        inv_dy = 1.0 / safe_dy

        xmin = aabbs[None, :, 0]
        ymin = aabbs[None, :, 1]
        xmax = aabbs[None, :, 2]
        ymax = aabbs[None, :, 3]

        tx1 = (xmin - ox) * inv_dx
        tx2 = (xmax - ox) * inv_dx
        tmin_x = np.minimum(tx1, tx2)
        tmax_x = np.maximum(tx1, tx2)

        ty1 = (ymin - oy) * inv_dy
        ty2 = (ymax - oy) * inv_dy
        tmin_y = np.minimum(ty1, ty2)
        tmax_y = np.maximum(ty1, ty2)

        t_enter = np.maximum(tmin_x, tmin_y)
        t_exit = np.minimum(tmax_x, tmax_y)

        # If ray origin lies inside AABB (t_enter < 0 <= t_exit), hit distance is 0.0 (not far exit wall)
        inside = (t_enter < 0.0) & (t_exit >= 0.0)
        t_hit = np.where(inside, 0.0, t_enter)
        valid = (t_exit >= np.maximum(t_enter, 0.0)) & (t_hit >= 0.0) & (t_hit < self.max_range)
        t_valid = np.where(valid, t_hit, self.max_range)
        return np.min(t_valid, axis=1)

    def _raycast_circles(
        self,
        ox: float,
        oy: float,
        dx: np.ndarray,
        dy: np.ndarray,
        circles: np.ndarray,
    ) -> np.ndarray:
        """Vectorized analytical ray-circle intersection: (B, 1) rays vs (1, K) circles."""
        fx = ox - circles[None, :, 0]       # (1, K)
        fy = oy - circles[None, :, 1]       # (1, K)
        r = circles[None, :, 2]             # (1, K)

        b = fx * dx[:, None] + fy * dy[:, None]
        c = fx * fx + fy * fy - r * r
        disc = b * b - c

        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t1 = -b - sqrt_disc
        t2 = -b + sqrt_disc

        # If origin lies inside circle (t1 < 0 <= t2), hit distance is 0.0 (not far exit boundary)
        inside = (t1 < 0.0) & (t2 >= 0.0)
        t_hit = np.where(inside, 0.0, t1)
        valid = (disc >= 0.0) & (t_hit >= 0.0) & (t_hit < self.max_range)
        t_valid = np.where(valid, t_hit, self.max_range)
        return np.min(t_valid, axis=1)


def world_to_robot_frame(points_world: np.ndarray, x: float, y: float, theta: float) -> np.ndarray:
    """Transform (N, 2) world-frame LiDAR hits into robot ego frame (+x forward)."""
    if points_world.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    shifted = points_world - np.array([x, y], dtype=np.float64)
    c, s = math.cos(-theta), math.sin(-theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return shifted @ rot.T
