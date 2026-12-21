"""
localization.py — Định vị robot: odometry có nhiễu + bộ lọc hạt MCL (Monte Carlo Localization).

Robot KHÔNG biết vị trí thật của mình. Mỗi chu kỳ nó chỉ có:
  1. Odometry từ encoder bánh xe (qua động học thuận): độ dời trong hệ robot (Δx_R, Δy_R) và góc quay Δθ,
     có nhiễu ngẫu nhiên và sai lệch hệ thống (bán kính bánh đo sai)
     -> nếu chỉ cộng dồn (dead reckoning) thì sai số tăng dần.
     Robot omni có cả Δx_R, Δy_R; robot vi sai chỉ có Δx_R (Δy_R = 0).
  2. Một lần quét LiDAR (khoảng cách theo từng tia, đo trong hệ toạ độ robot).

MCL ước lượng tư thế (x, y, θ) bằng N hạt, mỗi hạt là một giả thuyết tư thế:
  - Dự đoán (mô hình chuyển động odometry), với Δs = |(Δx_R, Δy_R)|:
        Δx_i = Δx_đo + N(0, σ_s),  Δy_i = Δy_đo + N(0, σ_s),   σ_s = α1·|Δs| + α2·|Δθ|
        Δθ_i = Δθ_đo + N(0, α3·|Δθ| + α4·|Δs|)
        [x_i, y_i] += R(θ_i + Δθ_i/2)·[Δx_i, Δy_i],   θ_i += Δθ_i
  - Cập nhật (mô hình đo likelihood field trên bản đồ tĩnh đã biết):
        điểm cuối tia k theo hạt i: p_ik = (x_i, y_i) + r_k·[cos(θ_i + φ_k), sin(θ_i + φ_k)]
        d_ik = khoảng cách từ p_ik tới vật cản tĩnh gần nhất (tra bảng dựng sẵn)
        log w_i = Σ_k log( z_hit·exp(-d_ik² / 2σ²) + z_rand )
    z_rand giữ cho tia chạm người / robot khác (không có trong bản đồ) không làm hỏng ước lượng.
  - Lấy mẫu lại (low-variance resampling) khi số hạt hiệu dụng N_eff = 1 / Σ w_i² < N/2.
  - Tư thế ước lượng = trung bình có trọng số của các hạt (θ lấy trung bình vòng tròn).

Bộ điều hướng (A*/Dijkstra, DWA) và bản đồ LiDAR đều dùng tư thế ước lượng này.
"""

from typing import Dict, Optional, Tuple
import math
import numpy as np

import config as cfg
from kinematics import normalize_angle


class LikelihoodField:
    """Bảng khoảng cách tới vật cản tĩnh gần nhất (dựng một lần cho mỗi bản đồ)."""

    _cache: Dict[Tuple[int, ...], "LikelihoodField"] = {}

    def __init__(self, static_aabbs: np.ndarray, resolution: float = cfg.LOC_FIELD_RES) -> None:
        self.res = float(resolution)
        self.nx = int(math.ceil(cfg.MAP_WIDTH / self.res))
        self.ny = int(math.ceil(cfg.MAP_HEIGHT / self.res))
        xs = (np.arange(self.nx) + 0.5) * self.res
        ys = (np.arange(self.ny) + 0.5) * self.res
        gx = xs[:, None]
        gy = ys[None, :]
        dist = np.full((self.nx, self.ny), cfg.LOC_FIELD_MAX_DIST, dtype=np.float64)
        for xmin, ymin, xmax, ymax in np.asarray(static_aabbs, dtype=np.float64):
            ddx = np.maximum(np.maximum(xmin - gx, 0.0), gx - xmax)
            ddy = np.maximum(np.maximum(ymin - gy, 0.0), gy - ymax)
            np.minimum(dist, np.hypot(ddx, ddy), out=dist)
        self.dist = dist

    @classmethod
    def for_aabbs(cls, static_aabbs: np.ndarray) -> "LikelihoodField":
        arr = np.ascontiguousarray(static_aabbs, dtype=np.float64)
        key = (arr.shape[0], hash(arr.tobytes()))
        if key not in cls._cache:
            cls._cache[key] = cls(arr)
        return cls._cache[key]

    def lookup(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ix = np.floor(x / self.res).astype(np.int64)
        iy = np.floor(y / self.res).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        out = np.full(x.shape, cfg.LOC_FIELD_MAX_DIST, dtype=np.float64)
        out[inside] = self.dist[ix[inside], iy[inside]]
        return out


class MCLLocalizer:
    """Odometry (dead reckoning) + bộ lọc hạt MCL cho một robot."""

    def __init__(
        self,
        field: LikelihoodField,
        rel_angles: np.ndarray,
        init_pose: Tuple[float, float, float],
        seed: Optional[int] = None,
        num_particles: int = cfg.LOC_NUM_PARTICLES,
    ) -> None:
        self.field = field
        self.rel_angles = np.asarray(rel_angles, dtype=np.float64)
        self.beam_idx = np.arange(0, len(self.rel_angles), cfg.LOC_BEAM_STRIDE)
        self.n = int(num_particles)
        self.rng = np.random.default_rng(seed)
        self.reset(init_pose)

    # ------------------------------------------------------------------
    def reset(self, pose: Tuple[float, float, float]) -> None:
        """Đặt lại khi biết chắc vị trí (robot được đặt vào ô đỗ)."""
        x, y, th = (float(pose[0]), float(pose[1]), float(pose[2]))
        s_xy, s_th = cfg.LOC_INIT_STD
        self.px = x + self.rng.normal(0.0, s_xy, self.n)
        self.py = y + self.rng.normal(0.0, s_xy, self.n)
        self.pth = th + self.rng.normal(0.0, s_th, self.n)
        self.w = np.full(self.n, 1.0 / self.n)
        self.est = (x, y, th)
        self.odom = (x, y, th)                   # chỉ cộng dồn odometry, không sửa bằng LiDAR
        self._truth_prev = (x, y, th)
        self._motion_since_update = 0.0
        self._ticks_since_update = 0
        self.err_est = 0.0
        self.err_odom = 0.0
        self.n_eff = float(self.n)

    @property
    def pose(self) -> Tuple[float, float, float]:
        return self.est

    @property
    def position(self) -> Tuple[float, float]:
        return (self.est[0], self.est[1])

    # ------------------------------------------------------------------
    # 1. Encoder bánh xe -> odometry đo được
    # ------------------------------------------------------------------
    def _measure_odometry(self, truth: Tuple[float, float, float]) -> Optional[Tuple[float, float, float]]:
        x0, y0, th0 = self._truth_prev
        x1, y1, th1 = truth
        self._truth_prev = truth
        dx, dy = x1 - x0, y1 - y0
        if math.hypot(dx, dy) > cfg.LOC_TELEPORT_DIST:
            self.reset(truth)                       # robot bị nhấc đặt lại (thêm robot / đặt lại mô phỏng)
            return None
        mid = th0 + 0.5 * normalize_angle(th1 - th0)
        c, s = math.cos(mid), math.sin(mid)
        bx = dx * c + dy * s                        # độ dời thật trong hệ robot
        by = -dx * s + dy * c
        dth = normalize_angle(th1 - th0)
        ds = math.hypot(bx, by)
        if ds < 1e-9 and abs(dth) < 1e-9:
            return 0.0, 0.0, 0.0
        s_scale, th_scale, yaw_per_m = cfg.ODOM_BIAS
        n_s, n_th = cfg.ODOM_NOISE
        sig = n_s * ds + 1e-6
        bx_m = bx * (1.0 + s_scale) + self.rng.normal(0.0, sig)
        by_m = by * (1.0 + s_scale) + self.rng.normal(0.0, sig)
        dth_m = dth * (1.0 + th_scale) + yaw_per_m * ds + self.rng.normal(0.0, n_th * abs(dth) + 0.2 * n_th * ds + 1e-6)
        return bx_m, by_m, dth_m

    # ------------------------------------------------------------------
    # 2. Dự đoán (mô hình chuyển động)
    # ------------------------------------------------------------------
    def _predict(self, bx: float, by: float, dth: float) -> None:
        ox, oy, oth = self.odom
        mid = oth + 0.5 * dth
        c, s = math.cos(mid), math.sin(mid)
        self.odom = (ox + bx * c - by * s, oy + bx * s + by * c, normalize_angle(oth + dth))
        if bx == 0.0 and by == 0.0 and dth == 0.0:
            return
        ds = math.hypot(bx, by)
        a1, a2, a3, a4 = cfg.LOC_MOTION_ALPHA
        s_ds = a1 * ds + a2 * abs(dth) + 1e-4
        s_dth = a3 * abs(dth) + a4 * ds + 1e-4
        bxi = bx + self.rng.normal(0.0, s_ds, self.n)
        byi = by + self.rng.normal(0.0, s_ds, self.n)
        dthi = dth + self.rng.normal(0.0, s_dth, self.n)
        mid_i = self.pth + 0.5 * dthi
        ci, si = np.cos(mid_i), np.sin(mid_i)
        self.px += bxi * ci - byi * si
        self.py += bxi * si + byi * ci
        self.pth += dthi
        self._motion_since_update += ds + 0.3 * abs(dth)

    # ------------------------------------------------------------------
    # 3. Cập nhật bằng LiDAR (likelihood field)
    # ------------------------------------------------------------------
    def _correct(self, ranges: np.ndarray, max_range: float) -> None:
        idx = self.beam_idx
        r = ranges[idx]
        ok = r < (max_range - 0.05)
        if np.count_nonzero(ok) < 8:
            return
        r = r[ok]
        phi = self.rel_angles[idx][ok]
        ang = self.pth[:, None] + phi[None, :]                    # (N, B)
        ex = self.px[:, None] + r[None, :] * np.cos(ang)
        ey = self.py[:, None] + r[None, :] * np.sin(ang)
        d = self.field.lookup(ex, ey)
        sig = cfg.LOC_HIT_SIGMA
        z_hit, z_rand = cfg.LOC_Z_HIT, cfg.LOC_Z_RAND
        ll = np.log(z_hit * np.exp(-0.5 * (d / sig) ** 2) + z_rand).sum(axis=1)
        ll *= cfg.LOC_LIKELIHOOD_TEMPER
        ll -= ll.max()
        w = self.w * np.exp(ll)
        s = w.sum()
        if not np.isfinite(s) or s <= 0.0:
            self.w = np.full(self.n, 1.0 / self.n)
            return
        self.w = w / s
        self.n_eff = float(1.0 / np.sum(self.w ** 2))
        if self.n_eff < 0.5 * self.n:
            self._resample()

    def _resample(self) -> None:
        """Low-variance resampling + làm nhiễu nhẹ để tránh mọi hạt trùng nhau."""
        c = np.cumsum(self.w)
        c[-1] = 1.0
        u = (self.rng.random() + np.arange(self.n)) / self.n
        k = np.searchsorted(c, u)
        j_xy, j_th = cfg.LOC_RESAMPLE_JITTER
        self.px = self.px[k] + self.rng.normal(0.0, j_xy, self.n)
        self.py = self.py[k] + self.rng.normal(0.0, j_xy, self.n)
        self.pth = self.pth[k] + self.rng.normal(0.0, j_th, self.n)
        self.w = np.full(self.n, 1.0 / self.n)

    def _update_estimate(self) -> None:
        w = self.w
        x = float(np.dot(w, self.px))
        y = float(np.dot(w, self.py))
        th = math.atan2(float(np.dot(w, np.sin(self.pth))), float(np.dot(w, np.cos(self.pth))))
        self.est = (x, y, th)

    # ------------------------------------------------------------------
    def step(self, truth_pose: Tuple[float, float, float], ranges: Optional[np.ndarray], max_range: float) -> None:
        """Một chu kỳ định vị. `truth_pose` chỉ dùng để giả lập encoder và đo sai số hiển thị."""
        odo = self._measure_odometry(truth_pose)
        if odo is not None:
            self._predict(*odo)
            self._ticks_since_update += 1
            # Đứng yên thì không cập nhật (tránh các hạt dồn quá chặt vào một lần quét lặp lại)
            moved = self._motion_since_update
            due = moved >= cfg.LOC_UPDATE_MIN_MOTION or (moved > 0.0 and self._ticks_since_update >= cfg.LOC_UPDATE_MAX_TICKS)
            if ranges is not None and due:
                self._correct(ranges, max_range)
                self._motion_since_update = 0.0
                self._ticks_since_update = 0
            self._update_estimate()
        tx, ty, _ = truth_pose
        self.err_est = math.hypot(self.est[0] - tx, self.est[1] - ty)
        self.err_odom = math.hypot(self.odom[0] - tx, self.odom[1] - ty)

    def particles(self) -> np.ndarray:
        return np.column_stack((self.px, self.py))
