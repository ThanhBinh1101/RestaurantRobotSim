"""
ui_pygame.py — Giao diện Pygame: bản đồ nhà hàng (trái) + bảng điều khiển (phải).

Bản đồ có các LỚP HIỂN THỊ bật/tắt để trình bày thuật toán:
  [L] Tia LiDAR của robot đang chọn      [P] Đường đi toàn cục (A*/Dijkstra)
  [E] Các ô thuật toán đã duyệt          [D] Quỹ đạo DWA (ứng viên + quỹ đạo được chọn)
  [M] Bản đồ chiếm dụng do LiDAR vẽ

Bảng bên phải: điều khiển, robot đang chọn, LiDAR/bản đồ cục bộ, hàng đợi & kế hoạch phục vụ.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import pygame

import config as cfg
from dispatcher import OrderDispatcher
from environment import RestaurantEnvironment
from fleet import FleetManager
from kinematics_omni import WHEEL_ANGLES
from map_art import HoiAnMapArt
from orders import ASSIGNED, DELIVERING, STATUS_TEXT, WAITING, OrderBook
from robot_agent import RobotAgent

PPM = cfg.PIXELS_PER_METER
MAP_W, MAP_H = cfg.MAP_PIXEL_W, cfg.MAP_PIXEL_H

# Bảng màu phẳng, tương phản rõ
C: Dict[str, Tuple[int, int, int]] = {
    "floor": (246, 245, 241),
    "grid": (236, 234, 228),
    "wall": (55, 60, 70),
    "counter": (120, 98, 80),
    "divider": (150, 150, 145),
    "plant": (110, 160, 110),
    "zone_kitchen": (226, 234, 240),
    "zone_vip": (246, 236, 222),
    "zone_patio": (228, 240, 222),
    "zone_bay": (220, 238, 236),
    "zone_entrance": (232, 236, 244),
    "zone_bar": (240, 232, 218),
    "zone_text": (130, 128, 120),
    "table": (255, 255, 255),
    "table_vip": (255, 250, 240),
    "table_edge": (90, 84, 76),
    "chair": (196, 190, 180),
    "label": (40, 40, 46),
    "customer": (110, 96, 160),
    "customer_seated": (160, 150, 196),
    "staff": (20, 140, 130),
    "path": (37, 99, 235),
    "path_dij": (234, 88, 12),
    "explored_astar": (96, 165, 250),
    "explored_dij": (251, 146, 60),
    "lookahead": (234, 179, 8),
    "dwa_cand": (150, 150, 150),
    "dwa_best": (22, 163, 74),
    "lidar_ray": (56, 189, 248),
    "lidar_hit": (220, 38, 38),
    "call_wait": (245, 158, 11),
    "call_busy": (37, 99, 235),
    "call_late": (220, 38, 38),
    "select": (250, 204, 21),
    "food": (250, 204, 21),
    # Bảng điều khiển
    "panel": (24, 26, 31),
    "card": (35, 38, 45),
    "card_edge": (55, 60, 70),
    "text": (236, 238, 242),
    "muted": (150, 156, 168),
    "accent": (96, 165, 250),
    "btn": (52, 57, 68),
    "btn_hover": (70, 77, 92),
    "btn_on": (37, 99, 235),
    "btn_green": (22, 128, 74),
    "btn_red": (170, 50, 50),
    "ok": (34, 197, 94),
    "warn": (245, 158, 11),
    "bad": (239, 68, 68),
    "toast": (17, 24, 39),
}

ZONES = (
    (cfg.ZONE_KITCHEN, "zone_kitchen", "NHÀ BẾP"),
    (cfg.ZONE_ROBOT_BAY, "zone_bay", "KHU TẬP KẾT ROBOT"),
    (cfg.ZONE_VIP_1, "zone_vip", "PHÒNG VIP 1"),
    (cfg.ZONE_VIP_2, "zone_vip", "PHÒNG VIP 2"),
    (cfg.ZONE_PATIO, "zone_patio", "SÂN VƯỜN"),
    (cfg.ZONE_ENTRANCE, "zone_entrance", "SẢNH / CỬA VÀO"),
    (cfg.ZONE_BAR, "zone_bar", "QUẦY BAR"),
)


@dataclass
class Button:
    key: str
    rect: pygame.Rect
    label: str
    color: Tuple[int, int, int] = C["btn"]


def w2s(x: float, y: float) -> Tuple[int, int]:
    return int(round(x * PPM)), int(round(MAP_H - y * PPM))


def wrect(x: float, y: float, w: float, h: float) -> pygame.Rect:
    return pygame.Rect(int(round(x * PPM)), int(round(MAP_H - (y + h) * PPM)),
                       max(1, int(round(w * PPM))), max(1, int(round(h * PPM))))


class RestaurantUI:
    def __init__(self, env: RestaurantEnvironment) -> None:
        pygame.init()
        pygame.display.set_caption("Mô phỏng robot phục vụ nhà hàng — A* / Dijkstra + DWA + LiDAR")
        # SCALED: vẽ trên khung cố định 1340x680 rồi co giãn theo cửa sổ (giữ tỉ lệ, tự quy đổi toạ độ chuột).
        # RESIZABLE: cửa sổ có nút phóng to / kéo giãn như ứng dụng Windows thông thường.
        try:
            self.screen = pygame.display.set_mode(
                (cfg.WINDOW_WIDTH, cfg.WINDOW_HEIGHT), pygame.SCALED | pygame.RESIZABLE)
        except pygame.error:
            self.screen = pygame.display.set_mode((cfg.WINDOW_WIDTH, cfg.WINDOW_HEIGHT))
        self.fullscreen = False
        self.clock = pygame.time.Clock()
        self.env = env

        f = "segoeui"
        self.f_title = pygame.font.SysFont(f, 17, bold=True)
        self.f_head = pygame.font.SysFont(f, 13, bold=True)
        self.f_body = pygame.font.SysFont(f, 13)
        self.f_small = pygame.font.SysFont(f, 12)
        self.f_tiny = pygame.font.SysFont(f, 10, bold=True)
        self.f_table = pygame.font.SysFont(f, 14, bold=True)
        self.f_zone = pygame.font.SysFont(f, 11, bold=True)
        self.f_mono = pygame.font.SysFont("consolas", 13)
        self._text_cache: Dict[Tuple[int, str, Tuple[int, int, int]], pygame.Surface] = {}

        # Lớp hiển thị
        self.layers: Dict[str, bool] = {"lidar": True, "path": True, "explored": False, "dwa": True, "occ": False, "loc": False}
        self.paused = False
        self.toast = ""
        self.show_help = False

        self.art = HoiAnMapArt(env, self.screen)
        self._static_map = self._bake_static_map()
        self._occ_surface: Optional[pygame.Surface] = None
        self._occ_frame = 0
        self._explored_cache: Tuple[int, Optional[pygame.Surface]] = (0, None)
        self._lidar_overlay = pygame.Surface((MAP_W, MAP_H), pygame.SRCALPHA)
        self.buttons: List[Button] = []
        self._mouse = (0, 0)

    # ------------------------------------------------------------------
    # Tiện ích
    # ------------------------------------------------------------------
    @staticmethod
    def screen_to_world(px: int, py: int) -> Optional[Tuple[float, float]]:
        if 0 <= px < MAP_W and 0 <= py < MAP_H:
            return px / PPM, (MAP_H - py) / PPM
        return None

    def hit_test_button(self, pos: Tuple[int, int]) -> Optional[str]:
        for b in self.buttons:
            if b.rect.collidepoint(pos):
                return b.key
        return None

    def toggle_layer(self, name: str) -> bool:
        self.layers[name] = not self.layers[name]
        return self.layers[name]

    def _render(self, txt: str, font: pygame.font.Font, color) -> pygame.Surface:
        """font.render có bộ nhớ đệm (chữ trên bảng điều khiển ít thay đổi giữa các khung hình)."""
        key = (id(font), txt, tuple(color))
        img = self._text_cache.get(key)
        if img is None:
            if len(self._text_cache) > 3000:
                self._text_cache.clear()
            img = font.render(txt, True, color)
            self._text_cache[key] = img
        return img

    def _text(self, txt: str, font: pygame.font.Font, color, pos, anchor: str = "topleft") -> pygame.Rect:
        img = self._render(txt, font, color)
        r = img.get_rect(**{anchor: pos})
        self.screen.blit(img, r)
        return r

    # ------------------------------------------------------------------
    # Bản đồ tĩnh (vẽ một lần)
    # ------------------------------------------------------------------
    def _bake_static_map(self) -> pygame.Surface:
        """Bản đồ nhà hàng phong cách Hội An (vẽ sẵn một lần, xem map_art.py)."""
        surf = pygame.Surface((MAP_W, MAP_H))
        self.art.bake(surf)
        return surf

    def _draw_occ_overlay(self, fleet: FleetManager) -> None:
        self._occ_frame += 1
        if self._occ_surface is None or self._occ_frame % 10 == 0:
            p = fleet.occ_grid.get_probability_map()          # (rows, cols), hàng 0 = y nhỏ
            g = (255 * (1.0 - p)).astype(np.uint8)
            img = np.flipud(g).T                               # -> (cols, rows) cho surfarray
            rgb = np.stack([img, img, img], axis=-1)
            surf = pygame.surfarray.make_surface(rgb)
            surf = pygame.transform.scale(surf, (MAP_W, MAP_H))
            surf.set_alpha(170)
            self._occ_surface = surf
        self.screen.blit(self._occ_surface, (0, 0))

    def _draw_explored(self, agent: RobotAgent) -> None:
        plan = agent.navigator.current_plan
        if plan is None or plan.explored is None:
            return
        key = id(plan)
        if self._explored_cache[0] != key:
            mask = np.flipud(plan.explored).T
            col = C["explored_astar"] if plan.algorithm == "A*" else C["explored_dij"]
            rgba = np.zeros(mask.shape + (3,), dtype=np.uint8)
            rgba[mask] = col
            surf = pygame.surfarray.make_surface(rgba)
            surf.set_colorkey((0, 0, 0))
            surf = pygame.transform.scale(surf, (MAP_W, MAP_H))
            surf.set_alpha(80)
            self._explored_cache = (key, surf)
        if self._explored_cache[1] is not None:
            self.screen.blit(self._explored_cache[1], (0, 0))

    def _draw_path(self, agent: RobotAgent, bold: bool) -> None:
        plan = agent.navigator.current_plan
        if plan is None or not plan.success or len(plan.path) < 2 or agent.navigator.goal is None:
            return
        pts = [w2s(x, y) for x, y in plan.path]
        if bold:
            col = C["path"] if plan.algorithm == "A*" else C["path_dij"]
            pygame.draw.lines(self.screen, col, False, pts, 3)
            gx, gy = w2s(*plan.path[-1])
            pygame.draw.circle(self.screen, col, (gx, gy), 6, 2)
            la = agent.navigator.last_lookahead
            if la is not None:
                pygame.draw.circle(self.screen, C["lookahead"], w2s(*la), 5)
        else:
            pygame.draw.lines(self.screen, agent.color_rgb, False, pts, 1)

    def _draw_dwa(self, agent: RobotAgent) -> None:
        cands = agent.navigator.dwa.last_candidates
        if agent.navigator.goal is None:
            return
        if cands is not None and cands.size > 0:
            for tr in cands:
                pygame.draw.lines(self.screen, C["dwa_cand"], False, [w2s(x, y) for x, y in tr[::3]], 1)
        best = agent.navigator.last_trajectory
        if best is not None and len(best) > 1:
            pygame.draw.lines(self.screen, C["dwa_best"], False, [w2s(x, y) for x, y in best], 3)

    def _draw_lidar(self, agent: RobotAgent) -> None:
        scan = agent.last_scan
        if scan is None:
            return
        o = w2s(*scan.origin)
        overlay = self._lidar_overlay
        overlay.fill((0, 0, 0, 0))
        reach = int(cfg.LIDAR_MAX_RANGE * PPM) + 2
        area = pygame.Rect(o[0] - reach, o[1] - reach, 2 * reach, 2 * reach).clip(overlay.get_rect())
        for ex, ey in scan.ray_endpoints:
            pygame.draw.line(overlay, (*C["lidar_ray"], 70), o, w2s(ex, ey), 1)
        self.screen.blit(overlay, area.topleft, area)
        for hx, hy in scan.hit_points_world:
            pygame.draw.circle(self.screen, C["lidar_hit"], w2s(hx, hy), 2)

    def _draw_localization(self, agent: RobotAgent) -> None:
        """Các hạt MCL, tư thế ước lượng (dấu +) và tư thế chỉ theo odometry (vòng xám) của robot đang chọn."""
        loc = agent.localizer
        if loc is None:
            return
        for px, py in loc.particles()[::2]:
            self.screen.set_at(w2s(px, py), (255, 70, 200))
        ex, ey, eth = loc.pose
        c = w2s(ex, ey)
        pygame.draw.line(self.screen, (255, 70, 200), (c[0] - 7, c[1]), (c[0] + 7, c[1]), 2)
        pygame.draw.line(self.screen, (255, 70, 200), (c[0], c[1] - 7), (c[0], c[1] + 7), 2)
        ox, oy, oth = loc.odom
        o = w2s(ox, oy)
        pygame.draw.circle(self.screen, (90, 90, 96), o, int(agent.robot.radius * PPM), 2)
        f = oth + agent.robot.FRONT_OFFSET
        pygame.draw.line(self.screen, (90, 90, 96), o, w2s(ox + 0.4 * math.cos(f), oy + 0.4 * math.sin(f)), 2)
        img = self.f_tiny.render("odom", True, (70, 70, 76))
        self.screen.blit(img, (o[0] + 8, o[1] + 6))

    def _draw_table_calls(self, book: OrderBook, now_s: float) -> None:
        pulse = 0.5 + 0.5 * math.sin(now_s * 6.0)
        for call in book.active_calls():
            tbl = self.env.get_table_by_label(call.table_label)
            cx, cy = w2s(*tbl.center)
            if call.is_overdue(now_s):
                col = C["call_late"]
            elif call.status == WAITING:
                col = C["call_wait"]
            else:
                col = C["call_busy"]
            if tbl.shape in ("round", "umbrella"):
                rad = int(tbl.radius * PPM) + 5 + int(3 * pulse * (call.status == WAITING))
                pygame.draw.circle(self.screen, col, (cx, cy), rad, 3)
            else:
                tw, th = tbl.size
                r = wrect(tbl.center[0] - tw / 2, tbl.center[1] - th / 2, tw, th).inflate(10, 10)
                if call.status == WAITING:
                    r = r.inflate(int(4 * pulse), int(4 * pulse))
                pygame.draw.rect(self.screen, col, r, 3, border_radius=6)
            # Nhãn thời gian chờ
            badge = f"{call.wait_s(now_s):.0f}s"
            img = self.f_tiny.render(badge, True, (255, 255, 255))
            br = img.get_rect()
            br.inflate_ip(8, 4)
            top = cy - (int(tbl.radius * PPM) if tbl.radius > 0 else int(tbl.size[1] * PPM / 2)) - 18
            br.center = (cx, top)
            pygame.draw.rect(self.screen, col, br, border_radius=6)
            self.screen.blit(img, img.get_rect(center=br.center))

    def _draw_people(self) -> None:
        self.art.draw_people(self.env.pedestrians)

    def _draw_kitchen(self, fleet: FleetManager, book: OrderBook, now_s: float) -> None:
        """Đầu bếp nấu khi có bàn gọi; món đã xong nằm trên QUẦY RA MÓN chờ robot tới lấy."""
        # Đang nấu: bàn đã gọi mà robot chưa tới quầy; xong: robot đang đứng lấy món ở quầy
        n_ready = sum(1 for a in fleet.agents if a.state == "LOADING")
        n_cooking = max(0, sum(1 for c in book.active_calls() if c.status in (WAITING, ASSIGNED)) - n_ready)
        self.art.draw_kitchen(now_s, n_cooking, n_ready)

    def _draw_robot(self, agent: RobotAgent, selected: bool) -> None:
        rb = agent.robot
        pos = w2s(rb.x, rb.y)
        rad = int(rb.radius * PPM)
        if selected:
            pygame.draw.circle(self.screen, C["select"], pos, rad + 5, 3)
        corners = [w2s(x, y) for x, y in rb.get_corners()]
        pygame.draw.polygon(self.screen, agent.color_rgb, corners)
        pygame.draw.polygon(self.screen, (20, 20, 24), corners, 2)
        if rb.KIND == "OMNI":
            # 3 bánh omni A1, A2, A3 nằm dọc theo cạnh tam giác
            for (wx, wy), a in zip(rb.get_wheel_positions(), WHEEL_ANGLES):
                t = rb.theta + a + math.pi / 2.0
                hl = 0.07
                p0 = w2s(wx - hl * math.cos(t), wy - hl * math.sin(t))
                p1 = w2s(wx + hl * math.cos(t), wy + hl * math.sin(t))
                pygame.draw.line(self.screen, (25, 25, 30), p0, p1, 5)
        f = rb.front_angle
        reach = rb.circumradius * 0.95
        hx = rb.x + math.cos(f) * reach
        hy = rb.y + math.sin(f) * reach
        pygame.draw.line(self.screen, (255, 255, 255), pos, w2s(hx, hy), 3)
        if rb.carrying_food:
            pygame.draw.circle(self.screen, C["food"], pos, 5)
            pygame.draw.circle(self.screen, (120, 80, 0), pos, 5, 1)
        img = self.f_tiny.render(agent.name if agent.mode == "AUTO" else agent.name + " TAY", True, (255, 255, 255))
        br = img.get_rect()
        br.inflate_ip(6, 2)
        br.midbottom = (pos[0], pos[1] - rad - 3)
        pygame.draw.rect(self.screen, agent.color_rgb, br, border_radius=4)
        self.screen.blit(img, img.get_rect(center=br.center))
        # Thanh pin nhỏ dưới robot
        bw = 26
        bx, by = pos[0] - bw // 2, pos[1] + rad + 3
        pygame.draw.rect(self.screen, (40, 40, 40), (bx, by, bw, 4))
        pct = rb.battery_pct / 100.0
        col = C["ok"] if rb.battery_pct > cfg.BATTERY_LOW_WARN else (C["warn"] if rb.battery_pct > cfg.BATTERY_CRITICAL else C["bad"])
        pygame.draw.rect(self.screen, col, (bx, by, int(bw * pct), 4))

    # ------------------------------------------------------------------
    # Khung hình
    # ------------------------------------------------------------------
    def render(
        self, fleet: FleetManager, dispatcher: OrderDispatcher, now_s: float, fps: float,
    ) -> None:
        self._mouse = pygame.mouse.get_pos()
        self.screen.blit(self._static_map, (0, 0))
        sel = fleet.selected_agent
        self.art.screen = self.screen
        self._draw_kitchen(fleet, dispatcher.book, now_s)
        self.art.draw_entrance_queue(now_s)

        if self.layers["occ"]:
            self._draw_occ_overlay(fleet)
        if self.layers["explored"]:
            self._draw_explored(sel)
        if self.layers["path"]:
            for a in fleet.agents:
                if a is not sel:
                    self._draw_path(a, bold=False)
        self._draw_table_calls(dispatcher.book, now_s)
        if self.layers["lidar"]:
            self._draw_lidar(sel)
        if self.layers["path"]:
            self._draw_path(sel, bold=True)
        if self.layers["dwa"]:
            self._draw_dwa(sel)
        if self.layers["loc"]:
            self._draw_localization(sel)
        self._draw_people()
        for a in fleet.agents:
            self._draw_robot(a, a is sel)

        self._draw_map_footer()
        if self.paused:
            self._banner("TẠM DỪNG — nhấn Space để tiếp tục", C["btn_red"])
        if self.show_help:
            self._draw_help()
        self._draw_panel(fleet, dispatcher, now_s, fps)
        pygame.display.flip()

    def _banner(self, text: str, color) -> None:
        img = self.f_head.render(text, True, (255, 255, 255))
        r = img.get_rect()
        r.inflate_ip(24, 10)
        r.midtop = (MAP_W // 2, 8)
        pygame.draw.rect(self.screen, color, r, border_radius=8)
        self.screen.blit(img, img.get_rect(center=r.center))

    def _draw_map_footer(self) -> None:
        if self.toast:
            img = self.f_body.render(self.toast, True, (255, 255, 255))
            r = img.get_rect()
            r.inflate_ip(20, 10)
            r.midbottom = (MAP_W // 2, MAP_H - 30)
            pygame.draw.rect(self.screen, C["toast"], r, border_radius=8)
            self.screen.blit(img, img.get_rect(center=r.center))
        hint = "H: phím tắt"
        img = self.f_small.render(hint, True, (235, 238, 242))
        r = img.get_rect(bottomright=(MAP_W - 10, MAP_H - 4))
        bg = r.inflate(14, 4)
        pygame.draw.rect(self.screen, (40, 44, 52), bg, border_radius=6)
        self.screen.blit(img, r)

    def _draw_help(self) -> None:
        lines = [
            "PHÍM TẮT",
            "1..5        Chọn robot            Tab      Chuyển Tự động / Lái tay",
            "W/S         Tiến / lùi             G        Đổi A* <-> Dijkstra",
            "A/D         Omni: đi ngang; vi sai: quay   Q/E ←/→  Xoay",
            "T           Đổi omni 3 bánh <-> vi sai 2 bánh",
            "+ / -       Thêm / bớt robot       K        Robot đang chọn về bếp",
            "B           Thử pin yếu (18%)      C        Bật/tắt khách tự vào",
            "L P E D M O Lớp: LiDAR, Đường đi, Ô duyệt, DWA, Bản đồ, Định vị (hạt MCL)",
            "Space       Tạm dừng               R        Đặt lại mô phỏng",
            "F11         Toàn màn hình / cửa sổ  Esc      Thoát toàn màn hình / thoát",
            "Chuột       Bấm bàn = gọi robot; bấm sàn = robot đang chọn đi tới điểm đó",
        ]
        w, h = 640, 30 + 22 * len(lines)
        r = pygame.Rect((MAP_W - w) // 2, (MAP_H - h) // 2, w, h)
        pygame.draw.rect(self.screen, (20, 22, 28), r, border_radius=10)
        pygame.draw.rect(self.screen, C["accent"], r, 2, border_radius=10)
        for i, ln in enumerate(lines):
            font = self.f_head if i == 0 else self.f_mono
            self._text(ln, font, C["text"], (r.x + 20, r.y + 14 + 22 * i))

    # ------------------------------------------------------------------
    # Bảng điều khiển bên phải
    # ------------------------------------------------------------------
    def _button(self, key: str, rect: pygame.Rect, label: str, color=None) -> None:
        col = color if color is not None else C["btn"]
        if rect.collidepoint(self._mouse) and color is None:
            col = C["btn_hover"]
        pygame.draw.rect(self.screen, col, rect, border_radius=6)
        img = self._render(label, self.f_small, C["text"])
        self.screen.blit(img, img.get_rect(center=rect.center))
        self.buttons.append(Button(key, rect, label))

    def _section(self, title: str, y: int) -> int:
        x0 = MAP_W + 14
        self._text(title, self.f_head, C["accent"], (x0, y))
        return y + 20

    def _draw_panel(self, fleet: FleetManager, dispatcher: OrderDispatcher, now_s: float, fps: float) -> None:
        x0 = MAP_W
        pw = cfg.SIDE_PANEL_W
        pygame.draw.rect(self.screen, C["panel"], (x0, 0, pw, MAP_H))
        self.buttons = []
        L = x0 + 14
        W = pw - 28
        sel = fleet.selected_agent

        # --- Tiêu đề
        self._text("ROBOT PHỤC VỤ NHÀ HÀNG", self.f_title, C["text"], (L, 8))
        fs_rect = pygame.Rect(x0 + pw - 14 - 118, 8, 118, 22)
        self._button("fullscreen", fs_rect, "Thu nhỏ" if self.fullscreen else "Toàn màn hình")
        self._text(f"{now_s:.0f} s", self.f_small, C["muted"], (fs_rect.x - 10, 12), "topright")

        # --- Điều khiển
        y = self._section("ĐIỀU KHIỂN", 36)
        bw4 = (W - 18) // 4
        alg_col = C["btn_on"] if fleet.algorithm == "A*" else (176, 70, 10)
        self._button("algo", pygame.Rect(L, y, bw4, 26), f"{fleet.algorithm} + DWA", alg_col)
        kind_col = (14, 116, 144) if fleet.robot_kind == "OMNI" else (120, 90, 30)
        self._button("kind", pygame.Rect(L + bw4 + 6, y, bw4, 26), cfg.ROBOT_KIND_TEXT[fleet.robot_kind], kind_col)
        mode_col = C["btn_green"] if sel.mode == "AUTO" else (128, 62, 184)
        self._button("mode", pygame.Rect(L + 2 * (bw4 + 6), y, bw4, 26), "Tự động" if sel.mode == "AUTO" else "Lái tay", mode_col)
        self._button("home", pygame.Rect(L + 3 * (bw4 + 6), y, bw4, 26), "Về bếp")
        y += 32
        self._button("add_robot", pygame.Rect(L, y, bw4, 26), "+ Robot")
        self._button("rem_robot", pygame.Rect(L + bw4 + 6, y, bw4, 26), "− Robot")
        self._button("customers", pygame.Rect(L + 2 * (bw4 + 6), y, bw4, 26),
                     "Khách: bật" if self.env.auto_customers else "Khách: tắt",
                     C["btn_green"] if self.env.auto_customers else C["btn"])
        self._button("pause", pygame.Rect(L + 3 * (bw4 + 6), y, bw4, 26), "Tiếp tục" if self.paused else "Tạm dừng")
        y += 32
        layer_defs = (("lidar", "LiDAR"), ("path", "Đường đi"), ("explored", "Ô duyệt"), ("dwa", "DWA"),
                      ("occ", "Bản đồ"), ("loc", "Định vị"))
        bw5 = (W - 6 * (len(layer_defs) - 1)) // len(layer_defs)
        for i, (k, lbl) in enumerate(layer_defs):
            self._button("layer_" + k, pygame.Rect(L + i * (bw5 + 6), y, bw5, 22), lbl,
                         C["btn_on"] if self.layers[k] else C["btn"])
        y += 30

        # --- Đội robot
        y = self._section(f"ĐỘI ROBOT  {len(fleet.agents)}/{cfg.FLEET_MAX_ROBOTS}", y)
        pill_w = (W - 7 * 4) // 8
        for i, a in enumerate(fleet.agents):
            r = pygame.Rect(L + i * (pill_w + 4), y, pill_w, 34)
            pygame.draw.rect(self.screen, a.color_rgb, r, border_radius=6)
            if a is sel:
                pygame.draw.rect(self.screen, C["select"], r, 3, border_radius=6)
            self._text(a.name, self.f_head, (255, 255, 255), (r.centerx, r.y + 2), "midtop")
            bat = a.robot.battery_pct
            pygame.draw.rect(self.screen, (20, 20, 20), (r.x + 5, r.bottom - 9, r.w - 10, 5))
            bcol = C["ok"] if bat > cfg.BATTERY_LOW_WARN else C["bad"]
            pygame.draw.rect(self.screen, bcol, (r.x + 5, r.bottom - 9, int((r.w - 10) * bat / 100), 5))
            self.buttons.append(Button(f"select_{i}", r, a.name))
        y += 42

        # --- Robot đang chọn
        y = self._section(sel.name, y)
        card = pygame.Rect(L, y, W, 93)
        pygame.draw.rect(self.screen, C["card"], card, border_radius=8)
        plan = sel.navigator.current_plan
        plan_txt = "—"
        if plan is not None and plan.success and sel.navigator.goal is not None:
            plen = sum(math.hypot(plan.path[i + 1][0] - plan.path[i][0], plan.path[i + 1][1] - plan.path[i][1])
                       for i in range(len(plan.path) - 1))
            plan_txt = f"{plan.algorithm} · {plen:.1f} m · {plan.nodes_expanded} ô · {plan.planning_time_ms:.0f} ms"
        tbl = sel.target_table_label
        if sel.state == "DELIVERING" and tbl:
            state_txt = f"Mang món tới {tbl}"
        elif sel.state in ("TO_PICKUP", "LOADING") and tbl:
            state_txt = f"Lấy món cho {tbl}"
        else:
            state_txt = sel.state_text
        low = sel.robot.battery_pct <= cfg.BATTERY_LOW_WARN
        rows = [
            ("Trạng thái", state_txt, C["text"]),
            ("Vận tốc", self._velocity_text(sel), C["text"]),
            ("Pin", f"{sel.robot.battery_pct:.0f}%", C["bad"] if low else C["text"]),
            ("Đường đi", plan_txt, C["text"]),
            ("Định vị", self._loc_text(sel), C["text"]),
        ]
        for i, (k, v, col) in enumerate(rows):
            self._text(k, self.f_small, C["muted"], (card.x + 10, card.y + 6 + 17 * i))
            self._text(v, self.f_small, col, (card.x + 92, card.y + 6 + 17 * i))
        y += 101

        # --- LiDAR & bản đồ
        lw, vh = 205, 150
        self._text("LIDAR CỤC BỘ", self.f_head, C["accent"], (L, y))
        self._text("BẢN ĐỒ LIDAR", self.f_head, C["accent"], (L + lw + 10, y))
        y += 20
        self._draw_local_view(sel, pygame.Rect(L, y, lw, vh))
        self._draw_occ_mini(fleet, pygame.Rect(L + lw + 10, y, W - lw - 10, vh))
        y += vh + 24

        # --- Hàng đợi & kế hoạch
        self._draw_queue(dispatcher, now_s, pygame.Rect(L, y, W, MAP_H - y - 8))

    @staticmethod
    def _velocity_text(agent: RobotAgent) -> str:
        rb = agent.robot
        if rb.KIND == "OMNI":
            w1, w2, w3 = rb.wheel_speeds
            return f"{rb.v:.2f} m/s · {rb.omega:+.2f} rad/s · bánh {w1:+.1f} {w2:+.1f} {w3:+.1f}"
        return f"{rb.v:.2f} m/s · {rb.omega:+.2f} rad/s · bánh {rb.v_l:+.1f} {rb.v_r:+.1f}"

    @staticmethod
    def _loc_text(agent: RobotAgent) -> str:
        loc = agent.localizer
        if loc is None:
            return "vị trí thật"
        return f"MCL sai {loc.err_est * 100:.0f} cm · chỉ odometry sai {loc.err_odom * 100:.0f} cm"

    def _draw_local_view(self, agent: RobotAgent, rect: pygame.Rect) -> None:
        """Cửa sổ 8x8 m quanh robot: điểm LiDAR, vật cản động được theo dõi (cụm) và vận tốc ước lượng."""
        pygame.draw.rect(self.screen, (14, 16, 20), rect, border_radius=6)
        scale = rect.h / 7.0         # cửa sổ cao 7 m
        cx, cy, est_th = agent.est_pose

        def tf(x: float, y: float) -> Tuple[int, int]:
            return int(rect.centerx + (x - cx) * scale), int(rect.centery - (y - cy) * scale)

        self.screen.set_clip(rect)
        for k in range(-5, 6):
            gx, gy = math.floor(cx) + k, math.floor(cy) + k
            pygame.draw.line(self.screen, (32, 36, 44), tf(gx, cy - 5), tf(gx, cy + 5))
            pygame.draw.line(self.screen, (32, 36, 44), tf(cx - 5, gy), tf(cx + 5, gy))
        scan = agent.last_scan
        if scan is not None:
            for hx, hy in scan.hit_points_world:
                pygame.draw.circle(self.screen, (230, 230, 230), tf(hx, hy), 2)
        for cl in agent.navigator.local_costmap.get_tracked_dynamic_clusters():
            p = tf(cl.cx, cl.cy)
            pygame.draw.circle(self.screen, C["call_wait"], p, max(3, int(cl.radius * scale)), 2)
            pygame.draw.line(self.screen, C["call_wait"], p, tf(cl.cx + cl.vx, cl.cy + cl.vy), 2)
        best = agent.navigator.last_trajectory
        if best is not None and len(best) > 1 and agent.navigator.goal is not None:
            pygame.draw.lines(self.screen, C["dwa_best"], False, [tf(x, y) for x, y in best], 2)
        pygame.draw.circle(self.screen, agent.color_rgb, tf(cx, cy), int(agent.robot.radius * scale))
        front = est_th + agent.robot.FRONT_OFFSET
        hx = cx + math.cos(front) * 0.5
        hy = cy + math.sin(front) * 0.5
        pygame.draw.line(self.screen, (255, 255, 255), tf(cx, cy), tf(hx, hy), 2)
        self.screen.set_clip(None)

    def _draw_occ_mini(self, fleet: FleetManager, rect: pygame.Rect) -> None:
        p = fleet.occ_grid.get_probability_map()
        g = (255 * (1.0 - p)).astype(np.uint8)
        img = np.flipud(g).T
        surf = pygame.surfarray.make_surface(np.stack([img, img, img], axis=-1))
        sw = rect.w
        sh = int(sw * cfg.MAP_HEIGHT / cfg.MAP_WIDTH)
        if sh > rect.h:
            sh = rect.h
            sw = int(sh * cfg.MAP_WIDTH / cfg.MAP_HEIGHT)
        surf = pygame.transform.scale(surf, (sw, sh))
        dst = pygame.Rect(rect.x, rect.y, sw, sh)
        self.screen.blit(surf, dst)
        for a in fleet.agents:
            px = dst.x + int(a.robot.x / cfg.MAP_WIDTH * sw)
            py = dst.y + int((1 - a.robot.y / cfg.MAP_HEIGHT) * sh)
            pygame.draw.circle(self.screen, a.color_rgb, (px, py), 3)
        pygame.draw.rect(self.screen, C["card_edge"], dst, 1)
        ratio = fleet.occ_grid.get_explored_ratio() * 100
        self._text(f"Khám phá {ratio:.0f}%", self.f_tiny, C["muted"], (dst.x, dst.bottom + 2))

    def _draw_queue(self, dispatcher: OrderDispatcher, now_s: float, rect: pygame.Rect) -> None:
        book = dispatcher.book
        self._text("HÀNG ĐỢI", self.f_head, C["accent"], (rect.x, rect.y))
        done = book.done_calls()
        self._text(f"Đã phục vụ {len(done)} · Chờ TB {book.avg_wait_done_s():.0f} s",
                   self.f_small, C["muted"], (rect.right, rect.y + 1), "topright")
        y = rect.y + 22
        cols = (("Bàn", 0), ("Chờ", 80), ("Trạng thái", 140), ("Robot", 270), ("ETA", 350))
        pygame.draw.rect(self.screen, C["card"], (rect.x, y, rect.w, 18), border_radius=4)
        for name, dx in cols:
            self._text(name, self.f_tiny, C["muted"], (rect.x + 6 + dx, y + 3))
        y += 20

        serving = sorted(
            [c for c in book.active_calls() if c.status in (ASSIGNED, DELIVERING)], key=lambda c: c.created_s
        )
        rows = [(c, c.robot_name or "—") for c in serving] + [(c, "—") for c in book.queue_order(now_s)]
        max_rows = max(0, (rect.bottom - y) // 18)
        if not rows:
            self._text("Chưa có bàn gọi", self.f_small, C["muted"], (rect.x + 6, y + 2))
            return
        for i, (call, robot_txt) in enumerate(rows[:max_rows]):
            ry = y + i * 18
            if i % 2 == 0:
                pygame.draw.rect(self.screen, (30, 33, 39), (rect.x, ry, rect.w, 18))
            late = call.is_overdue(now_s)
            col = C["bad"] if late else (C["warn"] if call.status == WAITING else C["text"])
            eta = f"{call.eta_s:.0f}s" if call.eta_s is not None and call.status != WAITING else "—"
            vals = (call.table_label, f"{call.wait_s(now_s):.0f}s", STATUS_TEXT.get(call.status, call.status), robot_txt, eta)
            for (name, dx), v in zip(cols, vals):
                self._text(v, self.f_small, col, (rect.x + 6 + dx, ry + 1))
        if len(rows) > max_rows:
            self._text(f"+{len(rows) - max_rows}", self.f_tiny, C["muted"], (rect.right, rect.bottom - 12), "topright")

    def toggle_fullscreen(self) -> bool:
        """F11: chuyển giữa cửa sổ thường và toàn màn hình."""
        try:
            pygame.display.toggle_fullscreen()
            self.fullscreen = not self.fullscreen
        except pygame.error:
            pass
        return self.fullscreen

    def quit(self) -> None:
        pygame.quit()
