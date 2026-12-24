"""
ui_pygame.py — High-FPS Hoi An Ancient Town 2.5D Pygame Renderer (Stages 1–3: Floorplan, 5-Robot Fleet & Orders).

Pre-bakes the entire 26m x 20m Hoi An heritage floorplan (ochre plaster walls,
Indochine geometric tiles, honey-teak planks, 2x 20-seat royal VIP banquet rooms,
Kitchen hearth & Pass Counter, Tea & Bar, 5 Charging Docks S1-S5, Restrooms,
Main Dining B1-B12, Outdoor Patio P1-P3 with crimson-cream silk parasols,
blooming bougainvillea & glowing silk lanterns) ONCE at startup for 60 FPS!

All colors, geometry, and signboard coordinates come strictly from `config.py`.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import pygame

import config as cfg
from costmap import LidarOccupancyGrid
from environment import RestaurantEnvironment
from kinematics import DifferentialRobot
from lidar import LidarScan
from logger import SimulationLogger
from planners import GlobalLocalNavigator
from fleet import FleetManager
from orders import OrderManager, format_vnd, format_vnd_short
from robot_agent import RobotAgent


@dataclass
class UIButton:
    key: str
    label: str
    rect: pygame.Rect
    color: Tuple[int, int, int] = cfg.COLORS["btn_bg"]


class Stage1PygameUI:
    """High-FPS Hoi An Ancient Town Pygame UI & Live LiDAR Mapping panel."""

    def __init__(
        self,
        env: RestaurantEnvironment,
        window_size: Optional[Tuple[int, int]] = None,
        caption: Optional[str] = None,
        init_buttons: bool = True,
    ) -> None:
        pygame.init()
        pygame.display.set_caption(
            caption or "Hoi An Restaurant Mobile Robot Simulator — Stage 1 (A*/Dijkstra + LiDAR Mapping & DWA)"
        )
        self._logical_w, self._logical_h = window_size or (cfg.WINDOW_WIDTH, cfg.WINDOW_HEIGHT)
        self._window_w, self._window_h = self._logical_w, self._logical_h
        self._windowed_size: Tuple[int, int] = (self._logical_w, self._logical_h)
        self._is_fullscreen: bool = False
        self._display_screen = pygame.display.set_mode((self._logical_w, self._logical_h), pygame.RESIZABLE)
        # Logical virtual canvas keeps exact native 2.5D resolution & QA surface dimensions
        self.screen = pygame.Surface((self._logical_w, self._logical_h))
        self._compose_surf: Optional[pygame.Surface] = None
        self._viewport_scale: float = 1.0
        self._viewport_rect: pygame.Rect = pygame.Rect(0, 0, self._logical_w, self._logical_h)
        # Interactive map zoom (1.0x..2.5x) & pan — right panel stays crisp and full-height!
        self.map_zoom: float = 1.0
        self.map_view_x: float = 0.0
        self.map_view_y: float = 0.0
        self._is_panning: bool = False
        self._pan_last_logical: Optional[Tuple[float, float]] = None
        self.clock = pygame.time.Clock()
        self.env = env

        self.font_title = pygame.font.SysFont("segoeui", 15, bold=True)
        self.font_body = pygame.font.SysFont("segoeui", 12, bold=True)
        self.font_small = pygame.font.SysFont("segoeui", 11)
        self.font_tiny = pygame.font.SysFont("segoeui", 9, bold=True)
        self.font_zone = pygame.font.SysFont("segoeui", 12, bold=True)
        self.font_table = pygame.font.SysFont("segoeui", 11, bold=True)

        self.show_lidar: bool = True
        self.show_lidar_map_overlay: bool = False
        self.paused: bool = False
        self.toast_message: str = ""

        # Pre-bake static Hoi An architectural floorplan once for blazing FPS
        self._static_surface = pygame.Surface((cfg.MAP_PIXEL_W, cfg.MAP_PIXEL_H))
        self._bake_static_map()

        # Live LiDAR Occupancy Grid mini-map (centered cleanly in 326px panel, 26:20 aspect!)
        self._mini_map_rect = pygame.Rect(cfg.MAP_PIXEL_W + (cfg.SIDE_PANEL_W - 248) // 2, 480, 248, 190)
        self._cached_minimap_surf: Optional[pygame.Surface] = None
        self._cached_overlay_surf: Optional[pygame.Surface] = None
        self._map_render_frame: int = 0

        self.buttons: List[UIButton] = self._build_buttons() if init_buttons else []

    # ------------------------------------------------------------------
    # Window Resize, Fullscreen, Map Zoom/Pan & Coordinate Conversions
    # ------------------------------------------------------------------
    def _recompute_viewport(self) -> None:
        scale = min(self._window_w / max(1, self._logical_w), self._window_h / max(1, self._logical_h))
        dw = max(1, int(round(self._logical_w * scale)))
        dh = max(1, int(round(self._logical_h * scale)))
        ox = (self._window_w - dw) // 2
        oy = (self._window_h - dh) // 2
        self._viewport_scale = float(scale)
        self._viewport_rect = pygame.Rect(ox, oy, dw, dh)

    def _clamp_map_view(self) -> None:
        if self.map_zoom <= 1.001:
            self.map_zoom = 1.0
            self.map_view_x = 0.0
            self.map_view_y = 0.0
            return
        vw = cfg.MAP_PIXEL_W / self.map_zoom
        vh = cfg.MAP_PIXEL_H / self.map_zoom
        self.map_view_x = float(np.clip(self.map_view_x, 0.0, max(0.0, cfg.MAP_PIXEL_W - vw)))
        self.map_view_y = float(np.clip(self.map_view_y, 0.0, max(0.0, cfg.MAP_PIXEL_H - vh)))

    def handle_resize(self, width: int, height: int) -> None:
        w = max(640, int(width))
        h = max(360, int(height))
        if not self._is_fullscreen:
            self._windowed_size = (w, h)
            cur_surf = pygame.display.get_surface()
            if cur_surf is None or cur_surf.get_size() != (w, h):
                self._display_screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
            else:
                self._display_screen = cur_surf
        self._window_w, self._window_h = self._display_screen.get_size()
        self._recompute_viewport()

    def toggle_fullscreen(self) -> bool:
        self._is_fullscreen = not self._is_fullscreen
        if self._is_fullscreen:
            self._windowed_size = (max(640, self._window_w), max(360, self._window_h))
            self._display_screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self._display_screen = pygame.display.set_mode(self._windowed_size, pygame.RESIZABLE)
        self._window_w, self._window_h = self._display_screen.get_size()
        self._recompute_viewport()
        return self._is_fullscreen

    def adjust_map_zoom(self, factor: float, window_pos: Optional[Tuple[int, int]] = None) -> float:
        old_zoom = self.map_zoom
        new_zoom = float(np.clip(old_zoom * factor, 1.0, 2.5))
        if new_zoom < 1.03:
            new_zoom = 1.0
        if window_pos is not None:
            lx, ly = self.window_to_logical(window_pos)
            if not (0 <= lx < cfg.MAP_PIXEL_W and 0 <= ly < cfg.MAP_PIXEL_H):
                lx, ly = cfg.MAP_PIXEL_W * 0.5, cfg.MAP_PIXEL_H * 0.5
        else:
            lx, ly = cfg.MAP_PIXEL_W * 0.5, cfg.MAP_PIXEL_H * 0.5

        mx = self.map_view_x + lx / old_zoom
        my = self.map_view_y + ly / old_zoom
        self.map_zoom = new_zoom
        self.map_view_x = mx - lx / new_zoom
        self.map_view_y = my - ly / new_zoom
        self._clamp_map_view()
        if self.map_zoom <= 1.001:
            self._is_panning = False
            self._pan_last_logical = None
        return self.map_zoom

    def reset_map_zoom(self) -> None:
        self.map_zoom = 1.0
        self.map_view_x = 0.0
        self.map_view_y = 0.0
        self._is_panning = False
        self._pan_last_logical = None

    def start_pan(self, window_pos: Tuple[int, int]) -> bool:
        if self.map_zoom <= 1.001:
            return False
        lx, ly = self.window_to_logical(window_pos)
        if 0 <= lx < cfg.MAP_PIXEL_W and 0 <= ly < cfg.MAP_PIXEL_H:
            self._is_panning = True
            self._pan_last_logical = (float(lx), float(ly))
            return True
        return False

    def update_pan(self, window_pos: Tuple[int, int]) -> None:
        if not self._is_panning or self._pan_last_logical is None or self.map_zoom <= 1.001:
            return
        lx, ly = self.window_to_logical(window_pos)
        if lx < 0 or ly < 0:
            return
        dx = float(lx) - self._pan_last_logical[0]
        dy = float(ly) - self._pan_last_logical[1]
        self._pan_last_logical = (float(lx), float(ly))
        self.map_view_x -= dx / self.map_zoom
        self.map_view_y -= dy / self.map_zoom
        self._clamp_map_view()

    def end_pan(self) -> None:
        self._is_panning = False
        self._pan_last_logical = None

    def window_to_logical(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        if self._window_w == self._logical_w and self._window_h == self._logical_h:
            return int(pos[0]), int(pos[1])
        if not self._viewport_rect.collidepoint(pos):
            return -1, -1
        lx = (pos[0] - self._viewport_rect.x) / max(self._viewport_scale, 1e-6)
        ly = (pos[1] - self._viewport_rect.y) / max(self._viewport_scale, 1e-6)
        return int(round(lx)), int(round(ly))

    def logical_to_map(self, pos: Tuple[int, int]) -> Optional[Tuple[float, float]]:
        lx, ly = pos
        if lx < 0 or lx >= cfg.MAP_PIXEL_W or ly < 0 or ly >= cfg.MAP_PIXEL_H:
            return None
        if self.map_zoom <= 1.001:
            return float(lx), float(ly)
        return float(self.map_view_x + lx / self.map_zoom), float(self.map_view_y + ly / self.map_zoom)

    def map_to_logical(self, mx: float, my: float) -> Tuple[int, int]:
        """Convert unzoomed map pixel coordinates into current logical canvas coordinates (zoom-aware!)."""
        if self.map_zoom <= 1.001:
            return int(round(mx)), int(round(my))
        return int(round((mx - self.map_view_x) * self.map_zoom)), int(round((my - self.map_view_y) * self.map_zoom))

    def window_to_map(self, pos: Tuple[int, int]) -> Optional[Tuple[float, float]]:
        return self.logical_to_map(self.window_to_logical(pos))

    def _get_logical_mouse_pos(self) -> Tuple[int, int]:
        return self.window_to_logical(pygame.mouse.get_pos())

    def _get_map_mouse_pos(self) -> Optional[Tuple[int, int]]:
        mpos = self.window_to_map(pygame.mouse.get_pos())
        if mpos is None:
            return None
        return int(round(mpos[0])), int(round(mpos[1]))

    def _present_frame(self, overlay_drawer=None) -> None:
        """Present logical canvas (with optional map zoom crop, sharp logical overlays & aspect-preserving scaling)."""
        src = self.screen
        if self.map_zoom > 1.001:
            if self._compose_surf is None or self._compose_surf.get_size() != (self._logical_w, self._logical_h):
                self._compose_surf = pygame.Surface((self._logical_w, self._logical_h))
            # Keep right dashboard 1:1 crystal clear
            panel_rect = pygame.Rect(cfg.MAP_PIXEL_W, 0, self._logical_w - cfg.MAP_PIXEL_W, self._logical_h)
            self._compose_surf.blit(self.screen, panel_rect.topleft, panel_rect)
            # Crop & smooth-zoom map region
            vw = max(16, int(round(cfg.MAP_PIXEL_W / self.map_zoom)))
            vh = max(16, int(round(cfg.MAP_PIXEL_H / self.map_zoom)))
            vx = max(0, min(cfg.MAP_PIXEL_W - vw, int(round(self.map_view_x))))
            vy = max(0, min(cfg.MAP_PIXEL_H - vh, int(round(self.map_view_y))))
            sub = self.screen.subsurface(pygame.Rect(vx, vy, vw, vh))
            zoomed_map = pygame.transform.smoothscale(sub, (cfg.MAP_PIXEL_W, cfg.MAP_PIXEL_H))
            self._compose_surf.blit(zoomed_map, (0, 0))
            # Subtle zoom badge in bottom-left corner of map
            C = cfg.COLORS
            z_txt = self.font_tiny.render(f"Zoom {self.map_zoom:.2f}x | Kéo chuột phải | [Z] 100%", True, C["white"])
            z_rect = z_txt.get_rect(bottomleft=(10, cfg.MAP_PIXEL_H - 8)).inflate(10, 4)
            z_bg = pygame.Surface(z_rect.size, pygame.SRCALPHA)
            z_bg.fill((*C["bg_panel"], 215))
            self._compose_surf.blit(z_bg, z_rect.topleft)
            pygame.draw.rect(self._compose_surf, C["gold_trim"], z_rect, 1, border_radius=4)
            self._compose_surf.blit(z_txt, z_txt.get_rect(center=z_rect.center))
            src = self._compose_surf

        if overlay_drawer is not None:
            overlay_drawer(src)

        if self._window_w == self._logical_w and self._window_h == self._logical_h:
            self._display_screen.blit(src, (0, 0))
        else:
            self._display_screen.fill(cfg.COLORS["bg_panel"])
            scaled = pygame.transform.smoothscale(src, self._viewport_rect.size)
            self._display_screen.blit(scaled, self._viewport_rect.topleft)
        pygame.display.flip()

    @staticmethod
    def world_to_screen(x: float, y: float) -> Tuple[int, int]:
        px = int(round(x * cfg.PIXELS_PER_METER))
        py = int(round((cfg.MAP_HEIGHT - y) * cfg.PIXELS_PER_METER))
        return px, py

    def screen_to_world(self, px: int, py: int) -> Optional[Tuple[float, float]]:
        mpos = self.window_to_map((px, py))
        if mpos is None:
            return None
        mx, my = mpos
        return float(mx / cfg.PIXELS_PER_METER), float(cfg.MAP_HEIGHT - (my / cfg.PIXELS_PER_METER))

    @staticmethod
    def world_rect_to_pygame(x: float, y: float, w: float, h: float) -> pygame.Rect:
        sx = int(round(x * cfg.PIXELS_PER_METER))
        sy = int(round((cfg.MAP_HEIGHT - (y + h)) * cfg.PIXELS_PER_METER))
        sw = max(1, int(round(w * cfg.PIXELS_PER_METER)))
        sh = max(1, int(round(h * cfg.PIXELS_PER_METER)))
        return pygame.Rect(sx, sy, sw, sh)

    # ------------------------------------------------------------------
    # Hoi An 2.5D Architectural Drawing Primitives (Pre-Baked Once)
    # ------------------------------------------------------------------
    @staticmethod
    def _shadow_rect(surf: pygame.Surface, rect: pygame.Rect, offset=(3, 3), alpha=44, radius=5) -> None:
        sh = pygame.Surface((rect.w + 4, rect.h + 4), pygame.SRCALPHA)
        pygame.draw.rect(sh, (*cfg.COLORS["shadow"], alpha), (0, 0, rect.w, rect.h), border_radius=radius)
        surf.blit(sh, (rect.x + offset[0], rect.y + offset[1]))

    @staticmethod
    def _shadow_circle(surf: pygame.Surface, center: Tuple[int, int], rad: int, offset=(3, 3), alpha=44) -> None:
        sh = pygame.Surface((rad * 2 + 4, rad * 2 + 4), pygame.SRCALPHA)
        pygame.draw.circle(sh, (*cfg.COLORS["shadow"], alpha), (rad + 2, rad + 2), rad)
        surf.blit(sh, (center[0] - rad - 2 + offset[0], center[1] - rad - 2 + offset[1]))

    @staticmethod
    def _wood_planks(
        surf: pygame.Surface,
        rect: pygame.Rect,
        c1: Tuple[int, int, int],
        c2: Tuple[int, int, int],
        seam: Tuple[int, int, int],
        plank_w: int = 16,
        horizontal: bool = False,
    ) -> None:
        pygame.draw.rect(surf, c1, rect)
        if horizontal:
            for i, py in enumerate(range(rect.top, rect.bottom, plank_w)):
                h = min(plank_w, rect.bottom - py)
                if i % 2 == 0:
                    pygame.draw.rect(surf, c2, (rect.left, py, rect.w, h))
                pygame.draw.line(surf, seam, (rect.left, py), (rect.right, py), 1)
        else:
            for i, px in enumerate(range(rect.left, rect.right, plank_w)):
                w = min(plank_w, rect.right - px)
                if i % 2 == 0:
                    pygame.draw.rect(surf, c2, (px, rect.top, w, rect.h))
                pygame.draw.line(surf, seam, (px, rect.top), (px, rect.bottom), 1)

    @staticmethod
    def _indochine_tiles(
        surf: pygame.Surface,
        rect: pygame.Rect,
        base: Tuple[int, int, int],
        accent: Tuple[int, int, int],
        motif: Tuple[int, int, int],
        tile_px: int = 22,
    ) -> None:
        pygame.draw.rect(surf, base, rect)
        for tx in range(rect.left, rect.right, tile_px):
            for ty in range(rect.top, rect.bottom, tile_px):
                tw = min(tile_px, rect.right - tx)
                th = min(tile_px, rect.bottom - ty)
                pygame.draw.rect(surf, accent, (tx, ty, tw, th), 1)
                if tw >= tile_px - 2 and th >= tile_px - 2:
                    mx, my = tx + tile_px // 2, ty + tile_px // 2
                    d = tile_px // 3
                    pygame.draw.polygon(surf, motif, [(mx, my - d), (mx + d, my), (mx, my + d), (mx - d, my)], 1)
                    pygame.draw.circle(surf, motif, (mx, my), 2)

    def _draw_chair_25d(
        self,
        surf: pygame.Surface,
        rect_spec: cfg.RectSpec,
        seat_col: Tuple[int, int, int],
        frame_col: Tuple[int, int, int],
        back_side: str,
    ) -> None:
        r = self.world_rect_to_pygame(rect_spec.x, rect_spec.y, rect_spec.w, rect_spec.h)
        self._shadow_rect(surf, r, offset=(2, 2), alpha=36, radius=3)
        pygame.draw.rect(surf, seat_col, r, border_radius=3)
        pygame.draw.rect(surf, frame_col, r, 1, border_radius=3)
        bt = max(3, min(r.w, r.h) // 3)
        if back_side == "N":
            pygame.draw.rect(surf, frame_col, (r.x, r.y, r.w, bt), border_radius=2)
        elif back_side == "S":
            pygame.draw.rect(surf, frame_col, (r.x, r.bottom - bt, r.w, bt), border_radius=2)
        elif back_side == "W":
            pygame.draw.rect(surf, frame_col, (r.x, r.y, bt, r.h), border_radius=2)
        elif back_side == "E":
            pygame.draw.rect(surf, frame_col, (r.right - bt, r.y, bt, r.h), border_radius=2)

    def _draw_bougainvillea(self, surf: pygame.Surface, wx: float, wy: float, rad_m: float, seed_val: int) -> None:
        rng = np.random.default_rng(seed_val)
        cx, cy = self.world_to_screen(wx, wy)
        r = max(7, int(round(rad_m * cfg.PIXELS_PER_METER)))
        self._shadow_circle(surf, (cx, cy), r, offset=(3, 3), alpha=42)
        pygame.draw.circle(surf, cfg.COLORS["planter_pot"], (cx, cy), r)
        pygame.draw.circle(surf, cfg.COLORS["wood_border"], (cx, cy), r, 2)
        for _ in range(8):
            ox = int(rng.uniform(-r * 0.45, r * 0.45))
            oy = int(rng.uniform(-r * 0.45, r * 0.45))
            lr = max(2, int(rng.uniform(r * 0.32, r * 0.50)))
            col = cfg.COLORS["planter_leaf"] if rng.random() < 0.5 else cfg.COLORS["planter_leaf_light"]
            pygame.draw.circle(surf, col, (cx + ox, cy + oy), lr)
        blossoms = (cfg.COLORS["boug_1"], cfg.COLORS["boug_2"], cfg.COLORS["boug_3"], cfg.COLORS["boug_4"])
        for _ in range(8):
            ox = int(rng.uniform(-r * 0.56, r * 0.56))
            oy = int(rng.uniform(-r * 0.56, r * 0.56))
            pygame.draw.circle(surf, blossoms[int(rng.integers(0, len(blossoms)))], (cx + ox, cy + oy), max(2, int(r * 0.22)))

    def _draw_lantern(self, surf: pygame.Surface, wx: float, wy: float, col_key: str) -> None:
        cx, cy = self.world_to_screen(wx, wy)
        glow_r, sz = 26, 6
        glow = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
        for r in range(glow_r, 2, -4):
            a = int(30 * (1.0 - r / glow_r) ** 1.4)
            pygame.draw.circle(glow, (*cfg.COLORS["lantern_rib"], a), (glow_r, glow_r), r)
        surf.blit(glow, (cx - glow_r, cy - glow_r))
        pygame.draw.circle(surf, cfg.COLORS["lantern_rim"], (cx, cy), sz + 1)
        pygame.draw.circle(surf, cfg.COLORS[col_key], (cx, cy), sz)
        pygame.draw.circle(surf, cfg.COLORS["lantern_rib"], (cx, cy), sz, 1)
        for k in range(6):
            ang = k * math.pi / 3.0
            pygame.draw.line(
                surf, cfg.COLORS["lantern_rib"], (cx, cy),
                (cx + int(sz * math.cos(ang)), cy + int(sz * math.sin(ang))), 1
            )
        pygame.draw.circle(surf, cfg.COLORS["lantern_core"], (cx, cy), 2)

    def _bake_static_map(self) -> None:
        surf = self._static_surface
        C = cfg.COLORS

        # 1. Main Dining Honey-Teak Timber Floor
        self._wood_planks(surf, pygame.Rect(0, 0, cfg.MAP_PIXEL_W, cfg.MAP_PIXEL_H), C["teak_1"], C["teak_2"], C["teak_seam"], 16, False)
        for jx in range(0, cfg.MAP_PIXEL_W, 32):
            for jy in range((jx // 32) % 2 * 24, cfg.MAP_PIXEL_H, 48):
                pygame.draw.line(surf, C["teak_seam"], (jx, jy), (jx + 16, jy), 1)

        # 2. VIP Rooms 1 & 2 (Mahogany parquet + Royal Crimson Brocade Rugs)
        for z_rect, rug_rect in ((cfg.ZONE_VIP_1, cfg.VIP_RUG_RECTS[0]), (cfg.ZONE_VIP_2, cfg.VIP_RUG_RECTS[1])):
            vr = self.world_rect_to_pygame(*z_rect)
            self._wood_planks(surf, vr, C["vip_wood_1"], C["vip_wood_2"], C["vip_wood_seam"], 14, True)
            rug = self.world_rect_to_pygame(*rug_rect)
            self._shadow_rect(surf, rug, offset=(3, 3), alpha=38, radius=6)
            pygame.draw.rect(surf, C["vip_rug"], rug, border_radius=6)
            pygame.draw.rect(surf, C["vip_rug_gold"], rug, 3, border_radius=6)
            inner = rug.inflate(-8, -8)
            pygame.draw.rect(surf, C["vip_rug_inner"], inner, 1, border_radius=4)
            for corner in (inner.topleft, inner.topright, inner.bottomleft, inner.bottomright):
                dx = 7 if corner[0] == inner.left else -7
                dy = 7 if corner[1] == inner.top else -7
                pygame.draw.circle(surf, C["vip_rug_gold"], (corner[0] + dx, corner[1] + dy), 4)

        # 3. Kitchen (Heritage celadon checkerboard + stove + glowing clay hearth oven + sinks + food trays)
        kr = self.world_rect_to_pygame(*cfg.ZONE_KITCHEN)
        pygame.draw.rect(surf, C["kitchen_tile_1"], kr)
        tpx = 18
        for tx in range(kr.left, kr.right, tpx):
            for ty in range(kr.top, kr.bottom, tpx):
                if ((tx // tpx) + (ty // tpx)) % 2 == 0:
                    pygame.draw.rect(surf, C["kitchen_tile_2"], (tx, ty, min(tpx, kr.right - tx), min(tpx, kr.bottom - ty)))
        prep = self.world_rect_to_pygame(*cfg.KITCHEN_PREP_RECT)
        pygame.draw.rect(surf, C["kitchen_steel"], prep, border_radius=3)
        pygame.draw.rect(surf, C["kitchen_steel_border"], prep, 2, border_radius=3)
        stove = self.world_rect_to_pygame(*cfg.KITCHEN_STOVE_RECT)
        pygame.draw.rect(surf, C["kitchen_stove"], stove, border_radius=3)
        for bx, by in cfg.KITCHEN_BURNER_CENTERS:
            pygame.draw.circle(surf, C["kitchen_burner"], self.world_to_screen(bx, by), 9)
            pygame.draw.circle(surf, C["kitchen_flame"], self.world_to_screen(bx, by), 4)
        ov_c = self.world_to_screen(*cfg.KITCHEN_OVEN_CENTER)
        pygame.draw.circle(surf, C["oven_brick"], ov_c, 19)
        pygame.draw.circle(surf, C["oven_mid"], ov_c, 14)
        pygame.draw.circle(surf, C["oven_glow"], ov_c, 8)
        pygame.draw.circle(surf, C["oven_core"], ov_c, 4)
        for board_rect in cfg.KITCHEN_BOARDS:
            pygame.draw.rect(surf, C["kitchen_board"], self.world_rect_to_pygame(*board_rect), border_radius=2)
        pygame.draw.rect(surf, C["kitchen_sink"], self.world_rect_to_pygame(*cfg.KITCHEN_SINK_RECT), border_radius=3)
        for basin_rect in cfg.KITCHEN_SINK_BASINS:
            pygame.draw.rect(surf, C["kitchen_water"], self.world_rect_to_pygame(*basin_rect), border_radius=2)
        for tx_f, ty_f in cfg.KITCHEN_PASS_TRAYS:
            pygame.draw.circle(surf, C["tray_dish"], self.world_to_screen(tx_f, ty_f), 8)
            pygame.draw.circle(surf, C["tray_food"], self.world_to_screen(tx_f, ty_f), 5)

        # 4. Tea & Bar Area (Golden Indochine tiles + woven rattan stools)
        self._indochine_tiles(surf, self.world_rect_to_pygame(*cfg.ZONE_BAR), C["bar_tile_1"], C["bar_tile_2"], C["bar_motif"], 22)
        for sx, sy in cfg.BAR_STOOL_POSITIONS:
            sc = self.world_to_screen(sx, sy)
            self._shadow_circle(surf, sc, 7, offset=(2, 2), alpha=36)
            pygame.draw.circle(surf, C["stool_top"], sc, 7)
            pygame.draw.circle(surf, C["stool_rim"], sc, 7, 1)
            pygame.draw.circle(surf, C["stool_inner"], sc, 3)

        # 5. Robot Charging Station (5 Bays S1-S5)
        cr = self.world_rect_to_pygame(*cfg.ZONE_CHARGING)
        self._indochine_tiles(surf, cr, C["charge_tile_1"], C["charge_tile_2"], C["charge_motif"], 22)
        pygame.draw.rect(surf, C["charge_border"], cr, 2)

        # 6. Restrooms (WC)
        wcr = self.world_rect_to_pygame(*cfg.ZONE_WC)
        self._indochine_tiles(surf, wcr, C["wc_tile_1"], C["wc_tile_2"], C["wc_motif"], 18)
        for tr_w in cfg.WC_TOILET_RECTS:
            er = self.world_rect_to_pygame(*tr_w)
            pygame.draw.ellipse(surf, C["wc_fixture"], er)
            pygame.draw.ellipse(surf, C["wc_fixture_border"], er, 1)
        for sr_w in cfg.WC_SINK_RECTS:
            sr = self.world_rect_to_pygame(*sr_w)
            pygame.draw.rect(surf, C["wc_fixture"], sr, border_radius=3)
            pygame.draw.rect(surf, C["wc_fixture_border"], sr, 1, border_radius=3)

        # 7. Entrance & Reception (Indochine turquoise-cream cement tiles + antique benches)
        self._indochine_tiles(surf, self.world_rect_to_pygame(*cfg.ZONE_ENTRANCE), C["ent_tile_1"], C["ent_tile_2"], C["ent_motif"], 22)
        for bx, by, bw, bh in cfg.RECEPTION_BENCHES:
            br = self.world_rect_to_pygame(bx, by, bw, bh)
            self._shadow_rect(surf, br, offset=(3, 3), alpha=38, radius=4)
            pygame.draw.rect(surf, C["bench_wood"], br, border_radius=4)
            pygame.draw.rect(surf, C["bench_cushion"], br.inflate(-5, -5), border_radius=3)
            pygame.draw.rect(surf, C["bench_border"], br, 2, border_radius=4)

        # 8. Outdoor Patio (Weathered green timber deck)
        self._wood_planks(surf, self.world_rect_to_pygame(*cfg.ZONE_PATIO), C["patio_1"], C["patio_2"], C["patio_seam"], 13, True)

        # Center patterned Indochine carpet beneath B5
        rug_b5 = self.world_rect_to_pygame(*cfg.CENTER_B5_RUG)
        self._shadow_rect(surf, rug_b5, offset=(3, 3), alpha=36, radius=5)
        pygame.draw.rect(surf, C["b5_rug"], rug_b5, border_radius=5)
        pygame.draw.rect(surf, C["b5_rug_border"], rug_b5, 2, border_radius=5)
        pygame.draw.rect(surf, C["b5_rug_inner"], rug_b5.inflate(-9, -9), 1, border_radius=3)

        # 9. Five Charging Docks (S1-S5) + Kitchen Pickup Bay
        pad_h = 0.5 * cfg.DOCK_PAD_SIZE
        for i, (dx, dy) in enumerate(self.env.charging_docks, start=1):
            dr = self.world_rect_to_pygame(dx - pad_h, dy - pad_h, cfg.DOCK_PAD_SIZE, cfg.DOCK_PAD_SIZE)
            self._shadow_rect(surf, dr, offset=(2, 2), alpha=34, radius=5)
            pygame.draw.rect(surf, C["dock_body"], dr, border_radius=5)
            pygame.draw.rect(surf, C["dock_rail"], dr.inflate(-5, -5), 2, border_radius=3)
            pygame.draw.rect(surf, C["dock_border"], dr, 2, border_radius=5)
            lbl = self.font_small.render(f"S{i}", True, C["dock_text"])
            surf.blit(lbl, lbl.get_rect(center=dr.center))

        pk = self.world_to_screen(*self.env.kitchen_pickup)
        # Clean Call-Up robot pickup queue floor markers (Q2 ready spot + Q3 outer south -> PICKUP)
        q_slots = cfg.ROBOT_PICKUP_QUEUE_SLOTS
        for qi in range(1, min(3, len(q_slots))):
            qx, qy = self.world_to_screen(*q_slots[qi])
            px_prev, py_prev = self.world_to_screen(*q_slots[qi - 1])
            q_surf = pygame.Surface((26, 26), pygame.SRCALPHA)
            pygame.draw.circle(q_surf, (*C["pickup_fill"], 115), (13, 13), 11)
            pygame.draw.circle(q_surf, (*C["pickup_border"], 150), (13, 13), 11, 1)
            surf.blit(q_surf, (qx - 13, qy - 13))
            ql = self.font_tiny.render(f"Q{qi + 1}", True, C["pickup_text"])
            surf.blit(ql, ql.get_rect(center=(qx, qy)))
            # Gentle directional guide dot pointing toward next slot up the queue
            mx = int(round(0.5 * (qx + px_prev)))
            my = int(round(0.5 * (qy + py_prev)))
            pygame.draw.circle(surf, C["pickup_border"], (mx, my), 2)

        pygame.draw.circle(surf, C["pickup_fill"], pk, 15)
        pygame.draw.circle(surf, C["pickup_border"], pk, 15, 2)
        pk_lbl = self.font_tiny.render("PICKUP", True, C["pickup_text"])
        surf.blit(pk_lbl, pk_lbl.get_rect(center=pk))

        # 10. Heritage Ochre Walls, Counter, Bar, Lattice Screen & Planter Dividers
        for w in self.env.walls:
            r = self.world_rect_to_pygame(w.x, w.y, w.w, w.h)
            if w.kind == "wall":
                pygame.draw.rect(surf, C["wall_ochre"], r)
                pygame.draw.rect(surf, C["wall_wood_trim"], r, 2)
            elif w.kind == "planter_wall":
                pygame.draw.rect(surf, C["planter_pot"], r)
                pygame.draw.rect(surf, C["planter_leaf"], r.inflate(-2, -2))
            elif w.kind == "counter":
                self._shadow_rect(surf, r, offset=(3, 3), alpha=42, radius=3)
                pygame.draw.rect(surf, C["counter_body"], r, border_radius=3)
                pygame.draw.rect(surf, C["counter_trim"], r, 2, border_radius=3)
            elif w.kind in ("bar", "bar_back", "reception_desk"):
                self._shadow_rect(surf, r, offset=(3, 3), alpha=40, radius=4)
                pygame.draw.rect(surf, C["wood_dark"], r, border_radius=4)
                pygame.draw.rect(surf, C["wood_inlay"], r.inflate(-5, -5), 1, border_radius=2)
                pygame.draw.rect(surf, C["wood_border"], r, 2, border_radius=4)
            elif w.kind == "lattice_screen":
                self._shadow_rect(surf, r, offset=(2, 3), alpha=36, radius=2)
                pygame.draw.rect(surf, C["lattice_body"], r, border_radius=2)
                for lx in range(r.left + 7, r.right - 3, 9):
                    pygame.draw.line(surf, C["wood_inlay"], (lx, r.top + 1), (lx, r.bottom - 1), 1)
            elif w.kind == "planter_box":
                self._shadow_rect(surf, r, offset=(3, 3), alpha=38, radius=4)
                pygame.draw.rect(surf, C["planter_pot"], r, border_radius=4)
                pygame.draw.rect(surf, C["planter_leaf"], r.inflate(-5, -5), border_radius=3)
                if r.w > r.h:
                    for fx in range(r.left + 10, r.right - 6, 16):
                        pygame.draw.circle(surf, C["boug_1"], (fx, r.centery - 2), 3)
                        pygame.draw.circle(surf, C["planter_leaf_light"], (fx + 6, r.centery + 2), 3)
                else:
                    for fy in range(r.top + 10, r.bottom - 6, 16):
                        pygame.draw.circle(surf, C["boug_1"], (r.centerx + 2, fy), 3)
                        pygame.draw.circle(surf, C["planter_leaf_light"], (r.centerx - 2, fy + 6), 3)

        # Entrance Glass Double Doors, 5 Dedicated Exit Doors (Jade-Green Hoi An Exits) & Open Archway Sills
        ex, ey, ew, eh = cfg.ENTRANCE_DOOR_RECT
        pygame.draw.rect(surf, C["door_frame"], self.world_rect_to_pygame(ex, ey, ew, eh))
        pygame.draw.rect(surf, C["door_glass"], self.world_rect_to_pygame(ex + 0.14, ey + 0.06, ew - 0.28, eh - 0.12))
        for ed in cfg.EXIT_DOORS:
            dx_e, dy_e, dw_e, dh_e = ed.door_rect
            dr_px = self.world_rect_to_pygame(dx_e, dy_e, dw_e, dh_e)
            pygame.draw.rect(surf, C["exit_door_frame"], dr_px)
            pygame.draw.rect(surf, C["exit_door_glass"], dr_px.inflate(-4, -4))
            # Subtle translucent jade floor threshold mat right inside the exit door
            ep_px = self.world_to_screen(*ed.exit_point)
            mat_w, mat_h = (28, 12) if ed.arrow_dir in ("N", "S") else (12, 28)
            mat_s = pygame.Surface((mat_w, mat_h), pygame.SRCALPHA)
            pygame.draw.rect(mat_s, (*C["exit_mat"], 95), (0, 0, mat_w, mat_h), border_radius=3)
            pygame.draw.rect(mat_s, (*C["exit_door_frame"], 180), (0, 0, mat_w, mat_h), 1, border_radius=3)
            surf.blit(mat_s, mat_s.get_rect(center=ep_px))
            # Crisp directional exit arrow triangle pointing straight out the exit door
            ax_d, ay_d = ep_px
            if ed.arrow_dir == "S":
                tri = [(ax_d - 5, ay_d - 2), (ax_d + 5, ay_d - 2), (ax_d, ay_d + 4)]
            elif ed.arrow_dir == "N":
                tri = [(ax_d - 5, ay_d + 2), (ax_d + 5, ay_d + 2), (ax_d, ay_d - 4)]
            elif ed.arrow_dir == "E":
                tri = [(ax_d - 2, ay_d - 5), (ax_d - 2, ay_d + 5), (ax_d + 4, ay_d)]
            else:
                tri = [(ax_d + 2, ay_d - 5), (ax_d + 2, ay_d + 5), (ax_d - 4, ay_d)]
            pygame.draw.polygon(surf, C["sign_exit_fg"], tri)
        for dx, dy, dw, dh, col_key in cfg.DOOR_THRESHOLDS:
            pygame.draw.rect(surf, C[col_key], self.world_rect_to_pygame(dx, dy, dw, dh))

        # 11. All 17 Tables (Square, Round with Teapot, Booths, 20-Seat VIP Porcelain, Silk Parasols)
        for tbl in self.env.tables:
            cx, cy = tbl.center
            if tbl.shape == "booth":
                for ch in tbl.chairs:
                    br = self.world_rect_to_pygame(ch.x, ch.y, ch.w, ch.h)
                    self._shadow_rect(surf, br, offset=(2, 3), alpha=40, radius=4)
                    pygame.draw.rect(surf, C["booth_outer"], br, border_radius=4)
                    pygame.draw.rect(surf, C["booth_cushion"], br.inflate(-6, -6), border_radius=3)
                    pygame.draw.rect(surf, C["booth_border"], br, 2, border_radius=4)
            else:
                scol = C["vip_chair_seat"] if tbl.is_vip else C["chair_seat"]
                fcol = C["vip_chair_frame"] if tbl.is_vip else C["chair_frame"]
                for seat in tbl.seats:
                    self._draw_chair_25d(surf, seat.chair_rect, scol, fcol, seat.back_side)

            if tbl.shape in ("round", "umbrella"):
                sc = self.world_to_screen(cx, cy)
                rad = int(round(tbl.radius * cfg.PIXELS_PER_METER))
                self._shadow_circle(surf, sc, rad, offset=(4, 4), alpha=44)
                pygame.draw.circle(surf, C["table_outer"], sc, rad)
                pygame.draw.circle(surf, C["table_inner"], sc, rad - 3)
                pygame.draw.circle(surf, C["table_border"], sc, rad, 2)
                if tbl.shape == "round":
                    pygame.draw.circle(surf, C["porcelain_white"], (sc[0] - 9, sc[1] - 8), 3)
                    pygame.draw.circle(surf, C["porcelain_white"], (sc[0] + 9, sc[1] + 8), 3)
                    pygame.draw.circle(surf, C["teapot_jade"], (sc[0] + 8, sc[1] - 7), 3)
                else:
                    u_rad = int(rad * 1.24)
                    self._shadow_circle(surf, sc, u_rad, offset=(4, 4), alpha=40)
                    for k in range(10):
                        a0 = k * 2.0 * math.pi / 10.0
                        a1 = (k + 1) * 2.0 * math.pi / 10.0
                        pcol = C["parasol_cream"] if k % 2 == 0 else C["parasol_crimson"]
                        pts = [
                            sc,
                            (sc[0] + int(u_rad * math.cos(a0)), sc[1] + int(u_rad * math.sin(a0))),
                            (sc[0] + int(u_rad * math.cos(a1)), sc[1] + int(u_rad * math.sin(a1))),
                        ]
                        pygame.draw.polygon(surf, pcol, pts)
                    pygame.draw.circle(surf, C["wood_border"], sc, u_rad, 2)
                    pygame.draw.circle(surf, C["gold_trim"], sc, 4)
            else:
                tw, th = tbl.size
                tr = self.world_rect_to_pygame(cx - tw / 2.0, cy - th / 2.0, tw, th)
                self._shadow_rect(surf, tr, offset=(4, 4), alpha=44, radius=6)
                ocol = C["vip_table_outer"] if tbl.is_vip else C["table_outer"]
                icol = C["vip_table_inner"] if tbl.is_vip else C["table_inner"]
                bcol = C["gold_trim"] if tbl.is_vip else C["table_border"]
                pygame.draw.rect(surf, ocol, tr, border_radius=6)
                pygame.draw.rect(surf, icol, tr.inflate(-5, -5), border_radius=4)
                pygame.draw.rect(surf, bcol, tr, 2, border_radius=6)

                if tbl.is_vip:
                    runner = self.world_rect_to_pygame(cx - tw * 0.45, cy - 0.18, tw * 0.90, 0.36)
                    pygame.draw.rect(surf, C["vip_runner"], runner, border_radius=3)
                    pygame.draw.rect(surf, C["vip_rug_gold"], runner, 1, border_radius=3)
                    for seat in tbl.seats:
                        scx, scy = seat.seat_center
                        px = cx + float(np.clip(scx - cx, -tw / 2.0 + 0.21, tw / 2.0 - 0.21))
                        py = cy + float(np.clip(scy - cy, -th / 2.0 + 0.21, th / 2.0 - 0.21))
                        psc = self.world_to_screen(px, py)
                        pygame.draw.circle(surf, C["porcelain_white"], psc, 4)
                        pygame.draw.circle(surf, C["porcelain_blue"], psc, 2)
                else:
                    rr = tr.inflate(-14, -14)
                    if rr.w > 6 and rr.h > 6:
                        pygame.draw.rect(surf, C["table_runner"], rr, 1, border_radius=2)

            # Heritage table number tag
            txt = self.font_table.render(tbl.label, True, C["table_pill_text"])
            lrect = txt.get_rect(center=self.world_to_screen(cx, cy)).inflate(9, 3)
            pcol = C["table_pill_vip"] if tbl.is_vip else C["table_pill_reg"]
            pygame.draw.rect(surf, pcol, lrect, border_radius=4)
            pygame.draw.rect(surf, C["gold_trim"], lrect, 1, border_radius=4)
            surf.blit(txt, txt.get_rect(center=lrect.center))
            pygame.draw.circle(surf, C["service_dot"], self.world_to_screen(*tbl.service_point), 3, 1)

        # 12. Blooming Hoi An Bougainvillea Potted Plants
        for px, py, pr, sd in cfg.DECOR_PLANTS:
            self._draw_bougainvillea(surf, px, py, pr, sd)

        # 13. Glowing Hoi An Silk Lanterns
        for lx, ly, col_key in cfg.HOI_AN_LANTERNS:
            self._draw_lantern(surf, lx, ly, col_key)

        # 14. Vietnamese Heritage Wooden Signboards + 5 Crisp Emerald Exit Badges (drawn last -> 0 clipping!)
        font_map = {"zone": self.font_zone, "lbl": self.font_table, "sm": self.font_small}
        for text, pos, fg_key, bg_key, f_key in cfg.ZONE_SIGNBOARDS:
            img = font_map[f_key].render(text, True, C[fg_key])
            bg = img.get_rect(center=self.world_to_screen(*pos)).inflate(8, 3)
            s = pygame.Surface(bg.size, pygame.SRCALPHA)
            s.fill((*C[bg_key], 232))
            surf.blit(s, bg.topleft)
            pygame.draw.rect(surf, C["gold_trim"], bg, 1, border_radius=4)
            surf.blit(img, img.get_rect(center=bg.center))
        for ed in cfg.EXIT_DOORS:
            img = self.font_tiny.render(ed.label, True, C["sign_exit_fg"])
            bg = img.get_rect(center=self.world_to_screen(*ed.badge_pos)).inflate(7, 2)
            pygame.draw.rect(surf, C["sign_exit_bg"], bg, border_radius=4)
            pygame.draw.rect(surf, C["gold_trim"], bg, 1, border_radius=4)
            surf.blit(img, img.get_rect(center=bg.center))

    def _build_buttons(self) -> List[UIButton]:
        x0 = cfg.MAP_PIXEL_W + 12
        bw = cfg.SIDE_PANEL_W - 24
        half_w = (bw - 6) // 2
        third_w = (bw - 12) // 3
        return [
            UIButton("toggle_planner", "[G] Planner: A*", pygame.Rect(x0, 44, bw, 28), cfg.COLORS["btn_active"]),
            UIButton("add_customer", "[+] Thêm khách (P)", pygame.Rect(x0, 78, half_w, 28), cfg.COLORS["btn_green"]),
            UIButton("rem_customer", "[-] Bớt khách", pygame.Rect(x0 + half_w + 6, 78, half_w, 28), cfg.COLORS["btn_red"]),
            UIButton("toggle_lidar", "[L] LiDAR: ON", pygame.Rect(x0, 112, half_w, 26), cfg.COLORS["btn_bg"]),
            UIButton("toggle_map", "[M] Phủ Map: OFF", pygame.Rect(x0 + half_w + 6, 112, half_w, 26), cfg.COLORS["btn_bg"]),
            UIButton("demo_vip", "Đi VIP 1", pygame.Rect(x0, 144, third_w, 26), cfg.COLORS["btn_bg"]),
            UIButton("demo_patio", "Ra Patio P1", pygame.Rect(x0 + third_w + 6, 144, third_w, 26), cfg.COLORS["btn_bg"]),
            UIButton("reset", "[R] Reset", pygame.Rect(x0 + 2 * (third_w + 6), 144, bw - 2 * (third_w + 6), 26), cfg.COLORS["btn_bg"]),
        ]

    def hit_test_button(self, pos: Tuple[int, int]) -> Optional[str]:
        lpos = self.window_to_logical(pos)
        for btn in self.buttons:
            if btn.rect.collidepoint(lpos):
                return btn.key
        return None

    def toggle_map_overlay(self) -> bool:
        self.show_lidar_map_overlay = not self.show_lidar_map_overlay
        self.invalidate_map_cache()
        return self.show_lidar_map_overlay

    def invalidate_map_cache(self) -> None:
        self._cached_minimap_surf = None
        self._cached_overlay_surf = None

    def _refresh_occ_grid_surfaces(self, occ_grid: LidarOccupancyGrid) -> None:
        prob = occ_grid.get_probability_map()
        gray = np.clip((1.0 - prob[::-1, :]) * 255.0, 0, 255).astype(np.uint8)
        rgb = np.repeat(gray.T[:, :, None], 3, axis=2)
        raw_surf = pygame.surfarray.make_surface(rgb)
        self._cached_minimap_surf = pygame.transform.scale(raw_surf, (self._mini_map_rect.w, self._mini_map_rect.h))
        self._cached_pure_map_surf = pygame.transform.scale(raw_surf, (cfg.MAP_PIXEL_W, cfg.MAP_PIXEL_H))
        if self.show_lidar_map_overlay:
            ov = pygame.transform.scale(raw_surf, (cfg.MAP_PIXEL_W, cfg.MAP_PIXEL_H))
            ov.set_alpha(150)
            self._cached_overlay_surf = ov

    # ------------------------------------------------------------------
    # Dynamic Frame Render
    # ------------------------------------------------------------------
    def render(
        self,
        robot: DifferentialRobot,
        lidar_scan: LidarScan,
        occ_grid: LidarOccupancyGrid,
        navigator: GlobalLocalNavigator,
        logger: SimulationLogger,
        fps: float,
    ) -> None:
        self._map_render_frame += 1
        if self._cached_minimap_surf is None or (self._map_render_frame % 3 == 0):
            self._refresh_occ_grid_surfaces(occ_grid)

        C = cfg.COLORS
        # 1. Blit pre-baked Hoi An architectural map
        self.screen.blit(self._static_surface, (0, 0))

        # Optional translucent LiDAR Occupancy Grid overlay ([M])
        if self.show_lidar_map_overlay and self._cached_overlay_surf is not None:
            self.screen.blit(self._cached_overlay_surf, (0, 0))

        # 2. LiDAR rays & hit dots
        if self.show_lidar:
            ox, oy = self.world_to_screen(*lidar_scan.origin)
            for i in range(len(lidar_scan.ray_endpoints)):
                ex, ey = self.world_to_screen(lidar_scan.ray_endpoints[i, 0], lidar_scan.ray_endpoints[i, 1])
                pygame.draw.line(self.screen, C["lidar_ray"], (ox, oy), (ex, ey), 1)
                if lidar_scan.hit_mask[i]:
                    pygame.draw.circle(self.screen, C["lidar_hit"], (ex, ey), 2)

        # 3. Robot trail
        if len(robot.trail) >= 2:
            pts = [self.world_to_screen(px, py) for px, py in robot.trail]
            pygame.draw.lines(self.screen, C["robot_trail"], False, pts, 2)

        # 4. Global Path (A* cyan vs Dijkstra orange)
        if navigator.current_plan and navigator.current_plan.success and len(navigator.current_plan.path) >= 2:
            path_col = C["path_astar"] if navigator.algorithm == "A*" else C["path_dijkstra"]
            pts = [self.world_to_screen(px, py) for px, py in navigator.current_plan.path]
            pygame.draw.lines(self.screen, path_col, False, pts, 3)

        # 5. DWA predicted trajectory arc
        if navigator.last_trajectory is not None and len(navigator.last_trajectory) >= 2:
            tpts = [self.world_to_screen(p[0], p[1]) for p in navigator.last_trajectory]
            pygame.draw.lines(self.screen, C["dwa_traj"], False, tpts, 3)

        # 6. Lookahead carrot & goal crosshair
        if navigator.last_lookahead is not None:
            lx, ly = self.world_to_screen(*navigator.last_lookahead)
            pygame.draw.circle(self.screen, C["lookahead"], (lx, ly), 6, 3)
        if navigator.goal is not None:
            gx, gy = self.world_to_screen(*navigator.goal)
            pygame.draw.circle(self.screen, C["goal"], (gx, gy), 7, 2)
            pygame.draw.line(self.screen, C["goal"], (gx - 6, gy), (gx + 6, gy), 2)
            pygame.draw.line(self.screen, C["goal"], (gx, gy - 6), (gx, gy + 6), 2)

        # 7. Diverse Hoi An Top-Down People (guests with varied outfits/hats/hair + uniformed staff)
        palette = cfg.PEDESTRIAN_PALETTE
        for p in self.env.pedestrians:
            shirt = C["staff_walker"] if p.role == "STAFF_WALKER" else palette[p.style_idx % len(palette)]
            self._draw_person(
                p.x, p.y, p.heading, shirt,
                seated=(p.state == "SEATED"),
                ordered=bool(p.ordered_item),
                is_staff=(p.role == "STAFF_WALKER"),
                ped_id=p.ped_id,
                is_vip=(p.assigned_table in ("VIP 1", "VIP 2")),
                group_member_idx=p.group_member_idx,
            )

        # 8. Table live seated count badges (cleanly offset — zero chair/pill overlap!)
        for tbl in self.env.tables:
            cnt = self.env.get_table_seated_count(tbl.label)
            if cnt > 0:
                tx, ty = self.world_to_screen(*tbl.center)
                if tbl.is_vip:
                    tx, ty = self.world_to_screen(tbl.center[0] + 1.55, tbl.center[1])
                elif tbl.shape == "booth":
                    tx += 26
                elif tbl.shape == "rect" and tbl.size[0] >= 1.50:
                    tx += 23
                elif tbl.shape == "rect" and tbl.size[1] >= 2.00:
                    ty += 17
                elif tbl.shape == "rect":
                    # Compact square Patio table (P2, 4_ns) -> place badge on open west walkway side
                    tx -= 24
                else:
                    # Round / parasol tables -> clean separation from pill and diagonal chairs
                    ty += 17
                b_surf = self.font_tiny.render(f"{cnt}/{tbl.capacity}", True, C["bg_panel"])
                b_rect = b_surf.get_rect(center=(tx, ty)).inflate(6, 2)
                pygame.draw.rect(self.screen, C["order_badge"], b_rect, border_radius=3)
                self.screen.blit(b_surf, b_surf.get_rect(center=b_rect.center))

        # 9. Serving Robot
        self._draw_robot(robot)

        # 10. PAUSED badge
        if self.paused:
            badge = pygame.Rect(cfg.MAP_PIXEL_W // 2 - 75, 12, 150, 28)
            pygame.draw.rect(self.screen, C["pause_badge_bg"], badge, border_radius=6)
            pygame.draw.rect(self.screen, C["white"], badge, 2, border_radius=6)
            ptxt = self.font_body.render("PAUSED [Space]", True, C["white"])
            self.screen.blit(ptxt, ptxt.get_rect(center=badge.center))

        # 11. Right Side Control Panel + Live LiDAR Map
        self._draw_side_panel(robot, lidar_scan, occ_grid, navigator, logger, fps)
        self._present_frame()

    def _draw_person(
        self,
        wx: float,
        wy: float,
        heading: float,
        shirt_col: Tuple[int, int, int],
        seated: bool,
        ordered: bool,
        is_staff: bool,
        ped_id: int = 0,
        is_vip: bool = False,
        group_member_idx: int = 0,
    ) -> None:
        """
        Diverse Hoi An Ancient Town top-down guest & floor-staff renderer (physical r = 0.27 m unchanged):
          - Floor Staff: Hoi An jade-silk tunic + brown waist apron + white collar + wooden order clipboard.
          - VIP Guests: Refined dark-trimmed blazer/Ao Dai lapel + gold accents & elegant hair styles.
          - Diverse Guests (6 archetypes via deterministic ped_id):
              0: Hoi An Conical Palm Hat (Non La) + crimson apex glint
              1: Female high hair bun + golden hairpin (tram cai) + silk collar
              2: Ponytail with contrasting silk ribbon + scarf trim
              3: Broad-shouldered men's collared shirt + short parted hair + glasses
              4: Silver-haired elder in warm traditional vest/cardigan
              5: Tourist cap/sunhat with forward visor + patterned shirt accents
        """
        C = cfg.COLORS
        cx, cy = self.world_to_screen(wx, wy)
        sh_r = max(7, int(round(cfg.PEDESTRIAN_RADIUS * cfg.PIXELS_PER_METER)))
        c, s = math.cos(heading), math.sin(heading)

        def _rot(lx: float, ly: float) -> Tuple[int, int]:
            return cx + int(round(lx * c - ly * s)), cy - int(round(lx * s + ly * c))

        vseed = (ped_id * 37 + group_member_idx * 13 + 7) & 0xFFFF
        archetype = vseed % 6
        skins = ((242, 206, 174), (234, 192, 156), (222, 176, 138), (246, 214, 186))
        skin_col = skins[(vseed >> 3) % len(skins)]
        hairs = ((36, 26, 20), (54, 36, 24), (74, 48, 30), (28, 24, 24))
        hair_col = hairs[(vseed >> 5) % len(hairs)]

        # Subtle realistic shoulder width variation (preserves exact physical radius!)
        if is_staff:
            w_scale, d_scale = 0.96, 0.72
        elif is_vip:
            w_scale = 1.04 if (archetype in (3, 4)) else 0.92
            d_scale = 0.74
        else:
            w_scales = (0.94, 0.89, 0.91, 1.05, 0.98, 0.96)
            w_scale = w_scales[archetype]
            d_scale = 0.72

        # 1. Oriented elliptical shoulders + clothing body
        pts = []
        for k in range(10):
            a = k * 2.0 * math.pi / 10.0
            lx = sh_r * d_scale * math.cos(a)
            ly = sh_r * 1.12 * w_scale * math.sin(a)
            pts.append(_rot(lx, ly))
        body_col = shirt_col
        if is_vip and not is_staff and archetype in (3, 4):
            body_col = (
                max(28, int(shirt_col[0] * 0.42 + 22)),
                max(28, int(shirt_col[1] * 0.42 + 24)),
                max(36, int(shirt_col[2] * 0.42 + 34)),
            )
        pygame.draw.polygon(self.screen, body_col, pts)

        # 2. Outfit details (Staff apron+clipboard | VIP gold collar | Guest shirt accents)
        if is_staff:
            apron_pts = [_rot(sh_r * 0.20, -sh_r * 0.56), _rot(sh_r * 0.72, -sh_r * 0.44),
                         _rot(sh_r * 0.72, sh_r * 0.44), _rot(sh_r * 0.20, sh_r * 0.56)]
            pygame.draw.polygon(self.screen, C["wood_dark"], apron_pts)
            pygame.draw.line(self.screen, C["white"], _rot(sh_r * 0.25, -sh_r * 0.36), _rot(sh_r * 0.25, sh_r * 0.36), 2)
            cb_pts = [_rot(sh_r * 0.35, -sh_r * 0.85), _rot(sh_r * 1.08, -sh_r * 0.85),
                      _rot(sh_r * 1.08, -sh_r * 0.34), _rot(sh_r * 0.35, -sh_r * 0.34)]
            pygame.draw.polygon(self.screen, C["kitchen_board"], cb_pts)
            pygame.draw.polygon(self.screen, C["wood_border"], cb_pts, 1)
            pygame.draw.circle(self.screen, C["white"], _rot(sh_r * 0.72, -sh_r * 0.60), 2)
        elif is_vip:
            pygame.draw.line(self.screen, C["white"], _rot(sh_r * 0.15, -sh_r * 0.42), _rot(sh_r * 0.58, 0.0), 2)
            pygame.draw.line(self.screen, C["white"], _rot(sh_r * 0.15, sh_r * 0.42), _rot(sh_r * 0.58, 0.0), 2)
            pygame.draw.circle(self.screen, C["gold_trim"], _rot(sh_r * 0.32, -sh_r * 0.55), 2)
        elif archetype == 3:
            pygame.draw.line(self.screen, C["porcelain_white"], _rot(sh_r * 0.10, -sh_r * 0.42), _rot(sh_r * 0.48, 0.0), 1)
            pygame.draw.line(self.screen, C["porcelain_white"], _rot(sh_r * 0.10, sh_r * 0.42), _rot(sh_r * 0.48, 0.0), 1)
        elif archetype in (1, 2):
            pygame.draw.line(self.screen, C["gold_trim"], _rot(sh_r * 0.18, -sh_r * 0.44), _rot(sh_r * 0.18, sh_r * 0.44), 2)
        elif archetype == 5:
            pygame.draw.circle(self.screen, C["porcelain_white"], _rot(-sh_r * 0.08, -sh_r * 0.62), 2)
            pygame.draw.circle(self.screen, C["porcelain_white"], _rot(-sh_r * 0.08, sh_r * 0.62), 2)

        outline = C["order_badge"] if (seated and ordered) else (C["white"] if is_staff else (C["gold_trim"] if is_vip else C["person_outline"]))
        pygame.draw.polygon(self.screen, outline, pts, 2)

        # 3. Head, Hair & Distinct Hoi An Headwear
        hd_r = max(4, int(sh_r * (0.56 if archetype in (1, 2) else 0.60)))
        hx, hy = _rot(2.0, 0.0)
        pygame.draw.circle(self.screen, skin_col, (hx, hy), hd_r)

        if is_staff:
            pygame.draw.circle(self.screen, (34, 24, 18), _rot(0.8, 0.0), max(3, hd_r - 1))
            pygame.draw.circle(self.screen, (34, 24, 18), _rot(-hd_r + 1.0, 0.0), 2)
            pygame.draw.circle(self.screen, C["person_outline"], (hx, hy), hd_r, 1)
        elif archetype == 0 and not is_vip:
            hat_r = hd_r + 3
            hat_c = _rot(1.2, 0.0)
            pygame.draw.circle(self.screen, (238, 212, 134), hat_c, hat_r)
            pygame.draw.circle(self.screen, (196, 158, 78), hat_c, max(3, hat_r - 3), 1)
            pygame.draw.circle(self.screen, (148, 106, 44), hat_c, hat_r, 1)
            pygame.draw.circle(self.screen, (182, 56, 48), hat_c, 2)
        elif archetype == 1:
            pygame.draw.circle(self.screen, hair_col, _rot(0.8, 0.0), max(3, hd_r - 1))
            bun_c = _rot(-hd_r + 0.5, 0.0)
            pygame.draw.circle(self.screen, hair_col, bun_c, 3)
            pygame.draw.line(self.screen, C["gold_trim"], _rot(-hd_r + 0.5, -4.0), _rot(-hd_r + 0.5, 4.0), 2)
            pygame.draw.circle(self.screen, C["person_outline"], (hx, hy), hd_r, 1)
        elif archetype == 2:
            pygame.draw.circle(self.screen, hair_col, _rot(0.8, 0.0), max(3, hd_r - 1))
            ribbon_col = C["boug_2"] if not is_vip else C["gold_trim"]
            pygame.draw.circle(self.screen, ribbon_col, _rot(-hd_r + 1.2, 0.0), 2)
            tail_pts = [_rot(-hd_r + 0.5, -1.8), _rot(-hd_r - 3.8, 0.0), _rot(-hd_r + 0.5, 1.8)]
            pygame.draw.polygon(self.screen, hair_col, tail_pts)
            pygame.draw.circle(self.screen, C["person_outline"], (hx, hy), hd_r, 1)
        elif archetype == 3:
            pygame.draw.circle(self.screen, hair_col, _rot(0.5, 0.0), max(3, hd_r - 1))
            pygame.draw.line(self.screen, (36, 42, 52), _rot(hd_r - 0.5, -2.8), _rot(hd_r - 0.5, 2.8), 2)
            pygame.draw.circle(self.screen, C["person_outline"], (hx, hy), hd_r, 1)
        elif archetype == 4:
            pygame.draw.circle(self.screen, (216, 220, 226), _rot(0.8, 0.0), max(3, hd_r - 1))
            pygame.draw.circle(self.screen, (148, 154, 162), _rot(0.2, 0.0), max(2, hd_r - 2), 1)
            pygame.draw.circle(self.screen, C["person_outline"], (hx, hy), hd_r, 1)
        else:
            cap_palette = ((58, 92, 138), (186, 146, 86), (132, 62, 54), (62, 118, 92))
            cap_col = cap_palette[(vseed >> 4) % len(cap_palette)]
            visor_pts = [_rot(hd_r - 1.0, -3.5), _rot(hd_r + 3.2, -2.2), _rot(hd_r + 3.2, 2.2), _rot(hd_r - 1.0, 3.5)]
            pygame.draw.polygon(self.screen, cap_col, visor_pts)
            pygame.draw.circle(self.screen, cap_col, _rot(1.4, 0.0), hd_r)
            pygame.draw.circle(self.screen, C["person_outline"], _rot(1.4, 0.0), hd_r, 1)
            pygame.draw.circle(self.screen, C["porcelain_white"], _rot(1.4, 0.0), 1)

    def _draw_robot(self, robot: DifferentialRobot) -> None:
        C = cfg.COLORS
        cx, cy = self.world_to_screen(robot.x, robot.y)
        r = max(10, int(round(robot.radius * cfg.PIXELS_PER_METER)))

        # Wheels slightly visible on chassis sides
        c, s = math.cos(robot.theta), math.sin(robot.theta)
        half_l = 0.5 * robot.wheelbase
        hl_w = 0.5 * cfg.ROBOT_WHEEL_LENGTH
        hw_w = 0.5 * cfg.ROBOT_WHEEL_WIDTH
        w_loc = np.array([[-hl_w, -hw_w], [hl_w, -hw_w], [hl_w, hw_w], [-hl_w, hw_w]])
        rot = np.array([[c, -s], [s, c]])
        for side in (-1.0, 1.0):
            wx = robot.x - side * half_l * s
            wy = robot.y + side * half_l * c
            w_world = (rot @ w_loc.T).T + np.array([wx, wy])
            pygame.draw.polygon(self.screen, C["robot_wheel"], [self.world_to_screen(p[0], p[1]) for p in w_world])

        # Sleek circular serving-robot chassis + tray + heading nose
        pygame.draw.circle(self.screen, C["robot_bumper"], (cx, cy), r)
        pygame.draw.circle(self.screen, C["robot_body"], (cx, cy), r - 2)
        pygame.draw.circle(self.screen, C["robot_tray"], (cx, cy), max(4, r - 5))
        hx, hy = self.world_to_screen(robot.x + cfg.ROBOT_HEADING_ARROW_M * c, robot.y + cfg.ROBOT_HEADING_ARROW_M * s)
        pygame.draw.line(self.screen, C["robot_heading"], (cx, cy), (hx, hy), 3)
        pygame.draw.circle(self.screen, C["robot_heading"], (hx, hy), 3)

        # Floating mini battery gauge above robot
        bar_w, bar_h = 30, 5
        bx, by = cx - bar_w // 2, cy - r - 10
        pygame.draw.rect(self.screen, C["battery_bg"], (bx - 1, by - 1, bar_w + 2, bar_h + 2), border_radius=2)
        ratio = max(0.0, min(1.0, robot.battery_pct / cfg.BATTERY_MAX))
        bcol = (
            C["battery_ok"] if robot.battery_pct > cfg.BATTERY_LOW_WARN
            else (C["battery_warn"] if robot.battery_pct > cfg.BATTERY_CRITICAL else C["battery_crit"])
        )
        pygame.draw.rect(self.screen, bcol, (bx, by, int(bar_w * ratio), bar_h), border_radius=2)

    def _draw_side_panel(
        self,
        robot: DifferentialRobot,
        lidar_scan: LidarScan,
        occ_grid: LidarOccupancyGrid,
        navigator: GlobalLocalNavigator,
        logger: SimulationLogger,
        fps: float,
    ) -> None:
        C = cfg.COLORS
        panel_rect = pygame.Rect(cfg.MAP_PIXEL_W, 0, cfg.SIDE_PANEL_W, cfg.WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, C["bg_panel"], panel_rect)
        pygame.draw.line(self.screen, C["panel_border"], (cfg.MAP_PIXEL_W, 0), (cfg.MAP_PIXEL_W, cfg.WINDOW_HEIGHT), 2)

        x0 = cfg.MAP_PIXEL_W + 12
        title = self.font_title.render("NHÀ HÀNG PHỐ CỔ HỘI AN — GĐ1", True, C["gold_trim"])
        self.screen.blit(title, (x0, 6))
        sub = self.font_small.render("26×20m | 17 Bàn (2 VIP 20) + 5 Sạc + LiDAR", True, C["text_muted"])
        self.screen.blit(sub, (x0, 26))

        mouse_pos = self._get_logical_mouse_pos()
        for btn in self.buttons:
            if btn.key == "toggle_planner":
                btn.label = f"[G] Planner: {navigator.algorithm}"
                btn.color = C["path_astar"] if navigator.algorithm == "A*" else C["path_dijkstra"]
            elif btn.key == "toggle_lidar":
                btn.label = f"[L] LiDAR: {'ON' if self.show_lidar else 'OFF'}"
            elif btn.key == "toggle_map":
                btn.label = f"[M] Phủ Map: {'ON' if self.show_lidar_map_overlay else 'OFF'}"
                btn.color = C["btn_active"] if self.show_lidar_map_overlay else C["btn_bg"]

            col = C["btn_hover"] if btn.rect.collidepoint(mouse_pos) else btn.color
            pygame.draw.rect(self.screen, col, btn.rect, border_radius=5)
            pygame.draw.rect(self.screen, C["panel_border"], btn.rect, 1, border_radius=5)
            t = self.font_small.render(btn.label, True, C["white"])
            self.screen.blit(t, t.get_rect(center=btn.rect.center))

        # Status strip
        status_rect = pygame.Rect(x0, 176, cfg.SIDE_PANEL_W - 24, 24)
        pygame.draw.rect(self.screen, C["panel_card"], status_rect, border_radius=5)
        pygame.draw.rect(self.screen, C["panel_border"], status_rect, 1, border_radius=5)
        status_msg = self.toast_message if self.toast_message else navigator.last_status
        s_col = C["lookahead"]
        if "Unreachable" in status_msg or "Hết chỗ" in status_msg:
            s_col = C["battery_crit"]
        elif "Reached" in status_msg:
            s_col = C["battery_ok"]
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(status_rect.inflate(-6, 0))
        self.screen.blit(self.font_small.render(f"TT: {status_msg}", True, s_col), (status_rect.x + 8, status_rect.y + 4))
        self.screen.set_clip(prev_clip)

        # Telemetry Card
        card = pygame.Rect(x0, 206, cfg.SIDE_PANEL_W - 24, 250)
        pygame.draw.rect(self.screen, C["panel_card"], card, border_radius=6)
        pygame.draw.rect(self.screen, C["panel_border"], card, 1, border_radius=6)

        nodes = navigator.current_plan.nodes_expanded if navigator.current_plan else 0
        plan_ms = navigator.current_plan.planning_time_ms if navigator.current_plan else 0.0
        seated, walking, staff = self.env.get_customer_counts()
        explored_pct = occ_grid.get_explored_ratio() * 100.0

        rows = [
            ("FPS", f"{fps:.1f}"),
            ("Thuật toán / Nodes", f"{navigator.algorithm} ({nodes} | {plan_ms:.1f}ms)"),
            ("Khách (Ngồi/Đi) + NV", f"{seated} ngồi / {walking} đi | {staff} NV"),
            ("Đơn khách vừa gọi", f"{len(self.env.pending_customer_orders)} đơn"),
            ("Pose (x, y, θ)", f"({robot.x:.1f}, {robot.y:.1f}, {math.degrees(robot.theta):.0f}°)"),
            ("Vận tốc (v, ω)", f"v={robot.v:.2f} m/s, ω={robot.omega:.2f}"),
            ("Pin Robot", f"{robot.battery_pct:.1f}%"),
            ("LiDAR Min Range", f"{lidar_scan.min_range:.2f} m"),
            ("Bản đồ LiDAR đã quét", f"{explored_pct:.1f}%"),
            ("Quãng đường", f"{logger.total_distance_m:.2f} m"),
            ("Re-plan / Suýt VC", f"{navigator.replan_count} / {logger.near_miss_count}"),
            ("Va chạm (Truth)", f"{logger.collision_count}"),
            ("Độ mượt RMS dv", f"{logger.overall_rms_dv:.2f} m/s²"),
        ]

        y = card.y + 7
        for label, val in rows:
            l_surf = self.font_small.render(label + ":", True, C["text_muted"])
            v_col = C["text_primary"]
            if label == "Va chạm (Truth)" and logger.collision_count > 0:
                v_col = C["battery_crit"]
            elif label == "Pin Robot":
                if robot.battery_pct <= cfg.BATTERY_CRITICAL:
                    v_col = C["battery_crit"]
                elif robot.battery_pct <= cfg.BATTERY_LOW_WARN:
                    v_col = C["battery_warn"]
            v_surf = self.font_small.render(val, True, v_col)
            self.screen.blit(l_surf, (card.x + 8, y))
            self.screen.blit(v_surf, (card.right - v_surf.get_width() - 8, y))
            y += 18

        # Live Real-Time LiDAR Occupancy Grid Mini-Map
        lbl_map = self.font_small.render("BẢN ĐỒ VẼ BẰNG LIDAR (Log-Odds):", True, C["gold_trim"])
        self.screen.blit(lbl_map, (x0, 462))
        if self._cached_minimap_surf is not None:
            self.screen.blit(self._cached_minimap_surf, self._mini_map_rect.topleft)
            rx_m = self._mini_map_rect.x + int((robot.x / cfg.MAP_WIDTH) * self._mini_map_rect.w)
            ry_m = self._mini_map_rect.y + int(((cfg.MAP_HEIGHT - robot.y) / cfg.MAP_HEIGHT) * self._mini_map_rect.h)
            pygame.draw.circle(self.screen, C["robot_body"], (rx_m, ry_m), 4)
            pygame.draw.circle(self.screen, C["white"], (rx_m, ry_m), 4, 1)
        pygame.draw.rect(self.screen, C["panel_border"], self._mini_map_rect, 2)


    def quit(self) -> None:
        pygame.quit()


class Stage2PygameUI(Stage1PygameUI):
    """
    Stage 2 Multi-Robot Hội An Pygame Renderer:
      - Renders 5 concurrent serving robots (R1-R5) with unique colors, carrying-dish icon,
        vector charging bolt, low-battery warning halo, and golden selection ring.
      - Click robot on map (or [1]-[5] / selector pills) to inspect & control.
      - Supports AUTO (Kitchen <-> Table + Auto-Charge S1-S5) and MANUAL (WASD / Arrows).
      - Collaborative 5-robot LiDAR Occupancy Grid mini-map + [M] translucent overlay.
    """

    def __init__(
        self,
        env: RestaurantEnvironment,
        window_size: Optional[Tuple[int, int]] = None,
        caption: Optional[str] = None,
        init_buttons: bool = True,
    ) -> None:
        super().__init__(
            env,
            window_size=window_size,
            caption=caption or "Hoi An Restaurant Mobile Robot Simulator — Stage 2 (5 Robots | Manual/Auto | Priority & Charging)",
            init_buttons=False,
        )
        # Centered collaborative LiDAR mini-map (228 x 176 matches 26:20 = 1.300!)
        self._mini_map_rect = pygame.Rect(cfg.MAP_PIXEL_W + (cfg.SIDE_PANEL_W - 228) // 2, 496, 228, 176)
        self._cached_minimap_surf = None
        self.buttons = self._build_stage2_buttons() if init_buttons else []

    def _build_stage2_buttons(self) -> List[UIButton]:
        x0 = cfg.MAP_PIXEL_W + 12
        bw = cfg.SIDE_PANEL_W - 24   # 302 px
        half_w = (bw - 6) // 2       # 148 px
        btns: List[UIButton] = []

        # Row 1 (y=43..71): 5 Robot selector pills (R1..R5, flush to 302 px)
        pill_w = 57
        pill_gap = 4
        for idx in range(cfg.FLEET_TARGET_ROBOTS):
            rx = x0 + idx * (pill_w + pill_gap)
            pw = (x0 + bw - rx) if idx == cfg.FLEET_TARGET_ROBOTS - 1 else pill_w
            btns.append(UIButton(f"select_r{idx}", f"R{idx + 1}", pygame.Rect(rx, 43, pw, 28), cfg.ROBOT_FLEET_COLORS[idx]))

        # Row 2 (y=76..102): Planner toggle | Mode AUTO/MANUAL toggle
        btns.append(UIButton("toggle_planner", "[G] Planner: A*", pygame.Rect(x0, 76, half_w, 26), cfg.COLORS["path_astar"]))
        btns.append(UIButton("toggle_mode", "[Tab] Mode: AUTO", pygame.Rect(x0 + half_w + 6, 76, half_w, 26), cfg.COLORS["btn_active"]))

        # Row 3 (y=107..133): Add / Remove Customers
        btns.append(UIButton("add_customer", "[+] Thêm khách (P)", pygame.Rect(x0, 107, half_w, 26), cfg.COLORS["btn_green"]))
        btns.append(UIButton("rem_customer", "[-] Bớt khách", pygame.Rect(x0 + half_w + 6, 107, half_w, 26), cfg.COLORS["btn_red"]))

        # Row 4 (y=138..164): Demo 5 Robots | Test Low Battery 18% | Reset
        btns.append(UIButton("demo_fleet", "Demo 5 Robot", pygame.Rect(x0, 138, 104, 26), cfg.COLORS["btn_green"]))
        btns.append(UIButton("test_low_batt", "[B] Pin 18%", pygame.Rect(x0 + 110, 138, 96, 26), cfg.COLORS["btn_amber"]))
        btns.append(UIButton("reset", "[R] Reset", pygame.Rect(x0 + 212, 138, bw - 212, 26), cfg.COLORS["btn_bg"]))

        # Row 5 (y=169..193): LiDAR toggle | Map Overlay toggle | Send Selected to Dock
        btns.append(UIButton("toggle_lidar", "[L] LiDAR: ON", pygame.Rect(x0, 169, 96, 24), cfg.COLORS["btn_bg"]))
        btns.append(UIButton("toggle_map", "[M] Map: OFF", pygame.Rect(x0 + 102, 169, 96, 24), cfg.COLORS["btn_bg"]))
        btns.append(UIButton("go_charge", "Về Sạc S1", pygame.Rect(x0 + 204, 169, bw - 204, 24), cfg.COLORS["btn_bg"]))
        return btns

    def _draw_dish_icon(
        self,
        cx: int,
        cy: int,
        code: str,
        scale: float = 1.0,
        sim_time: float = 0.0,
        show_steam: bool = False,
        target_surf: Optional[pygame.Surface] = None,
    ) -> None:
        """Render crisp top-down Hoi An specialty dish icon (M1-M7) with optional hot steam wisps."""
        surf = self.screen if target_surf is None else target_surf
        C = cfg.COLORS
        r = max(5, int(round(7.5 * scale)))
        # Subtle dish drop shadow for tabletop/tray clarity
        pygame.draw.circle(surf, C["shadow"], (cx + 1, cy + 1), r + 1)

        if code == "M1":  # Cao Lau Hoi An: earthenware bowl, golden noodles, char siu & herbs
            pygame.draw.circle(surf, C["dish_bowl_cream"], (cx, cy), r)
            pygame.draw.circle(surf, C["wood_border"], (cx, cy), r, 1)
            pygame.draw.circle(surf, C["dish_noodle_gold"], (cx, cy), max(3, r - 2))
            pygame.draw.circle(surf, C["dish_pork"], (cx - 2, cy - 1), max(2, r // 3))
            pygame.draw.circle(surf, C["dish_pork"], (cx + 2, cy + 1), max(2, r // 3))
            pygame.draw.circle(surf, C["dish_herb"], (cx + 1, cy - 2), max(1, r // 4))
        elif code == "M2":  # Mi Quang: celadon bowl, turmeric noodles, shrimp, quail egg & rice cracker
            pygame.draw.circle(surf, C["dish_bowl_celadon"], (cx, cy), r)
            pygame.draw.circle(surf, C["wood_border"], (cx, cy), r, 1)
            pygame.draw.circle(surf, C["dish_turmeric"], (cx, cy), max(3, r - 2))
            pygame.draw.circle(surf, C["dish_shrimp"], (cx - 2, cy), max(2, r // 3))
            pygame.draw.circle(surf, C["white"], (cx + 2, cy - 1), max(2, r // 3))
            pygame.draw.circle(surf, C["dish_egg_yolk"], (cx + 2, cy - 1), max(1, r // 5))
            pygame.draw.circle(surf, C["dish_herb"], (cx, cy + 2), max(1, r // 4))
        elif code == "M3":  # Com Ga Hoi An: white porcelain plate, saffron rice dome, chicken & mint
            pygame.draw.circle(surf, C["porcelain_white"], (cx, cy), r)
            pygame.draw.circle(surf, C["porcelain_blue"], (cx, cy), r, 1)
            pygame.draw.circle(surf, C["dish_turmeric"], (cx - 1, cy), max(3, r - 3))
            pygame.draw.circle(surf, C["dish_bowl_cream"], (cx + 1, cy - 1), max(2, r // 3))
            pygame.draw.circle(surf, C["dish_herb"], (cx + 2, cy + 2), max(1, r // 4))
        elif code == "M4":  # Banh Bao Banh Vac (White Rose): blue-rim plate + 4 translucent white petals
            pygame.draw.circle(surf, C["porcelain_white"], (cx, cy), r)
            pygame.draw.circle(surf, C["porcelain_blue"], (cx, cy), r, 1)
            pr = max(2, int(round(2.4 * scale)))
            off = max(2, r // 2 - 1)
            for dx, dy in ((-off, 0), (off, 0), (0, -off), (0, off)):
                pygame.draw.circle(surf, C["dish_bowl_cream"], (cx + dx, cy + dy), pr)
                pygame.draw.circle(surf, C["porcelain_blue"], (cx + dx, cy + dy), pr, 1)
            pygame.draw.circle(surf, C["dish_pork"], (cx, cy), max(1, pr - 1))
        elif code == "M5":  # Bo Bit Tet Thuong Hang: sizzling cast-iron skillet, steak & sunny-side egg
            sk = pygame.Rect(cx - r - 1, cy - r + 1, (r + 1) * 2, max(8, (r - 1) * 2))
            pygame.draw.ellipse(surf, C["dish_skillet"], sk)
            pygame.draw.ellipse(surf, C["wood_border"], sk, 1)
            st = pygame.Rect(cx - r + 1, cy - r // 2, max(5, r), max(5, r - 1))
            pygame.draw.ellipse(surf, C["dish_steak"], st)
            pygame.draw.line(surf, C["dish_grill"], (st.left + 2, st.top + 2), (st.right - 2, st.bottom - 2), 1)
            pygame.draw.circle(surf, C["white"], (cx + r // 2 - 1, cy), max(2, r // 3 + 1))
            pygame.draw.circle(surf, C["dish_egg_yolk"], (cx + r // 2 - 1, cy), max(1, r // 4))
        elif code == "M6":  # Tra Mot Thao Moc: jade coaster + golden herbal tea + lotus petal + lime
            cr = max(4, r - 1)
            pygame.draw.circle(surf, C["teapot_jade"], (cx, cy), cr)
            pygame.draw.circle(surf, C["dish_tea_amber"], (cx, cy), max(3, cr - 2))
            pygame.draw.circle(surf, C["dish_lotus_pink"], (cx - 1, cy - 1), max(2, cr // 3))
            pygame.draw.circle(surf, C["dish_lime"], (cx + 2, cy + 1), max(1, cr // 3))
        else:  # M7 Mam Tiec Hoi An VIP: ornate golden imperial banquet platter + 4 side bowls
            vr = max(6, int(round(r * 1.22)))
            pygame.draw.circle(surf, C["dish_vip_gold"], (cx, cy), vr)
            pygame.draw.circle(surf, C["dish_vip_crimson"], (cx, cy), max(4, vr - 2))
            pygame.draw.circle(surf, C["dish_vip_gold"], (cx, cy), vr, 1)
            pygame.draw.circle(surf, C["dish_noodle_gold"], (cx, cy), max(2, vr // 3))
            off = max(3, vr // 2)
            for dx, dy, col in (
                (-off, 0, C["porcelain_white"]),
                (off, 0, C["dish_bowl_celadon"]),
                (0, -off, C["dish_turmeric"]),
                (0, off, C["dish_herb"]),
            ):
                pygame.draw.circle(surf, col, (cx + dx, cy + dy), max(2, vr // 4))

        # Animated rising warm steam wisps for hot dishes (M1-M5, M7)
        if show_steam and code != "M6":
            s_surf = pygame.Surface((r * 3, r * 3), pygame.SRCALPHA)
            for k in (-1, 1):
                phase = (sim_time * 2.2 + (0.0 if k < 0 else 1.4)) % 1.0
                sx_s = int(r * 1.5 + k * 2.5 + math.sin(sim_time * 5.0 + k) * 1.6)
                sy_s = int(r * 1.4 - phase * (r + 5))
                alpha = int(175 * (1.0 - phase))
                if alpha > 15:
                    pygame.draw.circle(s_surf, (*C["steam_puff"], alpha), (sx_s, sy_s), max(1, int(2.2 * scale)))
            surf.blit(s_surf, (cx - int(r * 1.5), cy - int(r * 1.8)))

    def _draw_omni_chassis_visual(
        self,
        cx: int,
        cy: int,
        r: int,
        theta: float,
        color_rgb: Tuple[int, int, int],
        show_tray_fill: bool = True,
    ) -> None:
        """
        Render unmistakable 3-Wheel Triangular Omni-Directional Robot (`Kinematics of Omni Robot.pdf` Fig. 1):
          - Chamfered equilateral-triangle chassis (gunmetal + electric-cyan double bevel)
          - 3 protruding metallic-cyan Swedish Omni wheels at 120 deg (30, 150, 270 deg) with roller bars
          - 3 corner LED beacons (coral nose + 2 glowing cyan rear tips)
        """
        C = cfg.COLORS
        cyan = C["omni_wheel"]
        cyan_glow = (128, 248, 255)
        gunmetal = (22, 34, 48)
        strut_col = (182, 206, 220)

        # 1. Three protruding 120-deg wheel struts + tangential Swedish Omni wheels with roller notches!
        wheel_r = r + 1.8
        whl_half_len = max(4.2, r * 0.42)
        whl_half_wid = max(2.2, r * 0.21)
        for phi_deg in (30.0, 150.0, 270.0):
            ang = theta + math.radians(phi_deg)
            ca, sa = math.cos(ang), math.sin(ang)
            wcx = cx + wheel_r * ca
            wcy = cy - wheel_r * sa
            # Metallic mounting strut from center to wheel hub
            pygame.draw.line(self.screen, strut_col, (cx, cy), (int(round(wcx)), int(round(wcy))), 3)
            # Wheel box tangent to radial arm
            tang = ang + 0.5 * math.pi
            ct, st_w = math.cos(tang), math.sin(tang)
            pts_w = []
            for lx, ly in (
                (-whl_half_len, -whl_half_wid),
                (whl_half_len, -whl_half_wid),
                (whl_half_len, whl_half_wid),
                (-whl_half_len, whl_half_wid),
            ):
                px_w = wcx + (lx * ct - ly * st_w)
                py_w = wcy - (lx * st_w + ly * ct)
                pts_w.append((int(round(px_w)), int(round(py_w))))
            pygame.draw.polygon(self.screen, (18, 24, 32), pts_w)
            pygame.draw.polygon(self.screen, cyan_glow, pts_w, 1)
            # Crisp perpendicular omni-wheel roller bars (con lan banh da huong!)
            for offset_l in (-whl_half_len * 0.45, 0.0, whl_half_len * 0.45):
                rx0 = wcx + (offset_l * ct - (-whl_half_wid * 0.85) * st_w)
                ry0 = wcy - (offset_l * st_w + (-whl_half_wid * 0.85) * ct)
                rx1 = wcx + (offset_l * ct - (whl_half_wid * 0.85) * st_w)
                ry1 = wcy - (offset_l * st_w + (whl_half_wid * 0.85) * ct)
                pygame.draw.line(
                    self.screen, strut_col,
                    (int(round(rx0)), int(round(ry0))),
                    (int(round(rx1)), int(round(ry1))), 1,
                )

        # 2. Chamfered equilateral-triangle chassis (vertices at 0, 120, 240 deg -> sleek Y-delta silhouette!)
        def _chamfered_tri(scale_r: float) -> List[Tuple[int, int]]:
            pts: List[Tuple[int, int]] = []
            for v_deg in (0.0, 120.0, 240.0):
                for off_deg in (-16.0, 16.0):
                    a = theta + math.radians(v_deg + off_deg)
                    pts.append((cx + int(round(scale_r * math.cos(a))), cy - int(round(scale_r * math.sin(a)))))
            return pts

        outer_tri = _chamfered_tri(r + 2.2)
        mid_tri = _chamfered_tri(max(6.0, r - 0.6))
        pygame.draw.polygon(self.screen, gunmetal, outer_tri)
        pygame.draw.polygon(self.screen, cyan_glow, outer_tri, 2)
        pygame.draw.polygon(self.screen, color_rgb, mid_tri)
        pygame.draw.polygon(self.screen, gunmetal, mid_tri, 1)

        if show_tray_fill:
            # Hexagonal light-cyan tinted center serving deck
            hex_r = max(4.5, r - 4.2)
            hex_pts = [
                (
                    cx + int(round(hex_r * math.cos(theta + math.radians(k * 60.0)))),
                    cy - int(round(hex_r * math.sin(theta + math.radians(k * 60.0)))),
                )
                for k in range(6)
            ]
            pygame.draw.polygon(self.screen, (226, 246, 252), hex_pts)
            pygame.draw.polygon(self.screen, cyan, hex_pts, 1)

        # 3. Three corner LED beacons (bright red-coral nose at 0 deg + electric-cyan tips at 120 & 240 deg)
        for idx_v, v_deg in enumerate((0.0, 120.0, 240.0)):
            a = theta + math.radians(v_deg)
            vx = cx + int(round((r + 0.8) * math.cos(a)))
            vy = cy - int(round((r + 0.8) * math.sin(a)))
            led_c = C["robot_heading"] if idx_v == 0 else cyan_glow
            pygame.draw.circle(self.screen, led_c, (vx, vy), 2)

    def _draw_diff_chassis_visual(
        self,
        cx: int,
        cy: int,
        r: int,
        theta: float,
        color_rgb: Tuple[int, int, int],
    ) -> None:
        """Render classic circular 2-Wheel Differential Drive Robot with 2 parallel side rubber tires."""
        C = cfg.COLORS
        c, s = math.cos(theta), math.sin(theta)
        half_l_px = r * 0.72
        hl_px = max(3.5, r * 0.30)
        hw_px = max(1.8, r * 0.16)
        for side in (-1.0, 1.0):
            wcx = cx - side * half_l_px * s
            wcy = cy - side * half_l_px * c
            pts_w = []
            for lx, ly in ((-hl_px, -hw_px), (hl_px, -hw_px), (hl_px, hw_px), (-hl_px, hw_px)):
                pts_w.append((int(round(wcx + lx * c - ly * s)), int(round(wcy - (lx * s + ly * c)))))
            pygame.draw.polygon(self.screen, C["robot_wheel"], pts_w)

        pygame.draw.circle(self.screen, C["robot_bumper"], (cx, cy), r)
        pygame.draw.circle(self.screen, color_rgb, (cx, cy), max(4, r - 2))
        pygame.draw.circle(self.screen, C["robot_tray"], (cx, cy), max(4, r - 4))

    def _draw_fleet_robot(self, agent: RobotAgent, is_selected: bool, sim_time: float = 0.0) -> None:
        C = cfg.COLORS
        robot = agent.robot
        cx, cy = self.world_to_screen(robot.x, robot.y)
        r = max(10, int(round(robot.radius * cfg.PIXELS_PER_METER)))

        # Selection ring, Manual-mode halo, or low-battery warning halo
        if is_selected:
            pygame.draw.circle(self.screen, C["select_ring"], (cx, cy), r + 6, 3)
        if agent.mode == "MANUAL":
            pygame.draw.circle(self.screen, C["manual_badge"], (cx, cy), r + 9, 2)
        if robot.battery_pct <= cfg.BATTERY_LOW_WARN and agent.state != "CHARGING":
            halo_col = C["battery_crit"] if robot.battery_pct <= cfg.BATTERY_CRITICAL else C["battery_warn"]
            pygame.draw.circle(self.screen, halo_col, (cx, cy), r + 11 if agent.mode == "MANUAL" else r + 9, 2)

        c, s = math.cos(robot.theta), math.sin(robot.theta)
        is_omni = (agent.robot_type == cfg.ROBOT_TYPE_OMNI)

        if is_omni:
            self._draw_omni_chassis_visual(cx, cy, r, robot.theta, agent.color_rgb, show_tray_fill=True)
            # Holonomic sideways glide vector when actively strafing!
            if abs(robot.vy_r) > 0.12:
                vxw, vyw = robot.vx_w, robot.vy_w
                vnorm = max(math.hypot(vxw, vyw), 1e-6)
                gx_v, gy_v = self.world_to_screen(robot.x + 0.50 * vxw / vnorm, robot.y + 0.50 * vyw / vnorm)
                pygame.draw.line(self.screen, (128, 248, 255), (cx, cy), (gx_v, gy_v), 2)
                pygame.draw.circle(self.screen, (128, 248, 255), (gx_v, gy_v), 3)
        else:
            self._draw_diff_chassis_visual(cx, cy, r, robot.theta, agent.color_rgb)

        # Heading nose indicator (drawn from rim outward so tray & ID stay crystal clear!)
        nose_start = (r + 1) if is_omni else (r - 3)
        nx0 = cx + int(round(nose_start * c))
        ny0 = cy - int(round(nose_start * s))
        hx, hy = self.world_to_screen(robot.x + (cfg.ROBOT_HEADING_ARROW_M + (0.08 if is_omni else 0.0)) * c,
                                      robot.y + (cfg.ROBOT_HEADING_ARROW_M + (0.08 if is_omni else 0.0)) * s)
        pygame.draw.line(self.screen, C["robot_heading"], (nx0, ny0), (hx, hy), 2)
        pygame.draw.circle(self.screen, C["robot_heading"], (hx, hy), 3)

        if robot.carrying_food:
            dish_code = agent.carrying_dish_code or "M1"
            if agent.secondary_dish_code is not None:
                self._draw_dish_icon(cx - 5, cy - 2, dish_code, scale=0.80, sim_time=sim_time, show_steam=True)
                self._draw_dish_icon(cx + 5, cy - 2, agent.secondary_dish_code, scale=0.80, sim_time=sim_time, show_steam=True)
                id_lbl = f"{agent.name}·O×2" if is_omni else f"{agent.name}×2"
            else:
                self._draw_dish_icon(cx, cy - 1, dish_code, scale=1.02 if is_omni else 1.08, sim_time=sim_time, show_steam=True)
                id_lbl = f"{agent.name}·O" if is_omni else agent.name
            id_surf = self.font_tiny.render(id_lbl, True, (186, 252, 255) if is_omni else C["white"])
            id_rect = id_surf.get_rect(center=(cx, cy + r + (2 if is_omni else -1))).inflate(6, 1)
            pygame.draw.rect(self.screen, (14, 46, 58) if is_omni else C["bg_panel"], id_rect, border_radius=3)
            pygame.draw.rect(self.screen, (112, 244, 255) if is_omni else C["gold_trim"], id_rect, 1, border_radius=3)
            self.screen.blit(id_surf, id_surf.get_rect(center=id_rect.center))
        else:
            id_surf = self.font_tiny.render(agent.name, True, (12, 42, 54) if is_omni else C["bg_panel"])
            self.screen.blit(id_surf, id_surf.get_rect(center=(cx, cy)))
            if is_omni:
                # Tiny distinct "O" cyan pip at lower edge when empty so OMNI stands out even without food!
                o_surf = self.font_tiny.render("OMNI", True, (186, 252, 255))
                o_rect = o_surf.get_rect(center=(cx, cy + r + 5)).inflate(5, 0)
                pygame.draw.rect(self.screen, (14, 46, 58), o_rect, border_radius=3)
                pygame.draw.rect(self.screen, (92, 238, 252), o_rect, 1, border_radius=3)
                self.screen.blit(o_surf, o_surf.get_rect(center=o_rect.center))

        # Floating mini battery bar cleanly above selection ring (r+5) & low-battery halo (r+8)
        bar_w, bar_h = 28, 4
        bx, by = cx - bar_w // 2, cy - r - 15
        pygame.draw.rect(self.screen, C["battery_bg"], (bx - 1, by - 1, bar_w + 2, bar_h + 2), border_radius=2)
        ratio = max(0.0, min(1.0, robot.battery_pct / cfg.BATTERY_MAX))
        bcol = (
            C["charging_bolt"] if agent.state == "CHARGING"
            else (
                C["battery_ok"] if robot.battery_pct > agent.low_warn_pct
                else (C["battery_warn"] if robot.battery_pct > agent.crit_pct else C["battery_crit"])
            )
        )
        pygame.draw.rect(self.screen, bcol, (bx, by, int(bar_w * ratio), bar_h), border_radius=2)

        # Manual mode badge beside battery bar so any human-controlled robot is instantly obvious!
        if agent.mode == "MANUAL":
            m_txt = self.font_tiny.render("MAN", True, C["white"])
            m_rect = m_txt.get_rect(midleft=(bx + bar_w + 4, by + 2)).inflate(5, 1)
            pygame.draw.rect(self.screen, C["manual_badge"], m_rect, border_radius=3)
            pygame.draw.rect(self.screen, C["gold_trim"], m_rect, 1, border_radius=3)
            self.screen.blit(m_txt, m_txt.get_rect(center=m_rect.center))
        # Ordered Pickup Queue badge (Q1/Q2/Q3...) beside battery bar while queuing/loading at QUẦY RA MÓN!
        elif agent.state in ("TO_PICKUP", "LOADING") and agent.pickup_queue_rank >= 0:
            q_lbl = f"Q{agent.pickup_queue_rank + 1}"
            q_bg = C["chef_btn_ready"] if agent.state == "LOADING" else C["btn_amber"]
            q_txt = self.font_tiny.render(q_lbl, True, C["white"])
            q_rect = q_txt.get_rect(midleft=(bx + bar_w + 4, by + 2)).inflate(5, 1)
            pygame.draw.rect(self.screen, q_bg, q_rect, border_radius=3)
            pygame.draw.rect(self.screen, C["gold_trim"], q_rect, 1, border_radius=3)
            self.screen.blit(q_txt, q_txt.get_rect(center=q_rect.center))

        # Vector charging lightning bolt beside battery bar (zero font-glyph dependency!)
        if agent.state == "CHARGING":
            lx, ly = bx + bar_w + 4, by + 2
            bolt_pts = [
                (lx + 2, ly - 5), (lx - 2, ly + 1), (lx + 1, ly + 1),
                (lx - 1, ly + 6), (lx + 4, ly - 1), (lx + 1, ly - 1),
            ]
            pygame.draw.polygon(self.screen, C["charging_bolt"], bolt_pts)
            pygame.draw.polygon(self.screen, C["battery_bg"], bolt_pts, 1)

    def render_fleet(self, fleet: FleetManager, fps: float) -> None:
        self._map_render_frame += 1
        if self._cached_minimap_surf is None or (self._map_render_frame % 3 == 0):
            self._refresh_occ_grid_surfaces(fleet.occ_grid)

        C = cfg.COLORS
        sel = fleet.selected_agent

        # 1. Blit pre-baked Hoi An architectural floorplan
        self.screen.blit(self._static_surface, (0, 0))

        # Optional translucent collaborative LiDAR Occupancy Grid overlay ([M])
        if self.show_lidar_map_overlay and self._cached_overlay_surf is not None:
            self.screen.blit(self._cached_overlay_surf, (0, 0))

        # 2. Selected robot's LiDAR rays & hit dots
        if self.show_lidar and sel.last_scan is not None:
            ox, oy = self.world_to_screen(*sel.last_scan.origin)
            for i in range(len(sel.last_scan.ray_endpoints)):
                ex, ey = self.world_to_screen(sel.last_scan.ray_endpoints[i, 0], sel.last_scan.ray_endpoints[i, 1])
                pygame.draw.line(self.screen, C["lidar_ray"], (ox, oy), (ex, ey), 1)
                if sel.last_scan.hit_mask[i]:
                    pygame.draw.circle(self.screen, C["lidar_hit"], (ex, ey), 2)

        # 3. Peer active global paths (subtle thin lines in each robot's color)
        for i, a in enumerate(fleet.agents):
            if i == fleet.selected_idx:
                continue
            plan = a.navigator.current_plan
            if plan and plan.success and len(plan.path) >= 2:
                pts = [self.world_to_screen(px, py) for px, py in plan.path]
                pygame.draw.lines(self.screen, a.color_rgb, False, pts, 2)

        # 4. Selected robot's trail, global path, DWA trajectory, lookahead & goal
        if len(sel.robot.trail) >= 2:
            pts = [self.world_to_screen(px, py) for px, py in sel.robot.trail]
            pygame.draw.lines(self.screen, sel.color_rgb, False, pts, 2)

        if sel.navigator.current_plan and sel.navigator.current_plan.success and len(sel.navigator.current_plan.path) >= 2:
            path_col = C["path_astar"] if fleet.algorithm == "A*" else C["path_dijkstra"]
            pts = [self.world_to_screen(px, py) for px, py in sel.navigator.current_plan.path]
            pygame.draw.lines(self.screen, path_col, False, pts, 3)

        if sel.navigator.last_trajectory is not None and len(sel.navigator.last_trajectory) >= 2:
            tpts = [self.world_to_screen(p[0], p[1]) for p in sel.navigator.last_trajectory]
            pygame.draw.lines(self.screen, C["dwa_traj"], False, tpts, 3)

        if sel.navigator.last_lookahead is not None:
            lx, ly = self.world_to_screen(*sel.navigator.last_lookahead)
            pygame.draw.circle(self.screen, C["lookahead"], (lx, ly), 6, 3)

        if sel.navigator.goal is not None:
            gx, gy = self.world_to_screen(*sel.navigator.goal)
            pygame.draw.circle(self.screen, C["goal"], (gx, gy), 7, 2)
            pygame.draw.line(self.screen, C["goal"], (gx - 6, gy), (gx + 6, gy), 2)
            pygame.draw.line(self.screen, C["goal"], (gx, gy - 6), (gx, gy + 6), 2)

        # 5. Diverse Hoi An Top-Down People (seated customers + uniformed walking staff)
        palette = cfg.PEDESTRIAN_PALETTE
        for p in self.env.pedestrians:
            shirt = C["staff_walker"] if p.role == "STAFF_WALKER" else palette[p.style_idx % len(palette)]
            self._draw_person(
                p.x, p.y, p.heading, shirt,
                seated=(p.state == "SEATED"),
                ordered=bool(p.ordered_item),
                is_staff=(p.role == "STAFF_WALKER"),
                ped_id=p.ped_id,
                is_vip=(p.assigned_table in ("VIP 1", "VIP 2")),
                group_member_idx=p.group_member_idx,
            )

        # 6. Table seated count badges
        for tbl in self.env.tables:
            cnt = self.env.get_table_seated_count(tbl.label)
            if cnt > 0:
                tx, ty = self.world_to_screen(*tbl.center)
                if tbl.is_vip:
                    tx, ty = self.world_to_screen(tbl.center[0] + 1.55, tbl.center[1])
                elif tbl.shape == "booth":
                    tx += 26
                elif tbl.shape == "rect" and tbl.size[0] >= 1.50:
                    tx += 23
                elif tbl.shape == "rect" and tbl.size[1] >= 2.00:
                    ty += 17
                elif tbl.shape == "rect":
                    tx -= 24
                else:
                    ty += 17
                b_surf = self.font_tiny.render(f"{cnt}/{tbl.capacity}", True, C["bg_panel"])
                b_rect = b_surf.get_rect(center=(tx, ty)).inflate(6, 2)
                pygame.draw.rect(self.screen, C["order_badge"], b_rect, border_radius=3)
                self.screen.blit(b_surf, b_surf.get_rect(center=b_rect.center))

        # 7. All 5 Serving Robots (selected robot drawn last on top)
        for i, a in enumerate(fleet.agents):
            if i != fleet.selected_idx:
                self._draw_fleet_robot(a, is_selected=False)
        self._draw_fleet_robot(sel, is_selected=True)

        # 8. Floating Top Alerts (PAUSED or Low-Battery Warning Banner on map)
        if self.paused:
            badge = pygame.Rect(cfg.MAP_PIXEL_W // 2 - 75, 12, 150, 28)
            pygame.draw.rect(self.screen, C["pause_badge_bg"], badge, border_radius=6)
            pygame.draw.rect(self.screen, C["white"], badge, 2, border_radius=6)
            ptxt = self.font_body.render("PAUSED [Space]", True, C["white"])
            self.screen.blit(ptxt, ptxt.get_rect(center=badge.center))
        elif fleet.active_alerts:
            extra_n = len(fleet.active_alerts) - 3
            suffix = f" (+{extra_n})" if extra_n > 0 else ""
            alert_str = "CẢNH BÁO PIN YẾU: " + " | ".join(fleet.active_alerts[:3]) + suffix
            atxt = self.font_small.render(alert_str, True, C["white"])
            abg = atxt.get_rect(midtop=(cfg.MAP_PIXEL_W // 2, 10)).inflate(18, 8)
            pygame.draw.rect(self.screen, C["alert_banner_bg"], abg, border_radius=6)
            pygame.draw.rect(self.screen, C["battery_warn"], abg, 2, border_radius=6)
            self.screen.blit(atxt, atxt.get_rect(center=abg.center))

        # 9. Stage 2 Fleet Control Panel
        self._draw_stage2_side_panel(fleet, fps)
        self._present_frame()

    def _draw_stage2_side_panel(self, fleet: FleetManager, fps: float) -> None:
        C = cfg.COLORS
        sel = fleet.selected_agent
        panel_rect = pygame.Rect(cfg.MAP_PIXEL_W, 0, cfg.SIDE_PANEL_W, cfg.WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, C["bg_panel"], panel_rect)
        pygame.draw.line(self.screen, C["panel_border"], (cfg.MAP_PIXEL_W, 0), (cfg.MAP_PIXEL_W, cfg.WINDOW_HEIGHT), 2)

        x0 = cfg.MAP_PIXEL_W + 12
        title = self.font_title.render("NHÀ HÀNG PHỐ CỔ HỘI AN — GĐ2", True, C["gold_trim"])
        self.screen.blit(title, (x0, 6))
        sub = self.font_small.render("5 Robot | Manual/Auto | Ưu tiên & Sạc S1–S5", True, C["text_muted"])
        self.screen.blit(sub, (x0, 25))

        mouse_pos = self._get_logical_mouse_pos()
        for btn in self.buttons:
            border_col = C["panel_border"]
            border_w = 1
            if btn.key.startswith("select_r"):
                idx = int(btn.key[-1])
                if idx >= len(fleet.agents):
                    continue
                ag = fleet.agents[idx]
                btn.label = f"{ag.name} {ag.robot.battery_pct:.0f}%"
                btn.color = cfg.ROBOT_PILL_COLORS[idx % len(cfg.ROBOT_PILL_COLORS)]
                if idx == fleet.selected_idx:
                    border_col = C["select_ring"]
                    border_w = 2
                elif ag.robot.battery_pct <= cfg.BATTERY_LOW_WARN and ag.state != "CHARGING":
                    border_col = C["battery_crit"]
                    border_w = 2
            elif btn.key == "toggle_planner":
                btn.label = f"[G] Planner: {fleet.algorithm}"
                btn.color = C["btn_astar_bg"] if fleet.algorithm == "A*" else C["btn_dijkstra_bg"]
            elif btn.key == "toggle_mode":
                btn.label = f"[Tab] Mode: {sel.mode}"
                btn.color = C["manual_badge"] if sel.mode == "MANUAL" else C["btn_active"]
            elif btn.key == "toggle_lidar":
                btn.label = f"[L] LiDAR: {'ON' if self.show_lidar else 'OFF'}"
            elif btn.key == "toggle_map":
                btn.label = f"[M] Map: {'ON' if self.show_lidar_map_overlay else 'OFF'}"
                btn.color = C["btn_active"] if self.show_lidar_map_overlay else C["btn_bg"]
            elif btn.key == "add_customer":
                can_add, _ = self.env.can_user_spawn_group()
                if can_add:
                    btn.label = "[+] Nhóm"
                    btn.color = C["btn_green"]
                elif self.env.user_spawn_cooldown_s > 0.05:
                    btn.label = f"Chờ {self.env.user_spawn_cooldown_s:.0f}s"
                    btn.color = C["btn_bg"]
                else:
                    btn.label = "[+] Kín"
                    btn.color = C["btn_bg"]
            elif btn.key == "go_charge":
                btn.label = f"Về Sạc {sel.home_dock_label}"

            col = C["btn_hover"] if btn.rect.collidepoint(mouse_pos) else btn.color
            pygame.draw.rect(self.screen, col, btn.rect, border_radius=5)
            pygame.draw.rect(self.screen, border_col, btn.rect, border_w, border_radius=5)
            fnt = self.font_tiny if btn.key.startswith("select_r") else self.font_small
            t = fnt.render(btn.label, True, C["white"])
            self.screen.blit(t, t.get_rect(center=btn.rect.center))

        # Status / Alert Strip (y=198..222) — avoid double prefixing toast messages
        status_rect = pygame.Rect(x0, 198, cfg.SIDE_PANEL_W - 24, 24)
        status_bg = C["alert_banner_bg"] if (sel.robot.battery_pct <= cfg.BATTERY_LOW_WARN and sel.state != "CHARGING") else C["panel_card"]
        pygame.draw.rect(self.screen, status_bg, status_rect, border_radius=5)
        pygame.draw.rect(self.screen, C["panel_border"], status_rect, 1, border_radius=5)
        display_msg = self.toast_message if self.toast_message else f"{sel.name}: {sel.navigator.last_status}"
        s_col = C["lookahead"]
        if "CẢNH BÁO" in display_msg or "Unreachable" in display_msg or "Chạm" in display_msg:
            s_col = C["white"] if status_bg == C["alert_banner_bg"] else C["battery_crit"]
        elif "hoàn thành" in display_msg or "sạc xong" in display_msg or "Reached" in display_msg:
            s_col = C["battery_ok"]
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(status_rect.inflate(-6, 0))
        self.screen.blit(self.font_small.render(display_msg, True, s_col), (status_rect.x + 8, status_rect.y + 4))
        self.screen.set_clip(prev_clip)

        # Telemetry Card (y=227..473 -> 246 px tall, 13 rows x 18 px)
        card = pygame.Rect(x0, 227, cfg.SIDE_PANEL_W - 24, 246)
        pygame.draw.rect(self.screen, C["panel_card"], card, border_radius=6)
        pygame.draw.rect(self.screen, C["panel_border"], card, 1, border_radius=6)

        nodes = sel.navigator.current_plan.nodes_expanded if sel.navigator.current_plan else 0
        plan_ms = sel.navigator.current_plan.planning_time_ms if sel.navigator.current_plan else 0.0
        seated, walking, staff = self.env.get_customer_counts()
        explored_pct = fleet.occ_grid.get_scannable_coverage_pct()
        min_l = sel.last_scan.min_range if sel.last_scan is not None else cfg.LIDAR_MAX_RANGE
        carry_tag = "Có món" if sel.robot.carrying_food else "Rỗng"

        rows = [
            ("FPS / Bản đồ LiDAR", f"{fps:.1f} FPS | {explored_pct:.1f}%"),
            ("Robot chọn / Chế độ", f"{sel.name} ({sel.home_dock_label}) | {sel.mode}"),
            ("Trạng thái / Ưu tiên", f"{sel.state} | P{sel.get_priority()} ({carry_tag})"),
            ("Thuật toán / Nodes", f"{fleet.algorithm} ({nodes} | {plan_ms:.1f}ms)"),
            ("Khách (Ngồi/Đi) + NV", f"{seated} ngồi / {walking} đi | {staff} NV"),
            ("Pose (x, y, θ)", f"({sel.robot.x:.1f}, {sel.robot.y:.1f}, {math.degrees(sel.robot.theta):.0f}°)"),
            ("Vận tốc (v, ω)", f"v={sel.robot.v:.2f} m/s, ω={sel.robot.omega:.2f}"),
            (f"Pin {sel.name}", f"{sel.robot.battery_pct:.1f}% ({'Đang sạc' if sel.state == 'CHARGING' else 'Hoạt động'})"),
            ("LiDAR Min Range", f"{min_l:.2f} m"),
            ("Quãng đường (chọn)", f"{sel.logger.total_distance_m:.2f} m"),
            ("Tổng lượt giao (Đội)", f"{fleet.total_deliveries()} lượt"),
            ("Re-plan / Va chạm R-R", f"{fleet.total_replans()} / {fleet.robot_robot_collision_count}"),
            ("Tổng Va chạm (Truth)", f"{fleet.total_collisions()}"),
        ]

        y = card.y + 6
        for label, val in rows:
            l_surf = self.font_small.render(label + ":", True, C["text_muted"])
            v_col = C["text_primary"]
            if label == "Tổng Va chạm (Truth)" and fleet.total_collisions() > 0:
                v_col = C["battery_crit"]
            elif label.startswith("Pin "):
                if sel.state == "CHARGING":
                    v_col = C["charging_bolt"]
                elif sel.robot.battery_pct <= cfg.BATTERY_CRITICAL:
                    v_col = C["battery_crit"]
                elif sel.robot.battery_pct <= cfg.BATTERY_LOW_WARN:
                    v_col = C["battery_warn"]
            v_surf = self.font_small.render(val, True, v_col)
            self.screen.blit(l_surf, (card.x + 8, y))
            self.screen.blit(v_surf, (card.right - v_surf.get_width() - 8, y))
            y += 18

        # Collaborative 5-Robot LiDAR Occupancy Grid Mini-Map (y=478..672, selected robot drawn last on top)
        lbl_map = self.font_small.render("BẢN ĐỒ LIDAR CHUNG 5 ROBOT (Log-Odds):", True, C["gold_trim"])
        self.screen.blit(lbl_map, (x0, 478))
        if self._cached_minimap_surf is not None:
            self.screen.blit(self._cached_minimap_surf, self._mini_map_rect.topleft)
            draw_order = [i for i in range(len(fleet.agents)) if i != fleet.selected_idx] + [fleet.selected_idx]
            for i in draw_order:
                a = fleet.agents[i]
                rx_m = self._mini_map_rect.x + int((a.robot.x / cfg.MAP_WIDTH) * self._mini_map_rect.w)
                ry_m = self._mini_map_rect.y + int(((cfg.MAP_HEIGHT - a.robot.y) / cfg.MAP_HEIGHT) * self._mini_map_rect.h)
                rad_m = 4 if i == fleet.selected_idx else 3
                ring_c = C["select_ring"] if i == fleet.selected_idx else ((128, 248, 255) if a.robot_type == cfg.ROBOT_TYPE_OMNI else C["white"])
                if a.robot_type == cfg.ROBOT_TYPE_OMNI:
                    tri_m = [(rx_m, ry_m - rad_m - 1), (rx_m - rad_m - 1, ry_m + rad_m), (rx_m + rad_m + 1, ry_m + rad_m)]
                    pygame.draw.polygon(self.screen, a.color_rgb, tri_m)
                    pygame.draw.polygon(self.screen, ring_c, tri_m, 1)
                else:
                    pygame.draw.circle(self.screen, a.color_rgb, (rx_m, ry_m), rad_m)
                    pygame.draw.circle(self.screen, ring_c, (rx_m, ry_m), rad_m, 1)
        pygame.draw.rect(self.screen, C["panel_border"], self._mini_map_rect, 2)


class Stage3PygameUI(Stage2PygameUI):
    """
    Stage 3 Complete Restaurant Order Management & VIP Dispatch UI (1350 x 680 px):
      - Interactive clickable Chef Button directly on `QUẦY RA MÓN` (`[C] RA MÓN (N)`)
        controlling when cooked dishes enter the robot pickup queue.
      - Live Table Order Status rings on all 17 tables (cooking / ready / queued / delivering / overdue).
      - Automatic on-map Apology Speech Bubbles when robots deliver overdue (>45 s) orders.
      - 466 px Right Dashboard featuring: 5 Robot selector pills, 7-dish Hoi An Menu selector (`M1-M7`),
        full Live Waiting-Order Table (Table | Dishes | Cost | Wait | Status), Compact Telemetry &
        Exact 208x160 Collaborative 5-Robot LiDAR Occupancy Grid Mini-Map.
    """

    def __init__(self, env: RestaurantEnvironment) -> None:
        self.panel_w: int = cfg.STAGE3_SIDE_PANEL_W
        self.win_w: int = cfg.STAGE3_WINDOW_WIDTH
        super().__init__(
            env,
            window_size=(self.win_w, cfg.WINDOW_HEIGHT),
            caption="Hoi An Restaurant Mobile Robot Simulator — Stage 3 (Menu | Bếp Ra Món | Hàng Đợi VIP & SLA)",
            init_buttons=False,
        )
        # Clickable Chef summon button right over QUẦY RA MÓN on the map
        self.chef_button_rect: pygame.Rect = self.world_rect_to_pygame(*cfg.CHEF_BUTTON_WORLD_RECT)
        # Exact 26:20 = 1.3000 ratio mini-map in bottom-right split
        self._mini_map_rect = pygame.Rect(cfg.MAP_PIXEL_W + 246, 486, 208, 160)
        self._cached_minimap_surf = None
        self.selected_menu_idx: int = 0
        self.show_selected_path: bool = False  # Hidden by default; revealed when user selects a robot or toggles [V]
        # Floating On-Table Menu Popup (opens beside clicked table on map!)
        self.active_menu_table: Optional[cfg.TableSpec] = None
        self._table_menu_rect: Optional[pygame.Rect] = None
        self._table_menu_close_rect: Optional[pygame.Rect] = None
        self._table_menu_item_rects: List[Tuple[int, pygame.Rect]] = []
        self.buttons = self._build_stage3_buttons()
        # Pre-Simulation Startup Robot Configurator Modal (choose DIFF vs OMNI individually for R1..R5!)
        self.setup_modal_open: bool = False
        self._setup_card_rect: pygame.Rect = pygame.Rect((self._logical_w - 620) // 2, (self._logical_h - 486) // 2, 620, 486)
        self._setup_hit_rects: Dict[str, pygame.Rect] = {}
        self._build_setup_modal_layout()
        # Pre-Service Odometry Full-Map Scanner interactive button hit rects
        self._cached_pure_map_surf: Optional[pygame.Surface] = None
        self._mapping_hit_rects: Dict[str, pygame.Rect] = {}

    def _build_setup_modal_layout(self) -> None:
        card = self._setup_card_rect
        rects: Dict[str, pygame.Rect] = {}
        # 3 Quick Fleet Presets (y = card.y + 66..96)
        pw = (card.w - 48 - 16) // 3
        py = card.y + 66
        rects["preset_all_diff"] = pygame.Rect(card.x + 24, py, pw, 30)
        rects["preset_mixed"] = pygame.Rect(card.x + 24 + pw + 8, py, pw, 30)
        rects["preset_all_omni"] = pygame.Rect(card.x + 24 + 2 * (pw + 8), py, card.right - 24 - (card.x + 24 + 2 * (pw + 8)), 30)

        # 5 Individual Robot Selection Rows (R1..R5, y = card.y + 112..362, 50 px each)
        for idx in range(cfg.FLEET_TARGET_ROBOTS):
            ry = card.y + 112 + idx * 50
            rects[f"r{idx}_diff"] = pygame.Rect(card.x + 276, ry + 7, 148, 34)
            rects[f"r{idx}_omni"] = pygame.Rect(card.x + 434, ry + 7, 152, 34)

        # Planner selector row (y = card.y + 372..402)
        rects["plan_astar"] = pygame.Rect(card.x + 276, card.y + 374, 148, 28)
        rects["plan_dijkstra"] = pygame.Rect(card.x + 434, card.y + 374, 152, 28)

        # Primary Start Simulation CTA button (y = card.y + 418..462)
        rects["start_sim"] = pygame.Rect(card.x + 150, card.y + 418, card.w - 300, 44)
        self._setup_hit_rects = rects

    def open_setup_modal(self) -> None:
        self.setup_modal_open = True

    def close_setup_modal(self) -> None:
        self.setup_modal_open = False

    def handle_setup_modal_click(
        self,
        window_pos: Tuple[int, int],
        fleet: FleetManager,
        sim_time: float = 0.0,
    ) -> Optional[str]:
        """Handle mouse click inside the startup Robot R1–R5 Configurator Modal. Returns 'start' to begin!"""
        if not self.setup_modal_open:
            return None
        lpos = self.window_to_logical(window_pos)
        for key, rect in self._setup_hit_rects.items():
            if not rect.collidepoint(lpos):
                continue
            if key == "start_sim":
                self.setup_modal_open = False
                return "start"
            if key == "preset_all_diff":
                fleet.set_fleet_robot_type(cfg.ROBOT_TYPE_DIFF)
                return "Đã chọn đội hình: 5/5 Robot Vi sai 2 bánh"
            if key == "preset_all_omni":
                fleet.set_fleet_robot_type(cfg.ROBOT_TYPE_OMNI)
                return "Đã chọn đội hình: 5/5 Robot Omni 3 bánh"
            if key == "preset_mixed":
                for idx_a, ag in enumerate(fleet.agents):
                    ag.set_robot_type(cfg.ROBOT_TYPE_OMNI if idx_a < 2 else cfg.ROBOT_TYPE_DIFF)
                fleet.robot_type = cfg.ROBOT_TYPE_DIFF
                return "Đã chọn đội hình Hỗn hợp: R1–R2 Omni 3 bánh | R3–R5 Vi sai 2 bánh"
            if key == "plan_astar":
                if fleet.algorithm != "A*":
                    fleet.toggle_algorithm(sim_time=sim_time)
                return "Thuật toán toàn cục: A* + DWA"
            if key == "plan_dijkstra":
                if fleet.algorithm != "Dijkstra":
                    fleet.toggle_algorithm(sim_time=sim_time)
                return "Thuật toán toàn cục: Dijkstra + DWA"
            if key.startswith("r") and ("_diff" in key or "_omni" in key):
                idx_r = int(key[1])
                if 0 <= idx_r < len(fleet.agents):
                    new_t = cfg.ROBOT_TYPE_OMNI if key.endswith("_omni") else cfg.ROBOT_TYPE_DIFF
                    fleet.agents[idx_r].set_robot_type(new_t)
                    all_omni = all(a.robot_type == cfg.ROBOT_TYPE_OMNI for a in fleet.agents)
                    fleet.robot_type = cfg.ROBOT_TYPE_OMNI if all_omni else cfg.ROBOT_TYPE_DIFF
                    lbl = "Omni 3 bánh" if new_t == cfg.ROBOT_TYPE_OMNI else "Vi sai 2 bánh"
                    return f"{fleet.agents[idx_r].name} -> {lbl}"
        return None

    def _draw_setup_modal(self, fleet: FleetManager, sim_time: float = 0.0, target_surf: Optional[pygame.Surface] = None) -> None:
        """Render the Hoi An Startup Modal allowing individual R1–R5 DIFF/OMNI selection before simulation starts."""
        surf = self.screen if target_surf is None else target_surf
        C = cfg.COLORS
        card = self._setup_card_rect
        mouse_pos = self._get_logical_mouse_pos()

        # Translucent warm-charcoal backdrop so the Hoi An restaurant remains subtly visible underneath!
        dim = pygame.Surface((self._logical_w, self._logical_h), pygame.SRCALPHA)
        dim.fill((12, 10, 14, 186))
        surf.blit(dim, (0, 0))

        # Main Modal Card with Hoi An double gold border
        self._shadow_rect(surf, card, offset=(6, 8), alpha=96, radius=12)
        pygame.draw.rect(surf, (28, 24, 30), card, border_radius=12)
        pygame.draw.rect(surf, C["gold_trim"], card, 2, border_radius=12)
        pygame.draw.rect(surf, (88, 68, 44), card.inflate(-8, -8), 1, border_radius=9)

        # Header
        t_surf = self.font_title.render("CẤU HÌNH ĐỘI HÌNH 5 ROBOT NHÀ HÀNG PHỐ CỔ HỘI AN", True, C["gold_trim"])
        surf.blit(t_surf, t_surf.get_rect(midtop=(card.centerx, card.y + 14)))
        s_surf = self.font_small.render(
            "Chọn từng Robot (R1–R5) là Vi sai 2 bánh (tròn) hay Omni 3 bánh (tam giác đa hướng) rồi bấm Bắt đầu",
            True, C["text_muted"],
        )
        surf.blit(s_surf, s_surf.get_rect(midtop=(card.centerx, card.y + 37)))

        # 3 Quick Presets
        omni_cnt = sum(1 for a in fleet.agents if a.robot_type == cfg.ROBOT_TYPE_OMNI)
        presets = (
            ("preset_all_diff", "Tất cả Vi sai (5 Diff)", omni_cnt == 0, C["btn_diff_bg"], C["gold_trim"]),
            ("preset_mixed", "Hỗn hợp (2 Omni + 3 Diff)", 0 < omni_cnt < len(fleet.agents), (88, 66, 36), C["gold_trim"]),
            ("preset_all_omni", "Tất cả Omni (5 Omni)", omni_cnt == len(fleet.agents), C["btn_omni_bg"], (128, 248, 255)),
        )
        for pkey, plbl, is_act, bg_c, bd_c in presets:
            r_p = self._setup_hit_rects[pkey]
            hov = r_p.collidepoint(mouse_pos)
            fill_c = C["btn_hover"] if (hov and not is_act) else (bg_c if is_act else (44, 40, 48))
            pygame.draw.rect(surf, fill_c, r_p, border_radius=6)
            pygame.draw.rect(surf, bd_c if is_act else C["panel_border"], r_p, 2 if is_act else 1, border_radius=6)
            pt = self.font_small.render(plbl, True, C["white"])
            surf.blit(pt, pt.get_rect(center=r_p.center))

        # 5 Individual Robot Configuration Rows (R1..R5) with LIVE miniature shape preview!
        spin_ang = math.radians(15.0) + 0.35 * math.sin(pygame.time.get_ticks() / 900.0)
        old_screen = self.screen
        self.screen = surf
        try:
            for idx, ag in enumerate(fleet.agents):
                ry = card.y + 112 + idx * 50
                row_r = pygame.Rect(card.x + 24, ry, card.w - 48, 46)
                is_omni = (ag.robot_type == cfg.ROBOT_TYPE_OMNI)
                row_bg = (22, 42, 48) if is_omni else (38, 34, 42)
                row_bd = (66, 178, 196) if is_omni else C["panel_border"]
                pygame.draw.rect(surf, row_bg, row_r, border_radius=7)
                pygame.draw.rect(surf, row_bd, row_r, 1, border_radius=7)

                # Live miniature preview icon (Round Diff vs Chamfered Triangle 3-Wheel Omni!)
                icx, icy = row_r.x + 30, row_r.centery
                if is_omni:
                    self._draw_omni_chassis_visual(icx, icy, 12, spin_ang, ag.color_rgb, show_tray_fill=True)
                else:
                    self._draw_diff_chassis_visual(icx, icy, 12, 0.0, ag.color_rgb)
                id_mini = self.font_tiny.render(ag.name, True, (12, 42, 54) if is_omni else C["bg_panel"])
                surf.blit(id_mini, id_mini.get_rect(center=(icx, icy)))

                # Robot name, color swatch & dock info
                r_title = self.font_body.render(f"Robot {ag.name}  (Trạm {ag.home_dock_label})", True, C["white"])
                surf.blit(r_title, (row_r.x + 56, row_r.y + 7))
                sub_txt = (
                    "Omni 3 bánh 120° — Trượt ngang mượt"
                    if is_omni
                    else "Vi sai 2 bánh — Quay tại chỗ chuẩn"
                )
                sub_col = (142, 242, 252) if is_omni else C["text_muted"]
                surf.blit(self.font_tiny.render(sub_txt, True, sub_col), (row_r.x + 56, row_r.y + 26))

                # Two toggle radio buttons: [Vi sai 2 bánh] | [Omni 3 bánh]
                for b_key, b_lbl, sel_flag, act_bg, act_bd in (
                    (f"r{idx}_diff", "Vi sai 2 bánh", not is_omni, C["btn_diff_bg"], C["gold_trim"]),
                    (f"r{idx}_omni", "Omni 3 bánh", is_omni, C["btn_omni_bg"], (128, 248, 255)),
                ):
                    br = self._setup_hit_rects[b_key]
                    hov = br.collidepoint(mouse_pos)
                    col_b = act_bg if sel_flag else (C["btn_hover"] if hov else (48, 44, 52))
                    pygame.draw.rect(surf, col_b, br, border_radius=6)
                    pygame.draw.rect(surf, act_bd if sel_flag else C["panel_border"], br, 2 if sel_flag else 1, border_radius=6)
                    dot_c = (br.x + 14, br.centery)
                    pygame.draw.circle(surf, act_bd if sel_flag else C["text_muted"], dot_c, 5, 1)
                    if sel_flag:
                        pygame.draw.circle(surf, act_bd, dot_c, 3)
                    bt = self.font_small.render(b_lbl, True, C["white"] if sel_flag else C["text_muted"])
                    surf.blit(bt, bt.get_rect(midleft=(br.x + 26, br.centery)))
        finally:
            self.screen = old_screen

        # Planner quick choice row
        surf.blit(self.font_body.render("Thuật toán quy hoạch toàn cục:", True, C["gold_trim"]), (card.x + 28, card.y + 379))
        for p_key, p_lbl, is_act, act_bg in (
            ("plan_astar", "A* + DWA (Nhanh)", fleet.algorithm == "A*", C["btn_astar_bg"]),
            ("plan_dijkstra", "Dijkstra + DWA", fleet.algorithm == "Dijkstra", C["btn_dijkstra_bg"]),
        ):
            pr = self._setup_hit_rects[p_key]
            hov = pr.collidepoint(mouse_pos)
            pygame.draw.rect(surf, act_bg if is_act else (C["btn_hover"] if hov else (46, 42, 50)), pr, border_radius=6)
            pygame.draw.rect(surf, C["gold_trim"] if is_act else C["panel_border"], pr, 2 if is_act else 1, border_radius=6)
            pt = self.font_small.render(p_lbl, True, C["white"] if is_act else C["text_muted"])
            surf.blit(pt, pt.get_rect(center=pr.center))

        # Big Start Simulation CTA Button with crisp vector Play triangle!
        sr = self._setup_hit_rects["start_sim"]
        hov_s = sr.collidepoint(mouse_pos)
        pygame.draw.rect(surf, C["chef_btn_hover"] if hov_s else C["chef_btn_ready"], sr, border_radius=8)
        pygame.draw.rect(surf, C["chef_btn_border"], sr, 2, border_radius=8)
        play_x = sr.x + 48
        play_y = sr.centery
        pygame.draw.polygon(surf, C["white"], [(play_x, play_y - 7), (play_x, play_y + 7), (play_x + 12, play_y)])
        st = self.font_title.render("BẮT ĐẦU MÔ PHỎNG  [Enter]", True, C["white"])
        surf.blit(st, st.get_rect(midleft=(play_x + 22, sr.centery)))

        # Footer hotkey tip
        ft = self.font_tiny.render(
            "Mẹo: Bấm phím [1]–[5] để đổi nhanh từng Robot | Nhấn [Enter] hoặc bấm Bắt đầu để vào nhà hàng",
            True, C["text_muted"],
        )
        surf.blit(ft, ft.get_rect(midbottom=(card.centerx, card.bottom - 6)))

    # ------------------------------------------------------------------
    # Floating On-Table Menu Popup (Click any table -> compact dish menu beside it!)
    # ------------------------------------------------------------------
    def _compute_table_menu_layout(self, tbl: cfg.TableSpec) -> Tuple[pygame.Rect, Tuple[int, int], bool]:
        """Compute non-clipping logical popup rect right next to `tbl` (zoom & resize safe!)."""
        w, h = 254, 224
        mx, my = self.world_to_screen(*tbl.center)
        ax, ay = self.map_to_logical(mx, my)
        # Visual half-width of table in current zoom coordinates
        half_w_px = int(round((max(tbl.size[0], 2.0 * tbl.radius) * 0.5) * cfg.PIXELS_PER_METER * self.map_zoom))
        offset_x = min(110, max(24, half_w_px + 14))
        # Prefer opening on RIGHT side; flip cleanly to LEFT side if near right border of map, always clamped inside viewport!
        if ax + offset_x + w <= cfg.MAP_PIXEL_W - 8:
            px = max(8, ax + offset_x)
            on_right = True
        else:
            px = max(8, min(cfg.MAP_PIXEL_W - w - 8, ax - offset_x - w))
            on_right = False
        py = max(8, min(cfg.MAP_PIXEL_H - h - 8, ay - h // 2))
        rect = pygame.Rect(px, py, w, h)
        self._table_menu_rect = rect
        self._table_menu_close_rect = pygame.Rect(rect.right - 24, rect.y + 4, 20, 20)
        items: List[Tuple[int, pygame.Rect]] = []
        iy = rect.y + 30
        for m_idx in range(len(cfg.RESTAURANT_MENU)):
            items.append((m_idx, pygame.Rect(rect.x + 6, iy, rect.w - 12, 25)))
            iy += 26
        self._table_menu_item_rects = items
        return rect, (ax, ay), on_right

    def open_table_menu(self, tbl: cfg.TableSpec) -> None:
        if self.active_menu_table is not None and self.active_menu_table.label == tbl.label:
            self.close_table_menu()
            return
        self.active_menu_table = tbl
        self._compute_table_menu_layout(tbl)

    def close_table_menu(self) -> None:
        self.active_menu_table = None
        self._table_menu_rect = None
        self._table_menu_close_rect = None
        self._table_menu_item_rects = []

    def handle_table_menu_click(
        self, window_pos: Tuple[int, int]
    ) -> Tuple[str, Optional[cfg.TableSpec], Optional[cfg.MenuItem]]:
        """
        Handle click while a Table Menu Popup is open:
          - ("order", tbl, item) : user picked a dish (auto-closes popup cleanly!)
          - ("close", None, None): user clicked × button (consumed)
          - ("inside", None, None): click inside popup frame (consumed)
          - ("outside", None, None): click outside popup (closes popup, caller may process click!)
        """
        if self.active_menu_table is None:
            return "outside", None, None
        tbl = self.active_menu_table
        rect, _, _ = self._compute_table_menu_layout(tbl)
        lpos = self.window_to_logical(window_pos)
        if self._table_menu_close_rect is not None and self._table_menu_close_rect.collidepoint(lpos):
            self.close_table_menu()
            return "close", None, None
        for m_idx, item_r in self._table_menu_item_rects:
            if item_r.collidepoint(lpos):
                item = cfg.RESTAURANT_MENU[m_idx]
                self.selected_menu_idx = m_idx
                self.close_table_menu()
                return "order", tbl, item
        if rect.collidepoint(lpos):
            return "inside", None, None
        self.close_table_menu()
        return "outside", None, None

    def _draw_table_menu_popup(self, target_surf: pygame.Surface, sim_time: float) -> None:
        """Render the compact floating Hoi An Menu card right next to the clicked dining table."""
        if self.active_menu_table is None:
            return
        tbl = self.active_menu_table
        C = cfg.COLORS
        rect, (ax, ay), on_right = self._compute_table_menu_layout(tbl)
        mouse_pos = self._get_logical_mouse_pos()

        # Soft shadow + dark Hoi An lacquer card with gold border
        self._shadow_rect(target_surf, rect, offset=(4, 5), alpha=105, radius=8)
        pygame.draw.rect(target_surf, (28, 24, 30), rect, border_radius=8)
        bd_col = C["gold_trim"] if tbl.is_vip else (218, 174, 72)
        pygame.draw.rect(target_surf, bd_col, rect, 2, border_radius=8)

        # Pointer triangle linking popup cleanly to its clicked table
        py_ptr = max(rect.top + 20, min(rect.bottom - 20, ay))
        if on_right:
            ptr = [(rect.left + 1, py_ptr - 6), (rect.left + 1, py_ptr + 6), (rect.left - 8, py_ptr)]
        else:
            ptr = [(rect.right - 1, py_ptr - 6), (rect.right - 1, py_ptr + 6), (rect.right + 8, py_ptr)]
        pygame.draw.polygon(target_surf, (28, 24, 30), ptr)
        pygame.draw.lines(target_surf, bd_col, False, [ptr[0], ptr[2], ptr[1]], 2)

        # Header Strip (Crimson for VIP, Warm Wood for Regular/Patio)
        hdr_rect = pygame.Rect(rect.x + 2, rect.y + 2, rect.w - 4, 25)
        hdr_bg = C["vip_tag_bg"] if tbl.is_vip else (76, 46, 26)
        pygame.draw.rect(target_surf, hdr_bg, hdr_rect, border_top_left_radius=6, border_top_right_radius=6)
        hdr_lbl = f"MENU — {tbl.label} (VIP ƯU TIÊN)" if tbl.is_vip else f"MENU GỌI MÓN — BÀN {tbl.label}"
        ht = self.font_small.render(hdr_lbl, True, C["gold_trim"] if tbl.is_vip else C["white"])
        target_surf.blit(ht, (hdr_rect.x + 8, hdr_rect.y + 5))

        # Close × Button
        if self._table_menu_close_rect is not None:
            cr = self._table_menu_close_rect
            hov_c = cr.collidepoint(mouse_pos)
            pygame.draw.rect(target_surf, C["btn_red"] if hov_c else (56, 40, 42), cr, border_radius=4)
            xt = self.font_body.render("×", True, C["white"])
            target_surf.blit(xt, xt.get_rect(center=cr.center))

        # 7 Clickable Hoi An Dish Rows with Top-Down Dish Icons, Cook Time & Price
        for m_idx, ir in self._table_menu_item_rects:
            item = cfg.RESTAURANT_MENU[m_idx]
            hov = ir.collidepoint(mouse_pos)
            row_bg = (96, 62, 26) if hov else ((38, 33, 40) if m_idx % 2 == 0 else (32, 28, 34))
            pygame.draw.rect(target_surf, row_bg, ir, border_radius=5)
            if hov:
                pygame.draw.rect(target_surf, C["gold_trim"], ir, 1, border_radius=5)
            self._draw_dish_icon(ir.x + 13, ir.centery, item.code, scale=0.82, sim_time=sim_time, show_steam=False, target_surf=target_surf)
            name_surf = self.font_small.render(f"{item.code} {item.name}", True, C["white"] if hov else C["text_primary"])
            prev_clip = target_surf.get_clip()
            target_surf.set_clip(pygame.Rect(ir.x + 26, ir.y, 154, ir.h))
            target_surf.blit(name_surf, (ir.x + 26, ir.y + 5))
            target_surf.set_clip(prev_clip)
            ck_s = self.font_tiny.render(f"{item.cook_time_s:.0f}s", True, C["text_muted"])
            target_surf.blit(ck_s, ck_s.get_rect(midright=(ir.right - 42, ir.centery)))
            pr_s = self.font_small.render(format_vnd_short(item.price_vnd), True, C["gold_trim"])
            target_surf.blit(pr_s, pr_s.get_rect(midright=(ir.right - 6, ir.centery)))

        # Compact footer note
        ft = self.font_tiny.render("Click món để đặt ngay | Click ngoài để đóng", True, C["text_muted"])
        target_surf.blit(ft, ft.get_rect(midbottom=(rect.centerx, rect.bottom - 2)))

    @property
    def selected_menu_item(self) -> cfg.MenuItem:
        return cfg.RESTAURANT_MENU[self.selected_menu_idx % len(cfg.RESTAURANT_MENU)]

    def hit_test_chef_button(self, pos: Tuple[int, int]) -> bool:
        mpos = self.window_to_map(pos)
        if mpos is None:
            return False
        return self.chef_button_rect.collidepoint((int(round(mpos[0])), int(round(mpos[1]))))

    def _build_stage3_buttons(self) -> List[UIButton]:
        x0 = cfg.MAP_PIXEL_W + 12
        bw = self.panel_w - 24   # 442 px
        btns: List[UIButton] = []

        # Row 1 (y=40..66): 5 Robot selector pills (flush 442 px)
        pill_w, gap = 85, 4
        for idx in range(cfg.FLEET_TARGET_ROBOTS):
            rx = x0 + idx * (pill_w + gap)
            pw = (x0 + bw - rx) if idx == cfg.FLEET_TARGET_ROBOTS - 1 else pill_w
            btns.append(UIButton(f"select_r{idx}", f"R{idx + 1}", pygame.Rect(rx, 40, pw, 26), cfg.ROBOT_PILL_COLORS[idx]))

        # Row 2 (y=70..95): Clean Core Controls — Planner | Mode Auto/Manual | AutoSim | Unified +Khách (flush 442 px)
        r2_specs = [
            ("toggle_planner", "[G] A*", 94, cfg.COLORS["btn_astar_bg"]),
            ("toggle_mode", "[Tab] AUTO", 112, cfg.COLORS["btn_active"]),
            ("toggle_autosim", "[U] Sim: OFF", 116, cfg.COLORS["btn_bg"]),
            ("add_customer", "[+] Thêm Khách", 111, cfg.COLORS["btn_green"]),
        ]
        cx = x0
        for idx, (key, lbl, w, col) in enumerate(r2_specs):
            bw_i = (x0 + bw - cx) if idx == len(r2_specs) - 1 else w
            btns.append(UIButton(key, lbl, pygame.Rect(cx, 70, bw_i, 25), col))
            cx += bw_i + 3

        # Row 3 (y=99..123): Dock Charge | Path | LiDAR | Map | Stage 4 BTL Export | Reset (flush 442 px)
        r3_specs = [
            ("go_charge", "Sạc S1", 66, cfg.COLORS["btn_bg"]),
            ("toggle_path", "[V] QĐ", 64, cfg.COLORS["btn_bg"]),
            ("toggle_lidar", "[L] Tia", 64, cfg.COLORS["btn_bg"]),
            ("toggle_map", "[M] Map", 66, cfg.COLORS["btn_bg"]),
            ("export_report", "[E] Xuất BTL", 102, cfg.COLORS["btn_export"]),
            ("reset", "[R] Reset", 65, cfg.COLORS["btn_bg"]),
        ]
        cx = x0
        for idx, (key, lbl, w, col) in enumerate(r3_specs):
            bw_i = (x0 + bw - cx) if idx == len(r3_specs) - 1 else w
            btns.append(UIButton(key, lbl, pygame.Rect(cx, 99, bw_i, 24), col))
            cx += bw_i + 3
        return btns

    def _draw_kitchen_chef_and_counter_dishes(self, order_manager: OrderManager, sim_time: float) -> None:
        """
        8 Hierarchical Kitchen Personnel inside NHÀ BẾP & CHẾ BIẾN:
          - 1 BẾP TRƯỞNG (M7 VIP): Commanding build, tall gold-crowned Toque, royal burgundy-gold trim.
          - 2 BẾP PHÓ (B.PHÓ M1, B.PHÓ M5): Medium pleated Toque with navy/silver band & double-button jacket.
          - 4 BẾP CHUYÊN MÓN (BẾP M6, M4, M2, M3): Compact round chef skull-cap + dish-colored scarf.
          - 1 PHỤ BẾP (Sink/Prep station): Light-blue tunic, navy waterproof apron, bandana & soapy water ripples!
        """
        C = cfg.COLORS
        cooking = order_manager.get_cooking_orders()
        counter_orders = order_manager.get_counter_display_orders()
        any_kitchen_busy = bool(cooking or counter_orders)

        # Map each menu dish code (M1..M7) to active cooking/ready counts
        cooking_by_code: Dict[str, int] = {}
        for o in cooking:
            for it in (o.items or [cfg.RESTAURANT_MENU[0]]):
                cooking_by_code[it.code] = cooking_by_code.get(it.code, 0) + 1
        ready_by_code: Dict[str, int] = {}
        for o in counter_orders:
            for it in (o.items or [cfg.RESTAURANT_MENU[0]]):
                ready_by_code[it.code] = ready_by_code.get(it.code, 0) + 1

        def _draw_steam(sx_p: int, sy_p: int, seed_phase: float, intensity: float = 1.0) -> None:
            st_surf = pygame.Surface((26, 28), pygame.SRCALPHA)
            for s_k in range(2):
                ph = (sim_time * (1.8 + 0.3 * intensity) + seed_phase + s_k * 0.5) % 1.0
                px_s = int(13 + math.sin(sim_time * 4.6 + seed_phase * 5.0 + s_k * 2.1) * 3.5)
                py_s = int(22 - ph * 18.0)
                al = int(165 * intensity * (1.0 - ph))
                if al > 12:
                    pygame.draw.circle(st_surf, (*C["steam_puff"], al), (px_s, py_s), max(2, int(2.2 + ph * 2.8)))
            self.screen.blit(st_surf, (sx_p - 13, sy_p - 24))

        # 1 & 2. Render all 8 Hierarchical Kitchen Personnel & their dedicated stations
        for idx_c, st in enumerate(cfg.KITCHEN_CHEF_STATIONS):
            role = getattr(st, "role", "head_chef" if st.is_head_chef else "line_chef")
            n_cook = cooking_by_code.get(st.dish_code, 0)
            n_ready = ready_by_code.get(st.dish_code, 0)
            active = (n_cook > 0) if role != "prep_helper" else any_kitchen_busy
            stx, sty = self.world_to_screen(*st.station_xy)

            # A. Dedicated Cooking / Prep Station Visual Effect
            if st.effect == "sink":
                rip_r = int(round(4 + 3.5 * ((sim_time * (1.8 if active else 0.7)) % 1.0)))
                pygame.draw.circle(self.screen, (112, 188, 214), (stx - 8, sty), rip_r, 1)
                pygame.draw.circle(self.screen, (112, 188, 214), (stx + 12, sty), max(3, 9 - rip_r), 1)
                if active:
                    for b_i in range(3):
                        bx_s = stx - 10 + b_i * 11 + int(round(2.5 * math.sin(sim_time * 5.0 + b_i * 2.1)))
                        by_s = sty + int(round(2.5 * math.cos(sim_time * 4.2 + b_i * 1.7)))
                        pygame.draw.circle(self.screen, C["white"], (bx_s, by_s), 2)
            elif active:
                if st.effect == "burner":
                    flicker = 1.0 + 0.18 * math.sin(sim_time * 16.0 + idx_c * 2.1)
                    pygame.draw.circle(self.screen, C["flame_outer"], (stx, sty), int(round(10 * flicker)))
                    pygame.draw.circle(self.screen, C["flame_inner"], (stx, sty), int(round(6 * flicker)))
                    pygame.draw.circle(self.screen, C["dish_skillet"], (stx, sty), 7)
                    self._draw_dish_icon(stx, sty, st.dish_code, scale=0.62, sim_time=sim_time, show_steam=False)
                    _draw_steam(stx, sty, idx_c * 0.37, 1.0)
                elif st.effect == "oven":
                    glow_r = int(round(12 + 2.8 * math.sin(sim_time * 9.5)))
                    g_surf = pygame.Surface((glow_r * 2 + 4, glow_r * 2 + 4), pygame.SRCALPHA)
                    pygame.draw.circle(g_surf, (*C["flame_outer"], 110), (glow_r + 2, glow_r + 2), glow_r)
                    pygame.draw.circle(g_surf, (*C["flame_inner"], 155), (glow_r + 2, glow_r + 2), max(4, glow_r - 5))
                    self.screen.blit(g_surf, (stx - glow_r - 2, sty - glow_r - 2))
                    self._draw_dish_icon(stx, sty, st.dish_code, scale=0.68, sim_time=sim_time, show_steam=False)
                    _draw_steam(stx, sty, idx_c * 0.37, 1.0)
                elif st.effect == "steamer":
                    pygame.draw.circle(self.screen, C["wood_inlay"], (stx, sty), 9)
                    pygame.draw.circle(self.screen, C["wood_dark"], (stx, sty), 9, 2)
                    self._draw_dish_icon(stx, sty, st.dish_code, scale=0.65, sim_time=sim_time, show_steam=False)
                    _draw_steam(stx, sty, idx_c * 0.37, 1.1)
                elif st.effect == "tea":
                    pygame.draw.circle(self.screen, C["teapot_jade"], (stx, sty), 8)
                    pygame.draw.circle(self.screen, C["gold_trim"], (stx, sty), 8, 1)
                    self._draw_dish_icon(stx, sty, st.dish_code, scale=0.64, sim_time=sim_time, show_steam=False)
                    _draw_steam(stx, sty, idx_c * 0.37, 0.85)
                else:  # vip_plate (M7 Royal Banquet)
                    pulse = int(round(10 + 1.8 * math.sin(sim_time * 8.0)))
                    pygame.draw.circle(self.screen, C["gold_trim"], (stx, sty), pulse, 2)
                    self._draw_dish_icon(stx, sty, st.dish_code, scale=0.72, sim_time=sim_time, show_steam=False)
                    _draw_steam(stx, sty, idx_c * 0.37, 0.95)
            else:
                if st.effect == "oven":
                    pygame.draw.circle(self.screen, C["oven_glow"], (stx, sty), 5)
                elif st.effect == "steamer":
                    pygame.draw.circle(self.screen, C["wood_inlay"], (stx, sty), 6)
                    pygame.draw.circle(self.screen, C["wood_dark"], (stx, sty), 6, 1)
                elif st.effect == "tea":
                    pygame.draw.circle(self.screen, C["teapot_jade"], (stx, sty), 5)

            # B. Animated Top-Down Kitchen Staff Figure (Rank-Differentiated!)
            base_x, base_y = st.chef_xy
            head_expediting = False
            if active:
                chef_x = base_x + 0.14 * math.sin(sim_time * (2.6 + 0.22 * idx_c) + idx_c * 1.7)
                chef_y = base_y + 0.06 * math.cos(sim_time * 4.5 + idx_c)
                chef_ang = math.pi / 2.0 + 0.24 * math.sin(sim_time * 7.8 + idx_c * 1.3)
            elif (n_ready > 0 or bool(counter_orders)) and role == "head_chef":
                head_expediting = True
                chef_x = 18.08 + 0.16 * math.sin(sim_time * 1.8)
                chef_y = 16.68
                chef_ang = -math.pi / 2.0 + 0.14 * math.sin(sim_time * 3.0)
            else:
                chef_x = base_x + 0.07 * math.sin(sim_time * (0.9 + 0.14 * idx_c) + idx_c * 2.0)
                chef_y = base_y + 0.03 * math.cos(sim_time * 1.4 + idx_c)
                chef_ang = math.pi / 2.0 + 0.10 * math.sin(sim_time * 2.1 + idx_c)

            csx, csy = self.world_to_screen(chef_x, chef_y)
            ca, sa = math.cos(chef_ang), math.sin(chef_ang)
            sh_rad = 11 if role == "head_chef" else (10 if role == "sous_chef" else 9)
            self._shadow_circle(self.screen, (csx, csy), sh_rad, offset=(2, 2), alpha=44)

            # Animated stirring / expediting / washing arm + utensil
            stir = (0.32 * math.sin(sim_time * 11.5 + idx_c * 1.9)) if active else (0.09 * math.sin(sim_time * 3.2 + idx_c))
            arm_ang = chef_ang + 0.45 + stir
            arm_len = 12 if role == "head_chef" else 11
            ax = csx + int(round(arm_len * math.cos(arm_ang)))
            ay = csy - int(round(arm_len * math.sin(arm_ang)))
            coat_col = (196, 224, 236) if role == "prep_helper" else C["chef_coat"]
            pygame.draw.line(self.screen, coat_col, (csx, csy), (ax, ay), 3)
            pygame.draw.line(self.screen, C["chef_outline"], (csx, csy), (ax, ay), 1)
            if active and role != "prep_helper":
                tx = csx + int(round(16 * math.cos(arm_ang)))
                ty = csy - int(round(16 * math.sin(arm_ang)))
                utensil_col = C["gold_trim"] if role == "head_chef" else C["wood_dark"]
                pygame.draw.line(self.screen, utensil_col, (ax, ay), (tx, ty), 2)

            # Oriented shoulders with rank-specific uniform trim
            if role == "head_chef":
                sh_surf = pygame.Surface((28, 28), pygame.SRCALPHA)
                pygame.draw.ellipse(sh_surf, C["chef_coat"], (3, 7, 22, 14))
                pygame.draw.ellipse(sh_surf, (152, 26, 38), (3, 7, 22, 14), 2)
                pygame.draw.circle(sh_surf, C["gold_trim"], (6, 14), 3)
                pygame.draw.circle(sh_surf, C["gold_trim"], (22, 14), 3)
                pygame.draw.circle(sh_surf, C["gold_trim"], (12, 10), 1)
                pygame.draw.circle(sh_surf, C["gold_trim"], (16, 10), 1)
            elif role == "sous_chef":
                sh_surf = pygame.Surface((26, 26), pygame.SRCALPHA)
                pygame.draw.ellipse(sh_surf, C["chef_coat"], (3, 6, 20, 13))
                pygame.draw.ellipse(sh_surf, (44, 72, 118), (3, 6, 20, 13), 2)
                pygame.draw.circle(sh_surf, (176, 208, 236), (6, 13), 2)
                pygame.draw.circle(sh_surf, (176, 208, 236), (20, 13), 2)
            elif role == "prep_helper":
                sh_surf = pygame.Surface((22, 22), pygame.SRCALPHA)
                pygame.draw.ellipse(sh_surf, (196, 224, 236), (3, 5, 16, 11))
                pygame.draw.ellipse(sh_surf, (38, 76, 104), (3, 5, 16, 11), 1)
                pygame.draw.rect(sh_surf, (38, 76, 104), (6, 5, 10, 4), border_radius=2)
            else:  # line_chef
                sh_surf = pygame.Surface((24, 24), pygame.SRCALPHA)
                pygame.draw.ellipse(sh_surf, C["chef_coat"], (4, 6, 16, 12))
                pygame.draw.ellipse(sh_surf, C["chef_outline"], (4, 6, 16, 12), 1)

            rot_sh = pygame.transform.rotate(sh_surf, math.degrees(chef_ang) - 90.0)
            self.screen.blit(rot_sh, rot_sh.get_rect(center=(csx, csy)))

            # Specialist neckerchief / scarf
            nx_c = csx + int(round(4.5 * ca))
            ny_c = csy - int(round(4.5 * sa))
            pygame.draw.circle(self.screen, st.scarf_rgb, (nx_c, ny_c), 4 if role != "head_chef" else 5)
            if role == "head_chef":
                pygame.draw.circle(self.screen, C["gold_trim"], (nx_c, ny_c), 2)

            # Rank-specific Headwear: Grand Crown Toque / Sous Toque / Skull Cap / Prep Bandana
            hx_c = csx + int(round(1 * ca))
            hy_c = csy - int(round(1 * sa))
            if role == "head_chef":
                hat_r = 8
                pygame.draw.circle(self.screen, C["chef_hat"], (hx_c, hy_c), hat_r)
                for k_p in range(6):
                    p_ang = k_p * math.pi / 3.0
                    pygame.draw.circle(
                        self.screen, C["chef_hat"],
                        (hx_c + int(round(4.2 * math.cos(p_ang))), hy_c + int(round(4.2 * math.sin(p_ang)))), 3,
                    )
                pygame.draw.circle(self.screen, C["gold_trim"], (hx_c, hy_c), hat_r, 2)
                pygame.draw.circle(self.screen, (172, 26, 40), (hx_c, hy_c), 3)
                pygame.draw.circle(self.screen, C["gold_trim"], (hx_c, hy_c), 2)
            elif role == "sous_chef":
                hat_r = 7
                pygame.draw.circle(self.screen, C["chef_hat"], (hx_c, hy_c), hat_r)
                for p_ang in (0.0, 1.57, 3.14, 4.71):
                    pygame.draw.circle(
                        self.screen, C["chef_hat"],
                        (hx_c + int(round(3.0 * math.cos(p_ang))), hy_c + int(round(3.0 * math.sin(p_ang)))), 3,
                    )
                pygame.draw.circle(self.screen, (44, 72, 118), (hx_c, hy_c), hat_r, 2)
                pygame.draw.circle(self.screen, (176, 208, 236), (hx_c, hy_c), 2)
            elif role == "prep_helper":
                hat_r = 5
                pygame.draw.circle(self.screen, (66, 142, 186), (hx_c, hy_c), hat_r)
                pygame.draw.circle(self.screen, (32, 68, 96), (hx_c, hy_c), hat_r, 1)
                kx_c = hx_c - int(round(5.5 * ca))
                ky_c = hy_c + int(round(5.5 * sa))
                pygame.draw.circle(self.screen, (116, 192, 224), (kx_c, ky_c), 2)
            else:  # line_chef -> sleek round pillbox/skull cap
                hat_r = 5
                pygame.draw.circle(self.screen, (248, 244, 236), (hx_c, hy_c), hat_r)
                pygame.draw.circle(self.screen, st.scarf_rgb, (hx_c, hy_c), hat_r, 1)
                pygame.draw.circle(self.screen, C["chef_outline"], (hx_c, hy_c), max(2, hat_r - 2), 1)

            # Compact non-overlapping hierarchical badge below each kitchen staff!
            if role == "prep_helper":
                lbl_s = "PHỤ BẾP"
                bg_tag = (36, 108, 134) if active else (46, 82, 98)
                bd_tag = (146, 218, 240)
                fg_tag = C["white"]
            elif active:
                if role == "head_chef":
                    lbl_s = f"TRƯỞNG M7×{n_cook}" if n_cook > 1 else "BẾP TRƯỞNG *"
                    bg_tag, bd_tag, fg_tag = (176, 36, 26), C["gold_trim"], (255, 236, 150)
                elif role == "sous_chef":
                    lbl_s = f"{st.short_label}×{n_cook}" if n_cook > 1 else f"{st.short_label}*"
                    bg_tag, bd_tag, fg_tag = C["btn_dijkstra_bg"], (168, 206, 236), C["white"]
                else:
                    lbl_s = f"Nấu {st.dish_code}×{n_cook}" if n_cook > 1 else f"Nấu {st.dish_code}"
                    bg_tag, bd_tag, fg_tag = C["btn_dijkstra_bg"], C["gold_trim"], C["white"]
            elif n_ready > 0 or head_expediting:
                lbl_s = f"{st.short_label} OK" if role != "head_chef" else "BẾP TRƯỞNG"
                bg_tag = C["chef_btn_ready"] if role != "head_chef" else (132, 26, 36)
                bd_tag = C["gold_trim"]
                fg_tag = C["white"] if role != "head_chef" else (255, 228, 132)
            else:
                lbl_s = st.short_label
                if role == "head_chef":
                    bg_tag, bd_tag, fg_tag = (132, 26, 36), C["gold_trim"], (255, 228, 132)
                elif role == "sous_chef":
                    bg_tag, bd_tag, fg_tag = (34, 62, 108), (168, 206, 236), C["white"]
                else:
                    bg_tag, bd_tag, fg_tag = C["kitchen_stove"], st.scarf_rgb, C["white"]

            ctag = self.font_tiny.render(lbl_s, True, fg_tag)
            if head_expediting:
                cbg = ctag.get_rect(midleft=(csx + 15, csy)).inflate(6, 1)
            else:
                cbg = ctag.get_rect(midtop=(csx, csy + 11 + st.label_y_offset_px)).inflate(6, 1)
            pygame.draw.rect(self.screen, bg_tag, cbg, border_radius=3)
            pygame.draw.rect(self.screen, bd_tag, cbg, 1, border_radius=3)
            self.screen.blit(ctag, ctag.get_rect(center=cbg.center))

        # 3. Actual Plated Dishes sitting on QUẦY RA MÓN waiting for Chef [C] / Robot Pickup!
        if counter_orders:
            shown = counter_orders[:5]
            n_sh = len(shown)
            x_start = 17.68 - 0.56 * (n_sh - 1) / 2.0
            for idx_d, ord_c in enumerate(shown):
                dx_w = x_start + idx_d * 0.56
                dy_w = 15.92
                dsx, dsy = self.world_to_screen(dx_w, dy_w)
                code = ord_c.items[0].code if ord_c.items else "M1"
                self._draw_dish_icon(dsx, dsy, code, scale=0.98, sim_time=sim_time, show_steam=True)

    def _draw_served_table_dishes(self, order_manager: OrderManager, sim_time: float) -> None:
        """Render every delivered Vietnamese dish visibly plated right on top of its dining table!"""
        for tbl in self.env.tables:
            codes = order_manager.get_table_served_dishes(tbl.label)
            if not codes:
                continue
            cx, cy = tbl.center
            if tbl.is_vip:
                offsets = [(-2.15, 0.0), (-1.25, 0.0), (1.10, 0.0), (2.25, 0.0), (-1.70, 0.30), (1.70, -0.30)]
            elif tbl.shape == "booth":
                offsets = [(-0.56, 0.0), (0.56, 0.0), (-0.56, 0.24), (0.56, -0.24)]
            elif tbl.shape == "rect" and tbl.size[1] >= 2.00:
                offsets = [(0.0, 0.68), (0.0, -0.68), (-0.30, 0.36), (0.30, -0.36)]
            elif tbl.shape == "rect" and tbl.size[0] >= 1.50:
                offsets = [(-0.54, 0.12), (0.54, -0.12), (-0.54, -0.28), (0.54, 0.28)]
            elif tbl.shape == "rect":
                offsets = [(-0.28, 0.26), (0.28, -0.26), (0.28, 0.26), (-0.28, -0.26)]
            elif tbl.shape == "umbrella":
                # Place neatly on the outer visible parasol edge so dishes pop clearly!
                offsets = [(-0.46, 0.44), (0.46, 0.44), (-0.46, -0.44), (0.46, -0.44)]
            else:  # round table
                offsets = [(-0.36, 0.32), (0.36, 0.32), (-0.36, -0.32), (0.36, -0.32)]

            for idx_d, code in enumerate(codes[: len(offsets)]):
                ox, oy = offsets[idx_d]
                dsx, dsy = self.world_to_screen(cx + ox, cy + oy)
                self._draw_dish_icon(dsx, dsy, code, scale=0.88, sim_time=sim_time, show_steam=True)

    def _draw_entrance_security_guard(self, sim_time: float) -> None:
        """Render Entrance Security Guard ('BẢO VỆ'), 3-lane serpentine velvet stanchions & group gate."""
        C = cfg.COLORS
        p_left = self.world_to_screen(*cfg.GUARD_ROPE_START)
        p_pivot = self.world_to_screen(*cfg.GUARD_ROPE_GATE_PIVOT)
        p_right = self.world_to_screen(*cfg.GUARD_ROPE_END)

        # 3-lane serpentine velvet dividers (Lane 3 West -> top turn -> Lane 2 Center -> bottom turn -> Lane 1 East)
        d1_top = self.world_to_screen(cfg.GUARD_DIVIDER_1_X, 3.48)
        d1_bot = self.world_to_screen(cfg.GUARD_DIVIDER_1_X, 1.66)
        d2_top = self.world_to_screen(cfg.GUARD_DIVIDER_2_X, 2.66)
        d2_bot = self.world_to_screen(cfg.GUARD_DIVIDER_2_X, 1.00)
        ex_top = self.world_to_screen(cfg.GUARD_EXIT_DIVIDER_X, 3.48)
        ex_bot = self.world_to_screen(cfg.GUARD_EXIT_DIVIDER_X, 1.00)
        w_bot = self.world_to_screen(cfg.GUARD_ROPE_START[0], 1.00)

        # Subtle lane floor guide rails & crimson velvet cords
        pygame.draw.line(self.screen, C["guard_rope_closed"], p_left, p_pivot, 3)
        pygame.draw.line(self.screen, C["guard_rope_closed"], p_left, w_bot, 2)
        pygame.draw.line(self.screen, C["guard_rope_closed"], d1_top, d1_bot, 3)
        pygame.draw.line(self.screen, C["guard_rope_closed"], d2_top, d2_bot, 3)
        pygame.draw.line(self.screen, C["guard_rope_closed"], ex_top, ex_bot, 3)

        # Active Security Gate velvet barrier between p_pivot and p_right
        gate_open = self.env.guard_gate_open
        if gate_open:
            open_end = (p_right[0] - 8, p_right[1] - 24)
            pygame.draw.line(self.screen, C["guard_rope_open"], p_right, open_end, 4)
        else:
            pygame.draw.line(self.screen, C["guard_rope_closed"], p_pivot, p_right, 4)

        # Gleaming brass stanchion posts
        for pt in (p_left, p_pivot, p_right, d1_bot, d2_top, d2_bot, ex_bot, w_bot):
            pygame.draw.circle(self.screen, C["stanchion_rim"], pt, 4)
            pygame.draw.circle(self.screen, C["stanchion_gold"], pt, 2)

        # Security Guard ("BẢO VỆ") top-down character standing at gate post
        gx, gy = self.world_to_screen(*self.env.guard_pos)
        self._shadow_circle(self.screen, (gx, gy), 10, offset=(2, 2), alpha=45)
        if gate_open:
            wave = 0.25 * math.sin(sim_time * 9.0)
            bx = gx + int(round(14 * math.cos(2.35 + wave)))
            by = gy - int(round(14 * math.sin(2.35 + wave)))
            baton_col = C["guard_rope_open"]
        else:
            bx = gx - 14
            by = gy + int(round(2 * math.sin(sim_time * 3.0)))
            baton_col = C["guard_rope_closed"]
        pygame.draw.line(self.screen, C["guard_uniform"], (gx, gy), (bx, by), 4)
        pygame.draw.circle(self.screen, baton_col, (bx, by), 3)

        # Navy uniform shoulders + gold epaulets
        pygame.draw.ellipse(self.screen, C["guard_uniform"], (gx - 9, gy - 6, 18, 12))
        pygame.draw.ellipse(self.screen, C["white"], (gx - 9, gy - 6, 18, 12), 1)
        pygame.draw.circle(self.screen, C["guard_badge"], (gx - 7, gy), 2)
        pygame.draw.circle(self.screen, C["guard_badge"], (gx + 7, gy), 2)
        # Peaked security cap + gold emblem star
        pygame.draw.circle(self.screen, C["guard_cap"], (gx, gy), 6)
        pygame.draw.circle(self.screen, C["guard_badge"], (gx - 2, gy), 2)

        # Crisp Guard label showing active admitted group OR waiting groups/capacity!
        q_cnt = self.env.get_queued_customer_count()
        q_grps = self.env.get_queued_group_count()
        if self.env.guard_active_group_id is not None and gate_open:
            tbl_s = self.env.guard_active_group_table or ""
            lbl = f"BẢO VỆ: MỜI NHÓM #{self.env.guard_active_group_id} -> {tbl_s}"
            bg_c = C["chef_btn_ready"]
        elif q_cnt > 0:
            cap_str = f"{q_grps} nhóm | {q_cnt}/{cfg.USER_MAX_QUEUE_CUSTOMERS}"
            lbl = f"BẢO VỆ: MỜI VÀO ({cap_str})" if gate_open else f"BẢO VỆ: CHẶN ({cap_str})"
            bg_c = C["chef_btn_ready"] if gate_open else C["btn_red"]
        else:
            lbl = "BẢO VỆ"
            bg_c = C["guard_uniform"]
        gt = self.font_tiny.render(lbl, True, C["white"])
        grect = gt.get_rect(midleft=(gx + 12, gy - 8)).inflate(8, 2)
        pygame.draw.rect(self.screen, bg_c, grect, border_radius=4)
        pygame.draw.rect(self.screen, C["gold_trim"], grect, 1, border_radius=4)
        self.screen.blit(gt, gt.get_rect(center=grect.center))

    def _draw_table_order_overlays(self, order_manager: OrderManager) -> None:
        C = cfg.COLORS
        status_color = {
            "COOKING": C["order_cooking"],
            "READY_ON_COUNTER": C["order_ready"],
            "QUEUED_FOR_ROBOT": C["order_queued"],
            "ASSIGNED": C["order_queued"],
            "DELIVERING": C["order_delivering"],
            "OVERDUE": C["order_overdue"],
        }
        for tbl in self.env.tables:
            is_menu_open = (self.active_menu_table is not None and self.active_menu_table.label == tbl.label)
            st = order_manager.get_table_order_status(tbl.label)
            if st is None and not is_menu_open:
                continue
            col = C["select_ring"] if is_menu_open else status_color[st]
            lw = 4 if is_menu_open else 3
            cx, cy = tbl.center
            if tbl.shape in ("round", "umbrella"):
                sc = self.world_to_screen(cx, cy)
                base_rad = int(round(tbl.radius * cfg.PIXELS_PER_METER))
                rad = (int(base_rad * 1.24) if tbl.shape == "umbrella" else base_rad) + (5 if is_menu_open else 3)
                pygame.draw.circle(self.screen, col, sc, rad, lw)
            else:
                tw, th = tbl.size
                inf = 10 if is_menu_open else 6
                tr = self.world_rect_to_pygame(cx - tw / 2.0, cy - th / 2.0, tw, th).inflate(inf, inf)
                pygame.draw.rect(self.screen, col, tr, lw, border_radius=7)

    def _draw_chef_counter_button(self, order_manager: OrderManager) -> None:
        C = cfg.COLORS
        ready_cnt = len(order_manager.get_ready_on_counter_orders())
        r = self.chef_button_rect
        mpos = self._get_map_mouse_pos()
        hovered = mpos is not None and r.collidepoint(mpos)

        bg = C["chef_btn_ready"] if ready_cnt > 0 else C["chef_btn_idle"]
        if hovered:
            bg = C["btn_hover"] if ready_cnt == 0 else C["chef_btn_hover"]
        border = C["chef_btn_border"] if ready_cnt > 0 else C["gold_trim"]
        pygame.draw.rect(self.screen, bg, r, border_radius=5)
        pygame.draw.rect(self.screen, border, r, 2, border_radius=5)

        lbl = f"[C] RA MÓN ({ready_cnt})" if ready_cnt > 0 else "[C] QUẦY RA MÓN"
        txt = self.font_tiny.render(lbl, True, C["white"])
        self.screen.blit(txt, txt.get_rect(center=r.center))

    def _draw_speech_bubbles(self, order_manager: OrderManager) -> None:
        C = cfg.COLORS
        placed: List[pygame.Rect] = []
        for b in order_manager.speech_bubbles:
            sx, sy = self.world_to_screen(*b.world_xy)
            txt = self.font_small.render(b.text, True, C["bubble_text"])
            bw = txt.get_width() + 14
            bh = txt.get_height() + 8
            bx = max(8, min(cfg.MAP_PIXEL_W - bw - 8, sx - bw // 2))
            prefer_below = (sy - bh - 24) < 38
            by = (sy + 24) if prefer_below else (sy - bh - 24)
            by = max(38, min(cfg.MAP_PIXEL_H - bh - 14, by))
            rect = pygame.Rect(bx, by, bw, bh)

            # Stack vertically if overlapping an already-placed bubble
            for _ in range(len(placed) + 1):
                if not any(rect.colliderect(p) for p in placed):
                    break
                if prefer_below:
                    rect.y = min(cfg.MAP_PIXEL_H - bh - 14, rect.y + bh + 6)
                else:
                    nxt_y = rect.y - (bh + 6)
                    if nxt_y >= 38:
                        rect.y = nxt_y
                    else:
                        rect.y = min(cfg.MAP_PIXEL_H - bh - 14, sy + 24)
                        prefer_below = True
            placed.append(rect)

            pygame.draw.rect(self.screen, C["bubble_bg"], rect, border_radius=6)
            pygame.draw.rect(self.screen, C["bubble_border"], rect, 2, border_radius=6)
            tx = max(rect.left + 10, min(rect.right - 10, sx))
            if rect.top >= sy:
                # Bubble sits below robot -> pointer tail faces UP toward robot
                pygame.draw.polygon(self.screen, C["bubble_bg"], [(tx - 5, rect.top + 1), (tx + 5, rect.top + 1), (tx, rect.top - 7)])
                pygame.draw.line(self.screen, C["bubble_border"], (tx - 5, rect.top), (tx, rect.top - 7), 2)
                pygame.draw.line(self.screen, C["bubble_border"], (tx + 5, rect.top), (tx, rect.top - 7), 2)
            else:
                # Bubble sits above robot -> pointer tail faces DOWN toward robot
                pygame.draw.polygon(self.screen, C["bubble_bg"], [(tx - 5, rect.bottom - 1), (tx + 5, rect.bottom - 1), (tx, rect.bottom + 7)])
                pygame.draw.line(self.screen, C["bubble_border"], (tx - 5, rect.bottom), (tx, rect.bottom + 7), 2)
                pygame.draw.line(self.screen, C["bubble_border"], (tx + 5, rect.bottom), (tx, rect.bottom + 7), 2)
            self.screen.blit(txt, txt.get_rect(center=rect.center))

    def hit_test_mapping_button(self, window_pos: Tuple[int, int]) -> Optional[str]:
        """Hit-test interactive buttons on the Pre-Service Odometry Mapping Banner."""
        lpos = self.window_to_logical(window_pos)
        for key, rect in self._mapping_hit_rects.items():
            if rect.collidepoint(lpos):
                return key
        return None

    def _draw_odometry_mapping_overlay(
        self,
        target_surf: pygame.Surface,
        scanner,
        fleet: FleetManager,
    ) -> None:
        """Render Pre-Service R1 Odometry Mapping banner, progress bar & action buttons."""
        C = cfg.COLORS
        mouse_pos = self._get_logical_mouse_pos()
        self._mapping_hit_rects = {}
        r1 = fleet.agents[0]
        phase = scanner.phase

        if phase == "WAIT_FOR_SCAN":
            card = pygame.Rect((cfg.MAP_PIXEL_W - 560) // 2, 16, 560, 128)
            self._shadow_rect(target_surf, card, offset=(4, 6), alpha=110, radius=10)
            pygame.draw.rect(target_surf, (26, 22, 28), card, border_radius=10)
            pygame.draw.rect(target_surf, C["gold_trim"], card, 2, border_radius=10)

            t1 = self.font_title.render("BƯỚC 1: QUÉT XÂY DỰNG BẢN ĐỒ NHÀ HÀNG (R1 ODOMETRY + LIDAR)", True, C["gold_trim"])
            target_surf.blit(t1, t1.get_rect(midtop=(card.centerx, card.y + 10)))
            r1_kind = "Omni 3 bánh" if r1.robot_type == cfg.ROBOT_TYPE_OMNI else "Vi sai 2 bánh"
            t2 = self.font_small.render(
                f"Bản đồ hiện tại: 0.0% (Chưa quét) | Robot R1 ({r1_kind}) sẵn sàng quét toàn bộ 19 khu vực nhà hàng",
                True, C["text_primary"],
            )
            target_surf.blit(t2, t2.get_rect(midtop=(card.centerx, card.y + 33)))
            t3 = self.font_tiny.render(
                "Bấm nút bên dưới để R1 chạy định vị Odometry + quét LiDAR vẽ hoàn chỉnh bản đồ rồi mới mở quán phục vụ",
                True, C["text_muted"],
            )
            target_surf.blit(t3, t3.get_rect(midtop=(card.centerx, card.y + 52)))

            btn_scan = pygame.Rect(card.x + 70, card.y + 74, 300, 38)
            btn_skip = pygame.Rect(btn_scan.right + 12, card.y + 74, 108, 38)
            self._mapping_hit_rects["start_scan"] = btn_scan
            self._mapping_hit_rects["skip_scan"] = btn_skip

            hov_s = btn_scan.collidepoint(mouse_pos)
            pygame.draw.rect(target_surf, C["chef_btn_hover"] if hov_s else C["chef_btn_ready"], btn_scan, border_radius=7)
            pygame.draw.rect(target_surf, C["chef_btn_border"], btn_scan, 2, border_radius=7)
            px_i, py_i = btn_scan.x + 18, btn_scan.centery
            pygame.draw.polygon(target_surf, C["white"], [(px_i, py_i - 6), (px_i, py_i + 6), (px_i + 10, py_i)])
            lbl_s = self.font_body.render("QUÉT BẢN ĐỒ (R1 ODOMETRY) [S]", True, C["white"])
            target_surf.blit(lbl_s, lbl_s.get_rect(midleft=(px_i + 18, py_i)))

            hov_k = btn_skip.collidepoint(mouse_pos)
            pygame.draw.rect(target_surf, C["btn_hover"] if hov_k else (58, 50, 56), btn_skip, border_radius=7)
            pygame.draw.rect(target_surf, C["panel_border"], btn_skip, 1, border_radius=7)
            lbl_k = self.font_small.render("Bỏ qua >>", True, C["text_muted"] if not hov_k else C["white"])
            target_surf.blit(lbl_k, lbl_k.get_rect(center=btn_skip.center))
            return

        if phase == "SCANNING":
            card = pygame.Rect((cfg.MAP_PIXEL_W - 690) // 2, 10, 690, 82)
            self._shadow_rect(target_surf, card, offset=(3, 5), alpha=96, radius=9)
            pygame.draw.rect(target_surf, (24, 22, 28), card, border_radius=9)
            pygame.draw.rect(target_surf, (66, 214, 232), card, 2, border_radius=9)

            wp_cur = min(scanner.wp_idx + 1, scanner.total_waypoints)
            t1 = self.font_body.render(
                f"R1 ĐANG QUÉT BẢN ĐỒ (ODOMETRY + LIDAR) — Điểm {wp_cur}/{scanner.total_waypoints}: {scanner.current_zone_name}",
                True, C["gold_trim"],
            )
            target_surf.blit(t1, (card.x + 12, card.y + 7))

            # Progress bar
            cov = scanner.coverage_pct
            pb = pygame.Rect(card.x + 12, card.y + 29, 340, 16)
            pygame.draw.rect(target_surf, (44, 40, 48), pb, border_radius=5)
            fill_w = max(4, int(round(pb.w * min(1.0, cov / 100.0))))
            pygame.draw.rect(target_surf, (24, 178, 128), (pb.x, pb.y, fill_w, pb.h), border_radius=5)
            pygame.draw.rect(target_surf, C["gold_trim"], pb, 1, border_radius=5)
            pt = self.font_tiny.render(f"Độ phủ bản đồ: {cov:.1f}% ({fleet.occ_grid.get_explored_cells()} ô)", True, C["white"])
            target_surf.blit(pt, pt.get_rect(center=pb.center))

            # Live Odometry pose & drift readout
            ox, oy, oth = r1.robot.odom_pose
            o_str = f"Odom: ({ox:.1f}, {oy:.1f}, {math.degrees(oth):.0f}°) | Sai số: {r1.robot.odom_error_m:.2f}m | Quãng: {scanner.scan_distance_m:.0f}m"
            target_surf.blit(self.font_tiny.render(o_str, True, (152, 242, 255)), (card.x + 12, card.y + 53))

            # 3 crisp control pills on right side of scanning bar
            b_spd = pygame.Rect(card.x + 364, card.y + 27, 94, 28)
            b_view = pygame.Rect(b_spd.right + 6, card.y + 27, 134, 28)
            b_skip = pygame.Rect(b_view.right + 6, card.y + 27, 74, 28)
            self._mapping_hit_rects["cycle_speed"] = b_spd
            self._mapping_hit_rects["toggle_pure_map"] = b_view
            self._mapping_hit_rects["skip_scan"] = b_skip

            for br, blbl, act_bg in (
                (b_spd, f"Tốc độ: {scanner.speed_mult}×", C["btn_active"]),
                (b_view, f"[B] Map thuần: {'ON' if scanner.pure_map_view else 'OFF'}", C["btn_omni_bg"] if scanner.pure_map_view else (56, 50, 58)),
                (b_skip, "Bỏ qua", (118, 44, 48)),
            ):
                hov = br.collidepoint(mouse_pos)
                pygame.draw.rect(target_surf, C["btn_hover"] if hov else act_bg, br, border_radius=5)
                pygame.draw.rect(target_surf, C["gold_trim"] if hov else C["panel_border"], br, 1, border_radius=5)
                bt = self.font_tiny.render(blbl, True, C["white"])
                target_surf.blit(bt, bt.get_rect(center=br.center))
            return

        if phase == "SCAN_COMPLETE":
            card = pygame.Rect((cfg.MAP_PIXEL_W - 630) // 2, 12, 630, 114)
            self._shadow_rect(target_surf, card, offset=(4, 6), alpha=110, radius=10)
            pygame.draw.rect(target_surf, (22, 34, 30), card, border_radius=10)
            pygame.draw.rect(target_surf, (66, 224, 148), card, 2, border_radius=10)

            t1 = self.font_title.render("HOÀN TẤT QUÉT TOÀN BỘ BẢN ĐỒ NHÀ HÀNG (ODOMETRY + LIDAR)", True, (118, 252, 178))
            t1_rect = t1.get_rect(midtop=(card.centerx + 8, card.y + 10))
            target_surf.blit(t1, t1_rect)
            # Crisp vector checkmark left of title
            cx_k, cy_k = t1_rect.left - 14, t1_rect.centery
            pygame.draw.lines(target_surf, (118, 252, 178), False, [(cx_k - 5, cy_k), (cx_k - 1, cy_k + 4), (cx_k + 6, cy_k - 4)], 2)
            stats = (
                f"Độ phủ: {scanner.coverage_pct:.1f}% ({fleet.occ_grid.get_explored_cells()} ô)  |  "
                f"Quãng đường R1: {scanner.scan_distance_m:.1f}m  |  "
                f"Sai số Odom: {r1.robot.odom_error_m:.2f}m ({r1.robot.odom_heading_err_deg:.1f}°)"
            )
            t2 = self.font_small.render(stats, True, C["white"])
            target_surf.blit(t2, t2.get_rect(midtop=(card.centerx, card.y + 34)))

            b_run = pygame.Rect(card.x + 24, card.y + 62, 282, 38)
            b_pure = pygame.Rect(b_run.right + 10, card.y + 62, 174, 38)
            b_re = pygame.Rect(b_pure.right + 10, card.y + 62, 106, 38)
            self._mapping_hit_rects["start_service"] = b_run
            self._mapping_hit_rects["toggle_pure_map"] = b_pure
            self._mapping_hit_rects["rescan_map"] = b_re

            hov_r = b_run.collidepoint(mouse_pos)
            pygame.draw.rect(target_surf, C["chef_btn_hover"] if hov_r else C["chef_btn_ready"], b_run, border_radius=7)
            pygame.draw.rect(target_surf, C["chef_btn_border"], b_run, 2, border_radius=7)
            rx_i, ry_i = b_run.x + 16, b_run.centery
            pygame.draw.polygon(target_surf, C["white"], [(rx_i, ry_i - 6), (rx_i, ry_i + 6), (rx_i + 10, ry_i)])
            run_txt = self.font_body.render("CHẠY MÔ PHỎNG PHỤC VỤ [Enter]", True, C["white"])
            target_surf.blit(run_txt, run_txt.get_rect(midleft=(rx_i + 18, ry_i)))

            hov_p = b_pure.collidepoint(mouse_pos)
            p_bg = C["btn_omni_bg"] if scanner.pure_map_view else (52, 62, 72)
            pygame.draw.rect(target_surf, C["btn_hover"] if hov_p else p_bg, b_pure, border_radius=7)
            pygame.draw.rect(target_surf, (112, 244, 255) if scanner.pure_map_view else C["panel_border"], b_pure, 1, border_radius=7)
            p_lbl = "[B] Xem Nhà Hàng" if scanner.pure_map_view else "[B] Xem Bản Đồ Thuần"
            pt2 = self.font_small.render(p_lbl, True, C["white"])
            target_surf.blit(pt2, pt2.get_rect(center=b_pure.center))

            hov_re = b_re.collidepoint(mouse_pos)
            pygame.draw.rect(target_surf, C["btn_hover"] if hov_re else (64, 52, 46), b_re, border_radius=7)
            pygame.draw.rect(target_surf, C["panel_border"], b_re, 1, border_radius=7)
            rt2 = self.font_small.render("[S] Quét Lại", True, C["white"])
            target_surf.blit(rt2, rt2.get_rect(center=b_re.center))

    def render_stage3(
        self,
        fleet: FleetManager,
        order_manager: OrderManager,
        auto_chef: bool,
        sim_time: float,
        fps: float,
        auto_sim: bool = False,
        scanner=None,
    ) -> None:
        self._map_render_frame += 1
        force_map_refresh = (scanner is not None and scanner.is_pre_service)
        if self._cached_minimap_surf is None or force_map_refresh or (self._map_render_frame % 3 == 0):
            self._refresh_occ_grid_surfaces(fleet.occ_grid)

        C = cfg.COLORS
        sel = fleet.selected_agent

        # 1. Pre-baked Hoi An architectural floorplan OR Full-Contrast Built Occupancy Grid Map!
        pure_map = bool(scanner is not None and scanner.pure_map_view and self._cached_pure_map_surf is not None)
        if pure_map:
            self.screen.blit(self._cached_pure_map_surf, (0, 0))
        else:
            self.screen.blit(self._static_surface, (0, 0))
            if self.show_lidar_map_overlay and self._cached_overlay_surf is not None:
                self.screen.blit(self._cached_overlay_surf, (0, 0))

        # 2. Live Table Order Status rings, Served Dishes on Tables, Animated Kitchen Chef & Pass Counter Chef Button
        if not pure_map:
            self._draw_table_order_overlays(order_manager)
            self._draw_served_table_dishes(order_manager, sim_time)
            self._draw_kitchen_chef_and_counter_dishes(order_manager, sim_time)
            self._draw_chef_counter_button(order_manager)

        # 3. Selected robot LiDAR rays & hit points
        if self.show_lidar and sel.last_scan is not None:
            ox, oy = self.world_to_screen(*sel.last_scan.origin)
            for i in range(len(sel.last_scan.ray_endpoints)):
                ex, ey = self.world_to_screen(sel.last_scan.ray_endpoints[i, 0], sel.last_scan.ray_endpoints[i, 1])
                pygame.draw.line(self.screen, C["lidar_ray"], (ox, oy), (ex, ey), 1)
                if sel.last_scan.hit_mask[i]:
                    pygame.draw.circle(self.screen, C["lidar_hit"], (ex, ey), 2)

        # 4. Selective Trajectory Display: hidden by default; shown ONLY for the chosen robot when enabled!
        if self.show_selected_path:
            if len(sel.robot.trail) >= 2:
                pygame.draw.lines(self.screen, sel.color_rgb, False, [self.world_to_screen(px, py) for px, py in sel.robot.trail], 2)
            if sel.navigator.current_plan and sel.navigator.current_plan.success and len(sel.navigator.current_plan.path) >= 2:
                path_col = C["path_astar"] if fleet.algorithm == "A*" else C["path_dijkstra"]
                pygame.draw.lines(self.screen, path_col, False, [self.world_to_screen(px, py) for px, py in sel.navigator.current_plan.path], 3)
            if sel.navigator.last_trajectory is not None and len(sel.navigator.last_trajectory) >= 2:
                pygame.draw.lines(self.screen, C["dwa_traj"], False, [self.world_to_screen(p[0], p[1]) for p in sel.navigator.last_trajectory], 3)
            if sel.navigator.last_lookahead is not None:
                pygame.draw.circle(self.screen, C["lookahead"], self.world_to_screen(*sel.navigator.last_lookahead), 6, 3)
            if sel.navigator.goal is not None:
                gx, gy = self.world_to_screen(*sel.navigator.goal)
                pygame.draw.circle(self.screen, C["goal"], (gx, gy), 7, 2)
                pygame.draw.line(self.screen, C["goal"], (gx - 6, gy), (gx + 6, gy), 2)
                pygame.draw.line(self.screen, C["goal"], (gx, gy - 6), (gx, gy + 6), 2)

        # 4b. During Pre-Service Odometry Mapping: draw R1's Odometry dead-reckoning trail & estimated pose ghost!
        if scanner is not None and scanner.phase in ("SCANNING", "SCAN_COMPLETE"):
            r1_rob = fleet.agents[0].robot
            if len(r1_rob.odom_trail) >= 2:
                opts = [self.world_to_screen(px, py) for px, py in r1_rob.odom_trail]
                pygame.draw.lines(self.screen, (255, 198, 52), False, opts, 2)
            # Draw Odometry estimated pose ring (amber dashed-style halo)
            ox_s, oy_s = self.world_to_screen(r1_rob.odom_x, r1_rob.odom_y)
            pygame.draw.circle(self.screen, (255, 198, 52), (ox_s, oy_s), 14, 2)
            # Draw planned scan route for current leg
            if scanner.phase == "SCANNING" and fleet.agents[0].navigator.current_plan and fleet.agents[0].navigator.current_plan.success:
                p_pts = [self.world_to_screen(px, py) for px, py in fleet.agents[0].navigator.current_plan.path]
                if len(p_pts) >= 2:
                    pygame.draw.lines(self.screen, (66, 214, 232), False, p_pts, 2)

        # 5. Entrance Security Guard ("BẢO VỆ") & 3-Lane Velvet Queue + People (hidden in Pure Map inspection view!)
        if not pure_map:
            self._draw_entrance_security_guard(sim_time)
        palette = cfg.PEDESTRIAN_PALETTE
        for p in self.env.pedestrians:
            shirt = C["staff_walker"] if p.role == "STAFF_WALKER" else palette[p.style_idx % len(palette)]
            # Subtle cohesive ring under dining parties (size >= 2) while queuing & walking together!
            if p.role == "CUSTOMER" and p.group_size >= 2 and p.state == "ENTERING":
                px_s, py_s = self.world_to_screen(p.x, p.y)
                pygame.draw.circle(self.screen, shirt, (px_s, py_s), 11, 2)
            self._draw_person(
                p.x, p.y, p.heading, shirt,
                seated=(p.state == "SEATED"),
                ordered=bool(p.ordered_item),
                is_staff=(p.role == "STAFF_WALKER"),
                ped_id=p.ped_id,
                is_vip=(p.assigned_table in ("VIP 1", "VIP 2")),
                group_member_idx=p.group_member_idx,
            )
            if p.role == "CUSTOMER" and p.group_size >= 2 and p.state == "ENTERING" and p.group_member_idx == 0:
                px_s, py_s = self.world_to_screen(p.x, p.y)
                gtag = self.font_tiny.render(f"N{p.group_id}", True, C["white"])
                gbg = gtag.get_rect(midbottom=(px_s, py_s - 9)).inflate(4, 1)
                pygame.draw.rect(self.screen, C["bg_panel"], gbg, border_radius=3)
                pygame.draw.rect(self.screen, shirt, gbg, 1, border_radius=3)
                self.screen.blit(gtag, gtag.get_rect(center=gbg.center))

        for tbl in self.env.tables:
            cnt = self.env.get_table_seated_count(tbl.label)
            if cnt > 0:
                tx, ty = self.world_to_screen(*tbl.center)
                if tbl.is_vip:
                    tx, ty = self.world_to_screen(tbl.center[0] + 1.55, tbl.center[1])
                elif tbl.shape == "booth":
                    tx += 26
                elif tbl.shape == "rect" and tbl.size[0] >= 1.50:
                    tx += 23
                elif tbl.shape == "rect" and tbl.size[1] >= 2.00:
                    ty += 17
                elif tbl.shape == "rect":
                    tx -= 24
                else:
                    ty += 17
                b_surf = self.font_tiny.render(f"{cnt}/{tbl.capacity}", True, C["bg_panel"])
                b_rect = b_surf.get_rect(center=(tx, ty)).inflate(6, 2)
                pygame.draw.rect(self.screen, C["order_badge"], b_rect, border_radius=3)
                self.screen.blit(b_surf, b_surf.get_rect(center=b_rect.center))

        # 6. All 5 Serving Robots with Carried Dish Visuals (selected robot drawn last on top)
        for i, a in enumerate(fleet.agents):
            if i != fleet.selected_idx:
                self._draw_fleet_robot(a, is_selected=False, sim_time=sim_time)
        self._draw_fleet_robot(sel, is_selected=True, sim_time=sim_time)

        # 7. Late-Delivery Apology Speech Bubbles
        self._draw_speech_bubbles(order_manager)

        # 8. Floating Top Alerts (PAUSED / Overdue SLA / Low Battery)
        overdue = order_manager.get_overdue_orders()
        if self.paused:
            badge = pygame.Rect(cfg.MAP_PIXEL_W // 2 - 75, 10, 150, 26)
            pygame.draw.rect(self.screen, C["pause_badge_bg"], badge, border_radius=6)
            pygame.draw.rect(self.screen, C["white"], badge, 2, border_radius=6)
            ptxt = self.font_body.render("PAUSED [Space]", True, C["white"])
            self.screen.blit(ptxt, ptxt.get_rect(center=badge.center))
        elif overdue or fleet.active_alerts:
            parts: List[str] = []
            if overdue:
                o_str = ", ".join(f"{o.table_label}({int(o.wait_time_s(sim_time))}s)" for o in overdue[:2])
                extra_o = f"+{len(overdue) - 2}" if len(overdue) > 2 else ""
                parts.append(f"TRỄ >{int(order_manager.sla_warn_s)}s: {o_str}{extra_o}")
            if fleet.active_alerts:
                b_str = ", ".join(fleet.active_alerts[:2])
                extra_b = f"+{len(fleet.active_alerts) - 2}" if len(fleet.active_alerts) > 2 else ""
                parts.append(f"PIN YẾU: {b_str}{extra_b}")
            alert_str = " | ".join(parts)
            atxt = self.font_small.render(alert_str, True, C["white"])
            abg = atxt.get_rect(midtop=(cfg.MAP_PIXEL_W // 2, 8)).inflate(18, 8)
            pygame.draw.rect(self.screen, C["alert_banner_bg"], abg, border_radius=6)
            pygame.draw.rect(self.screen, C["battery_warn"], abg, 2, border_radius=6)
            self.screen.blit(atxt, atxt.get_rect(center=abg.center))

        # 9. Complete Stage 3/4 Right Dashboard (466 x 680 px) + Sharp Logical Overlays (Table Menu / Manual HUD / Startup Modal)
        self._draw_stage3_side_panel(fleet, order_manager, auto_chef, sim_time, fps, auto_sim=auto_sim)

        def _draw_overlays(surf: pygame.Surface) -> None:
            # Manual control HUD pill at bottom-center of map whenever selected robot is in MANUAL
            if not self.setup_modal_open and sel.mode == "MANUAL":
                m_hint = (
                    f"MANUAL {sel.name} (Omni 3B): WASD trượt ngang | Q/E xoay | [Tab] về AUTO"
                    if sel.robot_type == cfg.ROBOT_TYPE_OMNI
                    else f"MANUAL {sel.name} (Vi sai): W/S tiến-lùi | A/D quay | [Tab] về AUTO"
                )
                mt = self.font_small.render(m_hint, True, C["white"])
                mb_y = (cfg.MAP_PIXEL_H - 32) if self.map_zoom > 1.001 else (cfg.MAP_PIXEL_H - 8)
                mbg = mt.get_rect(midbottom=(cfg.MAP_PIXEL_W // 2, mb_y)).inflate(18, 6)
                pygame.draw.rect(surf, C["manual_badge"], mbg, border_radius=6)
                pygame.draw.rect(surf, C["gold_trim"], mbg, 2, border_radius=6)
                surf.blit(mt, mt.get_rect(center=mbg.center))
            if not self.setup_modal_open and scanner is not None and scanner.is_pre_service:
                self._draw_odometry_mapping_overlay(surf, scanner, fleet)
            if not self.setup_modal_open and self.active_menu_table is not None:
                self._draw_table_menu_popup(surf, sim_time)
            if self.setup_modal_open:
                self._draw_setup_modal(fleet, sim_time=sim_time, target_surf=surf)

        self._present_frame(overlay_drawer=_draw_overlays)

    def _draw_stage3_side_panel(
        self,
        fleet: FleetManager,
        order_manager: OrderManager,
        auto_chef: bool,
        sim_time: float,
        fps: float,
        auto_sim: bool = False,
    ) -> None:
        C = cfg.COLORS
        sel = fleet.selected_agent
        panel_rect = pygame.Rect(cfg.MAP_PIXEL_W, 0, self.panel_w, cfg.WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, C["bg_panel"], panel_rect)
        pygame.draw.line(self.screen, C["panel_border"], (cfg.MAP_PIXEL_W, 0), (cfg.MAP_PIXEL_W, cfg.WINDOW_HEIGHT), 2)

        x0 = cfg.MAP_PIXEL_W + 12
        bw = self.panel_w - 24   # 442 px
        title = self.font_title.render("NHÀ HÀNG PHỐ CỔ HỘI AN", True, C["gold_trim"])
        self.screen.blit(title, (x0, 11))

        ready_cnt = len(order_manager.get_ready_on_counter_orders())
        mouse_pos = self._get_logical_mouse_pos()

        for btn in self.buttons:
            border_col = C["panel_border"]
            border_w = 1
            if btn.key.startswith("select_r"):
                idx = int(btn.key[-1])
                if idx >= len(fleet.agents):
                    continue
                ag = fleet.agents[idx]
                tags = ("·O" if ag.robot_type == cfg.ROBOT_TYPE_OMNI else "") + ("·M" if ag.mode == "MANUAL" else "")
                btn.label = f"{ag.name}{tags} {ag.robot.battery_pct:.0f}%"
                btn.color = cfg.ROBOT_PILL_COLORS[idx % len(cfg.ROBOT_PILL_COLORS)]
                if idx == fleet.selected_idx:
                    border_col = C["select_ring"]
                    border_w = 2
                elif ag.mode == "MANUAL":
                    border_col = C["manual_badge"]
                    border_w = 2
                elif ag.robot.battery_pct <= cfg.BATTERY_LOW_WARN and ag.state != "CHARGING":
                    border_col = C["battery_crit"]
                    border_w = 2
            elif btn.key == "toggle_planner":
                btn.label = f"[G] {fleet.algorithm}"
                btn.color = C["btn_astar_bg"] if fleet.algorithm == "A*" else C["btn_dijkstra_bg"]
            elif btn.key == "toggle_mode":
                btn.label = f"[Tab] {sel.mode}"
                btn.color = C["manual_badge"] if sel.mode == "MANUAL" else C["btn_active"]
                if sel.mode == "MANUAL":
                    border_col = C["gold_trim"]
                    border_w = 2
            elif btn.key == "toggle_autosim":
                btn.label = f"[U] Sim: {'ON' if auto_sim else 'OFF'}"
                btn.color = C["btn_green"] if auto_sim else C["btn_bg"]
                if auto_sim:
                    border_col = C["chef_btn_border"]
                    border_w = 2
            elif btn.key == "add_customer":
                can_add, _ = self.env.can_user_spawn_group(is_solo=False)
                can_solo, _ = self.env.can_user_spawn_group(is_solo=True)
                if can_add or can_solo:
                    btn.label = "[+] Thêm Khách"
                    btn.color = C["btn_green"]
                elif self.env.user_spawn_cooldown_s > 0.05:
                    btn.label = f"Chờ {self.env.user_spawn_cooldown_s:.1f}s"
                    btn.color = C["btn_bg"]
                else:
                    btn.label = "Cổng kín"
                    btn.color = C["btn_bg"]
            elif btn.key == "go_charge":
                btn.label = f"Sạc {sel.home_dock_label}"
            elif btn.key == "toggle_path":
                btn.label = "[V] QĐ"
                btn.color = C["btn_active"] if self.show_selected_path else C["btn_bg"]
            elif btn.key == "toggle_lidar":
                btn.label = "[L] Tia"
                btn.color = C["btn_active"] if self.show_lidar else C["btn_bg"]
            elif btn.key == "toggle_map":
                btn.label = "[M] Map"
                btn.color = C["btn_active"] if self.show_lidar_map_overlay else C["btn_bg"]
            elif btn.key == "export_report":
                btn.label = "[E] Xuất BTL"
                btn.color = C["btn_export"]
                border_col = C["gold_trim"]

            col = C["btn_hover"] if btn.rect.collidepoint(mouse_pos) else btn.color
            pygame.draw.rect(self.screen, col, btn.rect, border_radius=5)
            pygame.draw.rect(self.screen, border_col, btn.rect, border_w, border_radius=5)
            use_tiny = btn.key.startswith("select_r") or btn.rect.y == 99
            fnt = self.font_tiny if use_tiny else self.font_small
            t = fnt.render(btn.label, True, C["white"])
            self.screen.blit(t, t.get_rect(center=btn.rect.center))

        # Clean Interaction Hint Caption (y=128..143)
        if self.active_menu_table is not None:
            menu_caption = f"Đang mở Menu bàn {self.active_menu_table.label} — Click món trên menu nổi để gọi!"
        else:
            menu_caption = "Click vào bàn bất kỳ trên bản đồ để mở Menu gọi món | [Tab] Auto/Manual"
        self.screen.blit(self.font_small.render(menu_caption, True, C["gold_trim"]), (x0, 128))

        # Status / Event Strip (y=147..169)
        status_rect = pygame.Rect(x0, 147, bw, 22)
        has_urgent = bool(order_manager.get_overdue_orders()) or (
            sel.robot.battery_pct <= cfg.BATTERY_LOW_WARN and sel.state != "CHARGING"
        )
        status_bg = C["alert_banner_bg"] if has_urgent else C["panel_card"]
        pygame.draw.rect(self.screen, status_bg, status_rect, border_radius=5)
        pygame.draw.rect(self.screen, C["panel_border"], status_rect, 1, border_radius=5)
        display_msg = self.toast_message if self.toast_message else f"{sel.name}: {sel.navigator.last_status}"
        s_col = C["white"] if has_urgent else C["lookahead"]
        if not has_urgent:
            if "CẢNH BÁO" in display_msg or "Unreachable" in display_msg or "Chạm" in display_msg:
                s_col = C["battery_crit"]
            elif "Xin lỗi" in display_msg:
                s_col = C["lookahead"]
            elif "giao xong" in display_msg or "sạc xong" in display_msg or "Đã xuất" in display_msg:
                s_col = C["battery_ok"]
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(status_rect.inflate(-8, 0))
        self.screen.blit(self.font_small.render(display_msg, True, s_col), (status_rect.x + 8, status_rect.y + 3))
        self.screen.set_clip(prev_clip)

        # =====================================================================
        # LIVE ORDER QUEUE & TABLE DASHBOARD (y=174..458, 442 x 284 px, 10 rows!)
        # =====================================================================
        dash = pygame.Rect(x0, 174, bw, 284)
        pygame.draw.rect(self.screen, C["panel_card"], dash, border_radius=6)
        pygame.draw.rect(self.screen, C["panel_border"], dash, 1, border_radius=6)

        active_orders = order_manager.get_active_orders()
        overdue_cnt = len(order_manager.get_overdue_orders())
        hdr_text = (
            f"ĐƠN ĐANG ĐỢI: {len(active_orders)}  |  Chín: {ready_cnt}  |  "
            f"Trễ: {overdue_cnt}  |  Thu: {format_vnd_short(order_manager.total_revenue_vnd)}"
        )
        self.screen.blit(self.font_body.render(hdr_text, True, C["gold_trim"]), (dash.x + 8, dash.y + 4))
        pygame.draw.line(self.screen, C["panel_border"], (dash.left + 4, dash.y + 23), (dash.right - 4, dash.y + 23), 1)

        # Table Column Headers (y=223..238)
        col_x = (dash.x + 8, dash.x + 56, dash.x + 226, dash.x + 282, dash.x + 324)
        for cx_h, h_lbl in zip(col_x, ("Bàn", "Món đã gọi", "Chi phí", "Chờ", "Trạng thái")):
            self.screen.blit(self.font_tiny.render(h_lbl, True, C["text_muted"]), (cx_h, dash.y + 26))
        pygame.draw.line(self.screen, C["panel_border"], (dash.left + 4, dash.y + 40), (dash.right - 4, dash.y + 40), 1)

        # Live Order Rows (up to 9 rows x 22 px = 198 px -> y=241..439)
        row_y = dash.y + 43
        max_rows = cfg.STAGE3_ORDER_DASHBOARD_ROWS
        if not active_orders:
            empty_txt = self.font_small.render(
                "Chưa có đơn chờ — Click bất kỳ bàn nào trên bản đồ để gọi món!", True, C["text_muted"]
            )
            self.screen.blit(empty_txt, empty_txt.get_rect(center=(dash.centerx, dash.y + 135)))
        else:
            for r_i, o in enumerate(active_orders[:max_rows]):
                row_rect = pygame.Rect(dash.x + 4, row_y, dash.w - 8, 20)
                if o.is_overdue:
                    pygame.draw.rect(self.screen, C["order_overdue_row"], row_rect, border_radius=3)
                elif r_i % 2 == 1:
                    pygame.draw.rect(self.screen, C["order_row_alt"], row_rect, border_radius=3)

                # Col 1: Table Label (VIP highlighted crimson pill)
                if o.is_vip:
                    v_pill = pygame.Rect(col_x[0] - 2, row_y + 2, 42, 16)
                    pygame.draw.rect(self.screen, C["vip_tag_bg"], v_pill, border_radius=3)
                    t_surf = self.font_tiny.render(o.table_label, True, C["gold_trim"])
                    self.screen.blit(t_surf, t_surf.get_rect(center=v_pill.center))
                else:
                    self.screen.blit(self.font_small.render(o.table_label, True, C["text_primary"]), (col_x[0], row_y + 2))

                # Col 2: Dish name (clipped cleanly within 166 px)
                item_clip = pygame.Rect(col_x[1], row_y, 166, 20)
                self.screen.set_clip(item_clip)
                self.screen.blit(self.font_small.render(o.items_summary(), True, C["text_primary"]), (col_x[1], row_y + 2))
                self.screen.set_clip(prev_clip)

                # Col 3: Cost
                self.screen.blit(
                    self.font_small.render(format_vnd_short(o.total_cost_vnd), True, C["gold_trim"]),
                    (col_x[2], row_y + 2),
                )

                # Col 4: Wait time
                wait_s = int(o.wait_time_s(sim_time))
                w_col = C["order_overdue_text"] if o.is_overdue else C["text_primary"]
                w_str = f"{wait_s}s!" if o.is_overdue else f"{wait_s}s"
                self.screen.blit(self.font_small.render(w_str, True, w_col), (col_x[3], row_y + 2))

                # Col 5: Status tag
                if o.status == "COOKING":
                    st_str, st_col = f"Nấu {int(math.ceil(o.cook_remaining_s))}s", C["order_cooking"]
                elif o.status == "READY_ON_COUNTER":
                    st_str, st_col = "BẾP CHÍN [C]", C["order_ready"]
                elif o.status == "QUEUED_FOR_ROBOT":
                    st_str, st_col = "CHỜ ROBOT", C["order_queued"]
                elif o.status == "ASSIGNED":
                    st_str, st_col = f"R{o.assigned_robot_id} ĐẾN BẾP", C["order_queued"]
                else:
                    st_str, st_col = f"R{o.assigned_robot_id} GIAO", C["order_delivering"]
                if o.is_overdue:
                    st_col = C["order_overdue_text"]
                st_clip = pygame.Rect(col_x[4], row_y, dash.right - col_x[4] - 6, 20)
                self.screen.set_clip(st_clip)
                self.screen.blit(self.font_small.render(st_str, True, st_col), (col_x[4], row_y + 2))
                self.screen.set_clip(prev_clip)
                row_y += 22

        # Dashboard Footer (y=440..456) with On-Time % KPI for Stage 4!
        pygame.draw.line(self.screen, C["panel_border"], (dash.left + 4, dash.bottom - 20), (dash.right - 4, dash.bottom - 20), 1)
        more_note = f" (+{len(active_orders) - max_rows})" if len(active_orders) > max_rows else ""
        ontime_pct = (
            100.0 * (order_manager.completed_count - order_manager.late_completed_count) / order_manager.completed_count
            if order_manager.completed_count > 0
            else 100.0
        )
        ftr = (
            f"Xong: {order_manager.completed_count} | Đúng giờ: {ontime_pct:.0f}% | "
            f"Xin lỗi trễ: {order_manager.late_completed_count}{more_note}"
        )
        self.screen.blit(self.font_tiny.render(ftr, True, C["text_muted"]), (dash.x + 8, dash.bottom - 16))

        # =====================================================================
        # BOTTOM SPLIT: Compact Telemetry (Left 226px) + LiDAR Mini-Map (Right 208px)
        # =====================================================================
        t_card = pygame.Rect(x0, 464, 226, 208)
        pygame.draw.rect(self.screen, C["panel_card"], t_card, border_radius=6)
        pygame.draw.rect(self.screen, C["panel_border"], t_card, 1, border_radius=6)

        nodes = sel.navigator.current_plan.nodes_expanded if sel.navigator.current_plan else 0
        seated, walking, staff = self.env.get_customer_counts()
        queued_c = self.env.get_queued_customer_count()
        pending_door = self.env.get_pending_door_count()
        active_walk = max(0, walking - queued_c)
        explored_pct = fleet.occ_grid.get_scannable_coverage_pct()
        min_l = sel.last_scan.min_range if sel.last_scan is not None else cfg.LIDAR_MAX_RANGE
        total_near_miss = sum(a.logger.near_miss_count for a in fleet.agents)

        vel_str = (
            f"vx={sel.robot.vx_r:.2f},vy={sel.robot.vy_r:.2f},ω={sel.robot.omega:.1f}"
            if sel.robot_type == cfg.ROBOT_TYPE_OMNI
            else f"v={sel.robot.v:.2f}, ω={sel.robot.omega:.2f}"
        )
        q_str = f"{queued_c}+{pending_door}H" if pending_door > 0 else f"{queued_c}H"
        t_rows = [
            ("FPS / Map", f"{fps:.0f} | {explored_pct:.1f}%"),
            ("Robot / Mode", f"{sel.name}({sel.robot_type}) | {sel.mode}"),
            ("TT / Ưu tiên", f"{sel.state} | P{sel.get_priority()}"),
            ("Planner", f"{fleet.algorithm} ({nodes} n)"),
            ("Khách (N/Đ/H)", f"{seated}N/{active_walk}Đ/{q_str} + {staff}NV"),
            ("Vận tốc", vel_str),
            (f"Pin {sel.name}", f"{sel.robot.battery_pct:.1f}%"),
            ("LiDAR / Mượt", f"{min_l:.2f}m | Δv={sel.logger.overall_rms_dv:.2f}"),
            ("Quãng đường", f"{sel.logger.total_distance_m:.1f} m"),
            ("Giao / Suýt VC", f"{fleet.total_deliveries()} | {total_near_miss}"),
            ("Va chạm (T/R)", f"{fleet.total_collisions()} / {fleet.robot_robot_collision_count}"),
        ]
        ty = t_card.y + 6
        for label, val in t_rows:
            l_s = self.font_tiny.render(label + ":", True, C["text_muted"])
            v_col = C["text_primary"]
            if label == "Va chạm (T/R)" and fleet.total_collisions() > 0:
                v_col = C["battery_crit"]
            elif label.startswith("Pin "):
                if sel.state == "CHARGING":
                    v_col = C["charging_bolt"]
                elif sel.robot.battery_pct <= cfg.BATTERY_CRITICAL:
                    v_col = C["battery_crit"]
                elif sel.robot.battery_pct <= cfg.BATTERY_LOW_WARN:
                    v_col = C["battery_warn"]
            v_s = self.font_tiny.render(val, True, v_col)
            self.screen.blit(l_s, (t_card.x + 7, ty))
            self.screen.blit(v_s, (t_card.right - v_s.get_width() - 7, ty))
            ty += 18

        # Right: Exact 208x160 Collaborative 5-Robot LiDAR Occupancy Grid Mini-Map
        mx0 = self._mini_map_rect.x
        self.screen.blit(self.font_tiny.render("BẢN ĐỒ LIDAR CHUNG 5 ROBOT:", True, C["gold_trim"]), (mx0, 467))
        if self._cached_minimap_surf is not None:
            self.screen.blit(self._cached_minimap_surf, self._mini_map_rect.topleft)
            draw_order = [i for i in range(len(fleet.agents)) if i != fleet.selected_idx] + [fleet.selected_idx]
            for i in draw_order:
                a = fleet.agents[i]
                rx_m = self._mini_map_rect.x + int((a.robot.x / cfg.MAP_WIDTH) * self._mini_map_rect.w)
                ry_m = self._mini_map_rect.y + int(((cfg.MAP_HEIGHT - a.robot.y) / cfg.MAP_HEIGHT) * self._mini_map_rect.h)
                rad_m = 4 if i == fleet.selected_idx else 3
                ring_c = C["select_ring"] if i == fleet.selected_idx else ((128, 248, 255) if a.robot_type == cfg.ROBOT_TYPE_OMNI else C["white"])
                if a.robot_type == cfg.ROBOT_TYPE_OMNI:
                    tri_m = [(rx_m, ry_m - rad_m - 1), (rx_m - rad_m - 1, ry_m + rad_m), (rx_m + rad_m + 1, ry_m + rad_m)]
                    pygame.draw.polygon(self.screen, a.color_rgb, tri_m)
                    pygame.draw.polygon(self.screen, ring_c, tri_m, 1)
                else:
                    pygame.draw.circle(self.screen, a.color_rgb, (rx_m, ry_m), rad_m)
                    pygame.draw.circle(self.screen, ring_c, (rx_m, ry_m), rad_m, 1)
        pygame.draw.rect(self.screen, C["panel_border"], self._mini_map_rect, 2)
        legend = self.font_tiny.render("Lăn: Zoom | Kéo P: Dịch | [Z] 100% | [F11] Full", True, C["text_muted"])
        self.screen.blit(legend, (mx0, 653))
