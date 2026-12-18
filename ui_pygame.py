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
from typing import List, Optional, Tuple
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
        self.screen = pygame.display.set_mode(window_size or (cfg.WINDOW_WIDTH, cfg.WINDOW_HEIGHT))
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
    # Coordinate conversions (Right-handed meters <-> Pygame pixels)
    # ------------------------------------------------------------------
    @staticmethod
    def world_to_screen(x: float, y: float) -> Tuple[int, int]:
        px = int(round(x * cfg.PIXELS_PER_METER))
        py = int(round((cfg.MAP_HEIGHT - y) * cfg.PIXELS_PER_METER))
        return px, py

    @staticmethod
    def screen_to_world(px: int, py: int) -> Optional[Tuple[float, float]]:
        if px < 0 or px >= cfg.MAP_PIXEL_W or py < 0 or py >= cfg.MAP_PIXEL_H:
            return None
        return float(px / cfg.PIXELS_PER_METER), float(cfg.MAP_HEIGHT - (py / cfg.PIXELS_PER_METER))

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
        for btn in self.buttons:
            if btn.rect.collidepoint(pos):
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

        # 7. Enlarged Top-Down People (shoulders + head + hair)
        palette = cfg.PEDESTRIAN_PALETTE
        for p in self.env.pedestrians:
            shirt = C["staff_walker"] if p.role == "STAFF_WALKER" else palette[p.style_idx % len(palette)]
            self._draw_person(p.x, p.y, p.heading, shirt, seated=(p.state == "SEATED"), ordered=bool(p.ordered_item), is_staff=(p.role == "STAFF_WALKER"))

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
        pygame.display.flip()

    def _draw_person(
        self,
        wx: float,
        wy: float,
        heading: float,
        shirt_col: Tuple[int, int, int],
        seated: bool,
        ordered: bool,
        is_staff: bool,
    ) -> None:
        C = cfg.COLORS
        cx, cy = self.world_to_screen(wx, wy)
        sh_r = max(7, int(round(cfg.PEDESTRIAN_RADIUS * cfg.PIXELS_PER_METER)))
        hd_r = max(4, int(sh_r * 0.60))

        # Rotated elliptical shoulders
        c, s = math.cos(heading), math.sin(heading)
        pts = []
        for k in range(10):
            a = k * 2.0 * math.pi / 10.0
            lx = sh_r * 0.72 * math.cos(a)
            ly = sh_r * 1.12 * math.sin(a)
            pts.append((cx + int(lx * c - ly * s), cy - int(lx * s + ly * c)))
        pygame.draw.polygon(self.screen, shirt_col, pts)
        outline = C["order_badge"] if (seated and ordered) else (C["white"] if is_staff else C["person_outline"])
        pygame.draw.polygon(self.screen, outline, pts, 2)

        hx = cx + int(c * 2.0)
        hy = cy - int(s * 2.0)
        pygame.draw.circle(self.screen, C["person_skin"], (hx, hy), hd_r)
        pygame.draw.circle(self.screen, C["person_hair"], (hx - int(c * 1.0), hy + int(s * 1.0)), max(3, hd_r - 1))
        pygame.draw.circle(self.screen, C["person_outline"], (hx, hy), hd_r, 1)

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

        mouse_pos = pygame.mouse.get_pos()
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
    ) -> None:
        """Render crisp top-down Hoi An specialty dish icon (M1-M7) with optional hot steam wisps."""
        C = cfg.COLORS
        r = max(5, int(round(7.5 * scale)))
        # Subtle dish drop shadow for tabletop/tray clarity
        pygame.draw.circle(self.screen, C["shadow"], (cx + 1, cy + 1), r + 1)

        if code == "M1":  # Cao Lau Hoi An: earthenware bowl, golden noodles, char siu & herbs
            pygame.draw.circle(self.screen, C["dish_bowl_cream"], (cx, cy), r)
            pygame.draw.circle(self.screen, C["wood_border"], (cx, cy), r, 1)
            pygame.draw.circle(self.screen, C["dish_noodle_gold"], (cx, cy), max(3, r - 2))
            pygame.draw.circle(self.screen, C["dish_pork"], (cx - 2, cy - 1), max(2, r // 3))
            pygame.draw.circle(self.screen, C["dish_pork"], (cx + 2, cy + 1), max(2, r // 3))
            pygame.draw.circle(self.screen, C["dish_herb"], (cx + 1, cy - 2), max(1, r // 4))
        elif code == "M2":  # Mi Quang: celadon bowl, turmeric noodles, shrimp, quail egg & rice cracker
            pygame.draw.circle(self.screen, C["dish_bowl_celadon"], (cx, cy), r)
            pygame.draw.circle(self.screen, C["wood_border"], (cx, cy), r, 1)
            pygame.draw.circle(self.screen, C["dish_turmeric"], (cx, cy), max(3, r - 2))
            pygame.draw.circle(self.screen, C["dish_shrimp"], (cx - 2, cy), max(2, r // 3))
            pygame.draw.circle(self.screen, C["white"], (cx + 2, cy - 1), max(2, r // 3))
            pygame.draw.circle(self.screen, C["dish_egg_yolk"], (cx + 2, cy - 1), max(1, r // 5))
            pygame.draw.circle(self.screen, C["dish_herb"], (cx, cy + 2), max(1, r // 4))
        elif code == "M3":  # Com Ga Hoi An: white porcelain plate, saffron rice dome, chicken & mint
            pygame.draw.circle(self.screen, C["porcelain_white"], (cx, cy), r)
            pygame.draw.circle(self.screen, C["porcelain_blue"], (cx, cy), r, 1)
            pygame.draw.circle(self.screen, C["dish_turmeric"], (cx - 1, cy), max(3, r - 3))
            pygame.draw.circle(self.screen, C["dish_bowl_cream"], (cx + 1, cy - 1), max(2, r // 3))
            pygame.draw.circle(self.screen, C["dish_herb"], (cx + 2, cy + 2), max(1, r // 4))
        elif code == "M4":  # Banh Bao Banh Vac (White Rose): blue-rim plate + 4 translucent white petals
            pygame.draw.circle(self.screen, C["porcelain_white"], (cx, cy), r)
            pygame.draw.circle(self.screen, C["porcelain_blue"], (cx, cy), r, 1)
            pr = max(2, int(round(2.4 * scale)))
            off = max(2, r // 2 - 1)
            for dx, dy in ((-off, 0), (off, 0), (0, -off), (0, off)):
                pygame.draw.circle(self.screen, C["dish_bowl_cream"], (cx + dx, cy + dy), pr)
                pygame.draw.circle(self.screen, C["porcelain_blue"], (cx + dx, cy + dy), pr, 1)
            pygame.draw.circle(self.screen, C["dish_pork"], (cx, cy), max(1, pr - 1))
        elif code == "M5":  # Bo Bit Tet Thuong Hang: sizzling cast-iron skillet, steak & sunny-side egg
            sk = pygame.Rect(cx - r - 1, cy - r + 1, (r + 1) * 2, max(8, (r - 1) * 2))
            pygame.draw.ellipse(self.screen, C["dish_skillet"], sk)
            pygame.draw.ellipse(self.screen, C["wood_border"], sk, 1)
            st = pygame.Rect(cx - r + 1, cy - r // 2, max(5, r), max(5, r - 1))
            pygame.draw.ellipse(self.screen, C["dish_steak"], st)
            pygame.draw.line(self.screen, C["dish_grill"], (st.left + 2, st.top + 2), (st.right - 2, st.bottom - 2), 1)
            pygame.draw.circle(self.screen, C["white"], (cx + r // 2 - 1, cy), max(2, r // 3 + 1))
            pygame.draw.circle(self.screen, C["dish_egg_yolk"], (cx + r // 2 - 1, cy), max(1, r // 4))
        elif code == "M6":  # Tra Mot Thao Moc: jade coaster + golden herbal tea + lotus petal + lime
            cr = max(4, r - 1)
            pygame.draw.circle(self.screen, C["teapot_jade"], (cx, cy), cr)
            pygame.draw.circle(self.screen, C["dish_tea_amber"], (cx, cy), max(3, cr - 2))
            pygame.draw.circle(self.screen, C["dish_lotus_pink"], (cx - 1, cy - 1), max(2, cr // 3))
            pygame.draw.circle(self.screen, C["dish_lime"], (cx + 2, cy + 1), max(1, cr // 3))
        else:  # M7 Mam Tiec Hoi An VIP: ornate golden imperial banquet platter + 4 side bowls
            vr = max(6, int(round(r * 1.22)))
            pygame.draw.circle(self.screen, C["dish_vip_gold"], (cx, cy), vr)
            pygame.draw.circle(self.screen, C["dish_vip_crimson"], (cx, cy), max(4, vr - 2))
            pygame.draw.circle(self.screen, C["dish_vip_gold"], (cx, cy), vr, 1)
            pygame.draw.circle(self.screen, C["dish_noodle_gold"], (cx, cy), max(2, vr // 3))
            off = max(3, vr // 2)
            for dx, dy, col in (
                (-off, 0, C["porcelain_white"]),
                (off, 0, C["dish_bowl_celadon"]),
                (0, -off, C["dish_turmeric"]),
                (0, off, C["dish_herb"]),
            ):
                pygame.draw.circle(self.screen, col, (cx + dx, cy + dy), max(2, vr // 4))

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
            self.screen.blit(s_surf, (cx - int(r * 1.5), cy - int(r * 1.8)))

    def _draw_fleet_robot(self, agent: RobotAgent, is_selected: bool, sim_time: float = 0.0) -> None:
        C = cfg.COLORS
        robot = agent.robot
        cx, cy = self.world_to_screen(robot.x, robot.y)
        r = max(10, int(round(robot.radius * cfg.PIXELS_PER_METER)))

        # Selection ring or low-battery warning halo
        if is_selected:
            pygame.draw.circle(self.screen, C["select_ring"], (cx, cy), r + 5, 3)
        if robot.battery_pct <= cfg.BATTERY_LOW_WARN and agent.state != "CHARGING":
            halo_col = C["battery_crit"] if robot.battery_pct <= cfg.BATTERY_CRITICAL else C["battery_warn"]
            pygame.draw.circle(self.screen, halo_col, (cx, cy), r + 8, 2)

        # Differential wheels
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

        # Chassis body in robot's unique color
        pygame.draw.circle(self.screen, C["robot_bumper"], (cx, cy), r)
        pygame.draw.circle(self.screen, agent.color_rgb, (cx, cy), r - 2)
        pygame.draw.circle(self.screen, C["robot_tray"], (cx, cy), max(5, r - 4))

        # Heading nose indicator (drawn from rim outward so tray & ID stay crystal clear!)
        nx0 = cx + int(round((r - 3) * c))
        ny0 = cy - int(round((r - 3) * s))
        hx, hy = self.world_to_screen(robot.x + cfg.ROBOT_HEADING_ARROW_M * c, robot.y + cfg.ROBOT_HEADING_ARROW_M * s)
        pygame.draw.line(self.screen, C["robot_heading"], (nx0, ny0), (hx, hy), 2)
        pygame.draw.circle(self.screen, C["robot_heading"], (hx, hy), 3)

        if robot.carrying_food:
            # Render actual carried Vietnamese dish visibly on top of the robot's serving tray!
            dish_code = agent.carrying_dish_code or "M1"
            self._draw_dish_icon(cx, cy - 1, dish_code, scale=1.08, sim_time=sim_time, show_steam=True)
            # Crisp mini Robot ID badge anchored neatly at lower rim so dish & ID are both clear!
            id_surf = self.font_tiny.render(agent.name, True, C["white"])
            id_rect = id_surf.get_rect(center=(cx, cy + r - 1)).inflate(6, 1)
            pygame.draw.rect(self.screen, C["bg_panel"], id_rect, border_radius=3)
            pygame.draw.rect(self.screen, C["gold_trim"], id_rect, 1, border_radius=3)
            self.screen.blit(id_surf, id_surf.get_rect(center=id_rect.center))
        else:
            # Crisp high-contrast Robot ID centered on empty tray
            id_surf = self.font_tiny.render(agent.name, True, C["bg_panel"])
            self.screen.blit(id_surf, id_surf.get_rect(center=(cx, cy)))

        # Floating mini battery bar cleanly above selection ring (r+5) & low-battery halo (r+8)
        bar_w, bar_h = 28, 4
        bx, by = cx - bar_w // 2, cy - r - 15
        pygame.draw.rect(self.screen, C["battery_bg"], (bx - 1, by - 1, bar_w + 2, bar_h + 2), border_radius=2)
        ratio = max(0.0, min(1.0, robot.battery_pct / cfg.BATTERY_MAX))
        bcol = (
            C["charging_bolt"] if agent.state == "CHARGING"
            else (
                C["battery_ok"] if robot.battery_pct > cfg.BATTERY_LOW_WARN
                else (C["battery_warn"] if robot.battery_pct > cfg.BATTERY_CRITICAL else C["battery_crit"])
            )
        )
        pygame.draw.rect(self.screen, bcol, (bx, by, int(bar_w * ratio), bar_h), border_radius=2)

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

        # 5. Enlarged Top-Down People (seated customers + walking staff)
        palette = cfg.PEDESTRIAN_PALETTE
        for p in self.env.pedestrians:
            shirt = C["staff_walker"] if p.role == "STAFF_WALKER" else palette[p.style_idx % len(palette)]
            self._draw_person(p.x, p.y, p.heading, shirt, seated=(p.state == "SEATED"), ordered=bool(p.ordered_item), is_staff=(p.role == "STAFF_WALKER"))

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
        pygame.display.flip()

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

        mouse_pos = pygame.mouse.get_pos()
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
        explored_pct = fleet.occ_grid.get_explored_ratio() * 100.0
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
                pygame.draw.circle(self.screen, a.color_rgb, (rx_m, ry_m), rad_m)
                ring_c = C["select_ring"] if i == fleet.selected_idx else C["white"]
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
        self.buttons = self._build_stage3_buttons()

    @property
    def selected_menu_item(self) -> cfg.MenuItem:
        return cfg.RESTAURANT_MENU[self.selected_menu_idx % len(cfg.RESTAURANT_MENU)]

    def hit_test_chef_button(self, pos: Tuple[int, int]) -> bool:
        return self.chef_button_rect.collidepoint(pos)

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

        # Row 2 (y=70..94): Planner | Mode | Chef Release | Auto-Chef | Auto-Simulation (flush 442 px)
        r2_specs = [
            ("toggle_planner", "[G] A*", 68, cfg.COLORS["btn_astar_bg"]),
            ("toggle_mode", "[Tab] AUTO", 80, cfg.COLORS["btn_active"]),
            ("chef_release", "[C] Ra Món (0)", 98, cfg.COLORS["chef_btn_idle"]),
            ("toggle_autochef", "[F] AutoBếp", 92, cfg.COLORS["btn_bg"]),
            ("toggle_autosim", "[U] AutoSim", 92, cfg.COLORS["btn_bg"]),
        ]
        cx = x0
        for idx, (key, lbl, w, col) in enumerate(r2_specs):
            bw_i = (x0 + bw - cx) if idx == len(r2_specs) - 1 else w
            btns.append(UIButton(key, lbl, pygame.Rect(cx, 70, bw_i, 24), col))
            cx += bw_i + 3

        # Row 3 (y=98..122): Add Group, Add Solo, Remove, Battery, Dock, Path, LiDAR, Map, Reset (9 crisp pills, flush 442 px)
        r3_specs = [
            ("add_customer", "[+]Nhóm", 54, cfg.COLORS["btn_green"]),
            ("add_solo", "[+]1Kh", 46, cfg.COLORS["btn_green"]),
            ("rem_customer", "[-]Bớt", 42, cfg.COLORS["btn_red"]),
            ("test_low_batt", "Pin18", 42, cfg.COLORS["btn_amber"]),
            ("go_charge", "Sạc S1", 48, cfg.COLORS["btn_bg"]),
            ("toggle_path", "[V] QĐ", 48, cfg.COLORS["btn_bg"]),
            ("toggle_lidar", "[L] Tia", 48, cfg.COLORS["btn_bg"]),
            ("toggle_map", "[M] Map", 52, cfg.COLORS["btn_bg"]),
            ("reset", "[R] Rst", 46, cfg.COLORS["btn_bg"]),
        ]
        cx = x0
        for idx, (key, lbl, w, col) in enumerate(r3_specs):
            bw_i = (x0 + bw - cx) if idx == len(r3_specs) - 1 else w
            btns.append(UIButton(key, lbl, pygame.Rect(cx, 98, bw_i, 24), col))
            cx += bw_i + 2

        # Row 4 (y=126..148): 7-Dish Hoi An Quick Menu Selector (M1..M7) + [T] Test Late SLA
        cx = x0
        for m_idx, item in enumerate(cfg.RESTAURANT_MENU):
            mw = 46
            btns.append(UIButton(f"menu_{m_idx}", item.code, pygame.Rect(cx, 126, mw, 22), cfg.COLORS["btn_bg"]))
            cx += mw + 3
        btns.append(UIButton("test_overdue", "[T] Test Trễ", pygame.Rect(cx + 1, 126, x0 + bw - (cx + 1), 22), cfg.COLORS["btn_red"]))
        return btns

    def _draw_kitchen_chef_and_counter_dishes(self, order_manager: OrderManager, sim_time: float) -> None:
        """Animated Chef cooking at stove/oven with flames & steam + plated dishes on QUẦY RA MÓN."""
        C = cfg.COLORS
        cooking = order_manager.get_cooking_orders()
        counter_orders = order_manager.get_counter_display_orders()
        is_cooking = len(cooking) > 0

        # 1. Active stove flames, sizzling wok/pots, steam puffs & pulsing brick oven glow
        if is_cooking:
            active_burners = min(len(cfg.KITCHEN_BURNER_CENTERS), max(1, len(cooking)))
            for b_i in range(active_burners):
                bx, by = cfg.KITCHEN_BURNER_CENTERS[b_i]
                bsx, bsy = self.world_to_screen(bx, by)
                flicker = 1.0 + 0.18 * math.sin(sim_time * 16.0 + b_i * 2.1)
                pygame.draw.circle(self.screen, C["flame_outer"], (bsx, bsy), int(round(10 * flicker)))
                pygame.draw.circle(self.screen, C["flame_inner"], (bsx, bsy), int(round(6 * flicker)))
                # Sizzling wok / pot over active burner
                pygame.draw.circle(self.screen, C["dish_skillet"], (bsx, bsy), 7)
                pygame.draw.circle(self.screen, C["dish_noodle_gold"], (bsx, bsy), 4)
                # Rising translucent steam puffs
                st_surf = pygame.Surface((28, 30), pygame.SRCALPHA)
                for s_k in range(2):
                    ph = (sim_time * 1.9 + b_i * 0.4 + s_k * 0.5) % 1.0
                    px_s = int(14 + math.sin(sim_time * 4.5 + s_k * 2.0) * 4.0)
                    py_s = int(24 - ph * 20.0)
                    al = int(170 * (1.0 - ph))
                    if al > 12:
                        pygame.draw.circle(st_surf, (*C["steam_puff"], al), (px_s, py_s), max(2, int(2.5 + ph * 3.0)))
                self.screen.blit(st_surf, (bsx - 14, bsy - 26))

            # Pulsing hearth glow on wood-fired brick oven
            ox, oy = self.world_to_screen(*cfg.KITCHEN_OVEN_CENTER)
            glow_r = int(round(11 + 2.5 * math.sin(sim_time * 9.0)))
            g_surf = pygame.Surface((glow_r * 2 + 4, glow_r * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(g_surf, (*C["flame_outer"], 95), (glow_r + 2, glow_r + 2), glow_r)
            pygame.draw.circle(g_surf, (*C["flame_inner"], 140), (glow_r + 2, glow_r + 2), max(4, glow_r - 5))
            self.screen.blit(g_surf, (ox - glow_r - 2, oy - glow_r - 2))

        # 2. Animated Top-Down Chef figure inside NHÀ BẾP & CHẾ BIẾN
        if is_cooking:
            # Patrol briskly along the stove & oven tending woks
            chef_x = 16.05 + 1.15 * math.sin(sim_time * 1.35)
            chef_y = 17.88 + 0.10 * math.cos(sim_time * 4.2)
            chef_ang = math.pi / 2.0 + 0.22 * math.sin(sim_time * 7.5)
        elif counter_orders:
            # Step down behind QUẦY RA MÓN presenting cooked dishes for Chef [C] release!
            chef_x = 17.65 + 0.28 * math.sin(sim_time * 1.6)
            chef_y = 16.45
            chef_ang = -math.pi / 2.0 + 0.15 * math.sin(sim_time * 3.0)
        else:
            # Calm prep near cutting boards
            chef_x = 13.35 + 0.12 * math.sin(sim_time * 0.9)
            chef_y = 17.85
            chef_ang = math.pi / 2.0

        csx, csy = self.world_to_screen(chef_x, chef_y)
        ca, sa = math.cos(chef_ang), math.sin(chef_ang)
        # Drop shadow
        self._shadow_circle(self.screen, (csx, csy), 10, offset=(2, 2), alpha=45)
        # Animated stirring arm & ladle/spatula
        stir = 0.28 * math.sin(sim_time * 11.0) if is_cooking else 0.05 * math.sin(sim_time * 2.5)
        arm_ang = chef_ang + 0.45 + stir
        ax = csx + int(round(12 * math.cos(arm_ang)))
        ay = csy - int(round(12 * math.sin(arm_ang)))
        pygame.draw.line(self.screen, C["chef_coat"], (csx, csy), (ax, ay), 4)
        pygame.draw.line(self.screen, C["chef_outline"], (csx, csy), (ax, ay), 1)
        if is_cooking:
            # Wooden spatula / ladle tip moving over stove
            tx = csx + int(round(17 * math.cos(arm_ang)))
            ty = csy - int(round(17 * math.sin(arm_ang)))
            pygame.draw.line(self.screen, C["wood_dark"], (ax, ay), (tx, ty), 2)
        # White chef coat shoulders (oriented ellipse)
        sh_surf = pygame.Surface((26, 26), pygame.SRCALPHA)
        pygame.draw.ellipse(sh_surf, C["chef_coat"], (4, 6, 18, 14))
        pygame.draw.ellipse(sh_surf, C["chef_outline"], (4, 6, 18, 14), 1)
        rot_sh = pygame.transform.rotate(sh_surf, math.degrees(chef_ang) - 90.0)
        self.screen.blit(rot_sh, rot_sh.get_rect(center=(csx, csy)))
        # Red chef neckerchief accent
        nx_c = csx + int(round(4 * ca))
        ny_c = csy - int(round(4 * sa))
        pygame.draw.circle(self.screen, C["chef_scarf"], (nx_c, ny_c), 4)
        # Puffed white Chef Toque hat (signature pleated circles)
        hx_c = csx + int(round(1 * ca))
        hy_c = csy - int(round(1 * sa))
        pygame.draw.circle(self.screen, C["chef_hat"], (hx_c, hy_c), 7)
        pygame.draw.circle(self.screen, C["chef_outline"], (hx_c, hy_c), 7, 1)
        for p_ang in (0.0, 1.57, 3.14, 4.71):
            pygame.draw.circle(
                self.screen, C["chef_hat"],
                (hx_c + int(round(3.5 * math.cos(p_ang))), hy_c + int(round(3.5 * math.sin(p_ang)))), 3,
            )
        pygame.draw.circle(self.screen, C["chef_outline"], (hx_c, hy_c), 7, 1)

        if is_cooking:
            dots = "." * (int(sim_time * 3.0) % 3 + 1)
            ctag = self.font_tiny.render(f"Đầu bếp nấu ({len(cooking)}){dots}", True, C["white"])
            cbg = ctag.get_rect(midtop=(csx, csy + 12)).inflate(8, 2)
            pygame.draw.rect(self.screen, C["btn_dijkstra_bg"], cbg, border_radius=4)
            pygame.draw.rect(self.screen, C["gold_trim"], cbg, 1, border_radius=4)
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
            st = order_manager.get_table_order_status(tbl.label)
            if st is None:
                continue
            col = status_color[st]
            cx, cy = tbl.center
            if tbl.shape in ("round", "umbrella"):
                sc = self.world_to_screen(cx, cy)
                base_rad = int(round(tbl.radius * cfg.PIXELS_PER_METER))
                rad = (int(base_rad * 1.24) if tbl.shape == "umbrella" else base_rad) + 3
                pygame.draw.circle(self.screen, col, sc, rad, 3)
            else:
                tw, th = tbl.size
                tr = self.world_rect_to_pygame(cx - tw / 2.0, cy - th / 2.0, tw, th).inflate(6, 6)
                pygame.draw.rect(self.screen, col, tr, 3, border_radius=7)

    def _draw_chef_counter_button(self, order_manager: OrderManager) -> None:
        C = cfg.COLORS
        ready_cnt = len(order_manager.get_ready_on_counter_orders())
        r = self.chef_button_rect
        mouse_pos = pygame.mouse.get_pos()
        hovered = r.collidepoint(mouse_pos)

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

    def render_stage3(
        self,
        fleet: FleetManager,
        order_manager: OrderManager,
        auto_chef: bool,
        sim_time: float,
        fps: float,
        auto_sim: bool = False,
    ) -> None:
        self._map_render_frame += 1
        if self._cached_minimap_surf is None or (self._map_render_frame % 3 == 0):
            self._refresh_occ_grid_surfaces(fleet.occ_grid)

        C = cfg.COLORS
        sel = fleet.selected_agent

        # 1. Pre-baked Hoi An architectural floorplan + optional LiDAR map overlay
        self.screen.blit(self._static_surface, (0, 0))
        if self.show_lidar_map_overlay and self._cached_overlay_surf is not None:
            self.screen.blit(self._cached_overlay_surf, (0, 0))

        # 2. Live Table Order Status rings, Served Dishes on Tables, Animated Kitchen Chef & Pass Counter Chef Button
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

        # 5. Entrance Security Guard ("BẢO VỆ") & 3-Lane Velvet Queue + People (with cohesive group indicators!)
        self._draw_entrance_security_guard(sim_time)
        palette = cfg.PEDESTRIAN_PALETTE
        for p in self.env.pedestrians:
            shirt = C["staff_walker"] if p.role == "STAFF_WALKER" else palette[p.style_idx % len(palette)]
            # Subtle cohesive ring under dining parties (size >= 2) while queuing & walking together!
            if p.role == "CUSTOMER" and p.group_size >= 2 and p.state == "ENTERING":
                px_s, py_s = self.world_to_screen(p.x, p.y)
                pygame.draw.circle(self.screen, shirt, (px_s, py_s), 11, 2)
            self._draw_person(p.x, p.y, p.heading, shirt, seated=(p.state == "SEATED"), ordered=bool(p.ordered_item), is_staff=(p.role == "STAFF_WALKER"))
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

        # 9. Complete Stage 3 Right Dashboard (466 x 680 px)
        self._draw_stage3_side_panel(fleet, order_manager, auto_chef, sim_time, fps, auto_sim=auto_sim)
        pygame.display.flip()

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
        title = self.font_title.render("NHÀ HÀNG PHỐ CỔ HỘI AN — GĐ3", True, C["gold_trim"])
        self.screen.blit(title, (x0, 5))
        sub = self.font_small.render("5 Robot | Bếp & Quầy Ra Món | Hàng Đợi VIP & SLA >45s", True, C["text_muted"])
        self.screen.blit(sub, (x0, 23))

        ready_cnt = len(order_manager.get_ready_on_counter_orders())
        mouse_pos = pygame.mouse.get_pos()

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
                btn.label = f"[G] {fleet.algorithm}"
                btn.color = C["btn_astar_bg"] if fleet.algorithm == "A*" else C["btn_dijkstra_bg"]
            elif btn.key == "toggle_mode":
                btn.label = f"[Tab] {sel.mode}"
                btn.color = C["manual_badge"] if sel.mode == "MANUAL" else C["btn_active"]
            elif btn.key == "chef_release":
                btn.label = f"[C] Ra Món ({ready_cnt})"
                btn.color = C["chef_btn_ready"] if ready_cnt > 0 else C["chef_btn_idle"]
                if ready_cnt > 0:
                    border_col = C["chef_btn_border"]
                    border_w = 2
            elif btn.key == "toggle_autochef":
                btn.label = f"[F] AutoBếp:{'ON' if auto_chef else 'OFF'}"
                btn.color = C["btn_green"] if auto_chef else C["btn_bg"]
            elif btn.key == "toggle_autosim":
                btn.label = f"[U] AutoSim:{'ON' if auto_sim else 'OFF'}"
                btn.color = C["btn_green"] if auto_sim else C["btn_bg"]
                if auto_sim:
                    border_col = C["chef_btn_border"]
                    border_w = 2
            elif btn.key == "add_customer":
                can_add, _ = self.env.can_user_spawn_group(is_solo=False)
                if can_add:
                    btn.label = "[+]Nhóm"
                    btn.color = C["btn_green"]
                elif self.env.user_spawn_cooldown_s > 0.05:
                    btn.label = f"Chờ {self.env.user_spawn_cooldown_s:.0f}s"
                    btn.color = C["btn_bg"]
                else:
                    btn.label = "Kín"
                    btn.color = C["btn_bg"]
            elif btn.key == "add_solo":
                can_solo, _ = self.env.can_user_spawn_group(is_solo=True)
                if can_solo:
                    btn.label = "[+]1Kh"
                    btn.color = C["btn_green"]
                elif self.env.user_spawn_cooldown_s > 0.05:
                    btn.label = f"{self.env.user_spawn_cooldown_s:.1f}s"
                    btn.color = C["btn_bg"]
                else:
                    btn.label = "Kín"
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
            elif btn.key.startswith("menu_"):
                m_idx = int(btn.key.split("_")[1])
                btn.color = C["menu_selected"] if m_idx == self.selected_menu_idx else C["btn_bg"]
                if m_idx == self.selected_menu_idx:
                    border_col = C["gold_trim"]
                    border_w = 2

            col = C["btn_hover"] if btn.rect.collidepoint(mouse_pos) else btn.color
            pygame.draw.rect(self.screen, col, btn.rect, border_radius=5)
            pygame.draw.rect(self.screen, border_col, btn.rect, border_w, border_radius=5)
            use_tiny = btn.key.startswith("menu_") or btn.rect.y in (70, 98)
            fnt = self.font_tiny if use_tiny else self.font_small
            t = fnt.render(btn.label, True, C["white"])
            self.screen.blit(t, t.get_rect(center=btn.rect.center))

        # Selected Menu Dish Caption (y=151..167)
        cur_item = self.selected_menu_item
        menu_caption = (
            f"Click bàn gọi món: [{cur_item.code}] {cur_item.name} "
            f"(Nấu {cur_item.cook_time_s:.0f}s | {format_vnd(cur_item.price_vnd)})"
        )
        self.screen.blit(self.font_small.render(menu_caption, True, C["gold_trim"]), (x0, 151))

        # Status / Event Strip (y=170..192)
        status_rect = pygame.Rect(x0, 170, bw, 22)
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
            elif "giao xong" in display_msg or "sạc xong" in display_msg:
                s_col = C["battery_ok"]
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(status_rect.inflate(-8, 0))
        self.screen.blit(self.font_small.render(display_msg, True, s_col), (status_rect.x + 8, status_rect.y + 3))
        self.screen.set_clip(prev_clip)

        # =====================================================================
        # LIVE ORDER QUEUE & TABLE DASHBOARD (y=197..459, 442 x 262 px)
        # =====================================================================
        dash = pygame.Rect(x0, 197, bw, 262)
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

        # Dashboard Footer (y=441..457)
        pygame.draw.line(self.screen, C["panel_border"], (dash.left + 4, dash.bottom - 20), (dash.right - 4, dash.bottom - 20), 1)
        more_note = f" (+{len(active_orders) - max_rows} đơn nữa)" if len(active_orders) > max_rows else ""
        ftr = f"Xong: {order_manager.completed_count} đơn | Xin lỗi trễ: {order_manager.late_completed_count}{more_note}"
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
        active_walk = max(0, walking - queued_c)
        explored_pct = fleet.occ_grid.get_explored_ratio() * 100.0
        min_l = sel.last_scan.min_range if sel.last_scan is not None else cfg.LIDAR_MAX_RANGE

        t_rows = [
            ("FPS / Map", f"{fps:.0f} | {explored_pct:.1f}%"),
            ("Robot / Mode", f"{sel.name}({sel.home_dock_label}) | {sel.mode}"),
            ("TT / Ưu tiên", f"{sel.state} | P{sel.get_priority()}"),
            ("Planner", f"{fleet.algorithm} ({nodes} n)"),
            ("Khách (N/Đ/H)", f"{seated}N/{active_walk}Đ/{queued_c}H + {staff}NV"),
            ("Pose", f"({sel.robot.x:.1f},{sel.robot.y:.1f},{math.degrees(sel.robot.theta):.0f}°)"),
            ("Vận tốc", f"v={sel.robot.v:.2f}, ω={sel.robot.omega:.2f}"),
            (f"Pin {sel.name}", f"{sel.robot.battery_pct:.1f}%"),
            ("LiDAR Min", f"{min_l:.2f} m"),
            ("Giao / Replan", f"{fleet.total_deliveries()} | {fleet.total_replans()}"),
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
                pygame.draw.circle(self.screen, a.color_rgb, (rx_m, ry_m), rad_m)
                ring_c = C["select_ring"] if i == fleet.selected_idx else C["white"]
                pygame.draw.circle(self.screen, ring_c, (rx_m, ry_m), rad_m, 1)
        pygame.draw.rect(self.screen, C["panel_border"], self._mini_map_rect, 2)
        legend = self.font_tiny.render("Click Robot: hiện quỹ đạo | [C]: Ra món", True, C["text_muted"])
        self.screen.blit(legend, (mx0, 653))
