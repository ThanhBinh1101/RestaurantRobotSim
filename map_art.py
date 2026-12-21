"""
map_art.py — Vẽ bản đồ nhà hàng phong cách phố cổ Hội An (bản đồ gốc của dự án).

  - bake(surface): vẽ sẵn MỘT LẦN toàn bộ mặt bằng (sàn gỗ, phòng VIP, bếp, quầy bar,
    5 trạm sạc S1–S5, WC, sảnh, sân vườn, bàn ghế, cây hoa giấy, đèn lồng, biển hiệu, 5 lối ra).
  - Các hình động vẽ mỗi khung hình: người, đầu bếp nấu ăn, món trên quầy ra món,
    bảo vệ và dây xếp hàng ở cửa vào.

Màu sắc & trang trí lấy từ map_style.py; hình học (tường, bàn, ghế) lấy từ environment/config.
"""

import math
from typing import Optional, Tuple

import numpy as np
import pygame

import config as _config
import map_style as _style


class _Cfg:
    """Tra cứu hằng số: ưu tiên map_style (trang trí), sau đó config (hình học)."""

    def __getattr__(self, name):
        if hasattr(_style, name):
            return getattr(_style, name)
        return getattr(_config, name)


cfg = _Cfg()


class HoiAnMapArt:
    """Bộ vẽ bản đồ Hội An. `screen` là bề mặt vẽ các hình động (gán bởi giao diện)."""

    def __init__(self, env, screen: pygame.Surface) -> None:
        self.env = env
        self.screen = screen
        self.font_small = pygame.font.SysFont("segoeui", 11)
        self.font_tiny = pygame.font.SysFont("segoeui", 9, bold=True)
        self.font_zone = pygame.font.SysFont("segoeui", 12, bold=True)
        self.font_table = pygame.font.SysFont("segoeui", 11, bold=True)

    def bake(self, surface: pygame.Surface) -> None:
        self._static_surface = surface
        self._bake_static_map()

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


    # ------------------------------------------------------------------
    # Hình động: người, đầu bếp, món trên quầy, bảo vệ & hàng chờ
    # ------------------------------------------------------------------
    def draw_people(self, pedestrians) -> None:
        pal = cfg.PEDESTRIAN_PALETTE
        for p in pedestrians:
            col = cfg.COLORS["staff_walker"] if p.role == "STAFF" else pal[p.style_idx % len(pal)]
            self._draw_person(p.x, p.y, p.heading, col, p.state == "SEATED", p.called_robot, p.role == "STAFF")

    def draw_kitchen(self, sim_time: float, n_cooking: int, n_ready: int) -> None:
        """Đầu bếp nấu ở bếp lò (lửa, khói, chảo) khi có bàn gọi món; món xong đặt trên QUẦY RA MÓN."""
        C = cfg.COLORS
        is_cooking = n_cooking > 0
        if is_cooking:
            active = min(len(cfg.KITCHEN_BURNER_CENTERS), max(1, n_cooking))
            for b_i in range(active):
                bsx, bsy = self.world_to_screen(*cfg.KITCHEN_BURNER_CENTERS[b_i])
                flicker = 1.0 + 0.18 * math.sin(sim_time * 16.0 + b_i * 2.1)
                pygame.draw.circle(self.screen, C["flame_outer"], (bsx, bsy), int(round(10 * flicker)))
                pygame.draw.circle(self.screen, C["flame_inner"], (bsx, bsy), int(round(6 * flicker)))
                pygame.draw.circle(self.screen, C["dish_skillet"], (bsx, bsy), 7)
                pygame.draw.circle(self.screen, C["dish_noodle_gold"], (bsx, bsy), 4)
                st = pygame.Surface((28, 30), pygame.SRCALPHA)
                for k in range(2):
                    ph = (sim_time * 1.9 + b_i * 0.4 + k * 0.5) % 1.0
                    px_s = int(14 + math.sin(sim_time * 4.5 + k * 2.0) * 4.0)
                    al = int(170 * (1.0 - ph))
                    if al > 12:
                        pygame.draw.circle(st, (*C["steam_puff"], al), (px_s, int(24 - ph * 20.0)), max(2, int(2.5 + ph * 3.0)))
                self.screen.blit(st, (bsx - 14, bsy - 26))
            ox, oy = self.world_to_screen(*cfg.KITCHEN_OVEN_CENTER)
            glow_r = int(round(11 + 2.5 * math.sin(sim_time * 9.0)))
            g = pygame.Surface((glow_r * 2 + 4, glow_r * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(g, (*C["flame_outer"], 95), (glow_r + 2, glow_r + 2), glow_r)
            pygame.draw.circle(g, (*C["flame_inner"], 140), (glow_r + 2, glow_r + 2), max(4, glow_r - 5))
            self.screen.blit(g, (ox - glow_r - 2, oy - glow_r - 2))

        # Đầu bếp chính: đảo chảo ở bếp lò / bày món ra quầy / sơ chế ở thớt
        if is_cooking:
            chef = (16.05 + 1.15 * math.sin(sim_time * 1.35), 17.88 + 0.10 * math.cos(sim_time * 4.2),
                    math.pi / 2.0 + 0.22 * math.sin(sim_time * 7.5))
        elif n_ready > 0:
            chef = (17.65 + 0.28 * math.sin(sim_time * 1.6), 16.45, -math.pi / 2.0 + 0.15 * math.sin(sim_time * 3.0))
        else:
            chef = (13.35 + 0.12 * math.sin(sim_time * 0.9), 17.85, math.pi / 2.0)
        self._draw_chef(chef[0], chef[1], chef[2], sim_time, is_cooking)
        # Phụ bếp: rửa rau ở bồn rửa
        self._draw_chef(23.60 + 0.55 * math.sin(sim_time * 0.7), 17.95,
                        math.pi / 2.0 + 0.10 * math.sin(sim_time * 5.0), sim_time + 1.3, False)

        if is_cooking:
            dots = "." * (int(sim_time * 3.0) % 3 + 1)
            csx, csy = self.world_to_screen(chef[0], chef[1])
            tag = self.font_tiny.render(f"Đầu bếp nấu ({n_cooking}){dots}", True, C["white"])
            bg = tag.get_rect(midbottom=(csx, csy - 14)).inflate(8, 2)
            pygame.draw.rect(self.screen, C["btn_dijkstra_bg"], bg, border_radius=4)
            pygame.draw.rect(self.screen, C["gold_trim"], bg, 1, border_radius=4)
            self.screen.blit(tag, tag.get_rect(center=bg.center))

        if n_ready > 0:
            shown = min(n_ready, 4)
            x0 = 17.68 - 0.56 * (shown - 1) / 2.0
            codes = ("M1", "M2", "M3", "M5")
            for i in range(shown):
                dsx, dsy = self.world_to_screen(x0 + i * 0.56, 15.92)
                self._draw_dish_icon(dsx, dsy, codes[i % len(codes)], scale=0.98, sim_time=sim_time, show_steam=True)

    def _draw_chef(self, wx: float, wy: float, ang: float, sim_time: float, cooking: bool) -> None:
        """Đầu bếp nhìn từ trên xuống: áo trắng, tạp dề, khăn đỏ, mũ nấm; tay đảo chảo khi nấu."""
        C = cfg.COLORS
        csx, csy = self.world_to_screen(wx, wy)
        ca, sa = math.cos(ang), math.sin(ang)
        px, py = -sa, -ca                    # Trục vai (vuông góc hướng nhìn, toạ độ màn hình)
        self._shadow_circle(self.screen, (csx, csy), 13, offset=(2, 2), alpha=50)
        stir = 0.30 * math.sin(sim_time * 11.0) if cooking else 0.06 * math.sin(sim_time * 2.5)
        for side, phase in ((1, 0.0), (-1, math.pi)):
            sx_, sy_ = csx + int(round(9 * px * side)), csy + int(round(9 * py * side))
            reach = 11 + (3 * math.sin(sim_time * 11.0 + phase) if cooking else 0)
            arm = ang + side * (0.35 + (stir if side == 1 else 0.0))
            hx_, hy_ = sx_ + int(round(reach * math.cos(arm))), sy_ - int(round(reach * math.sin(arm)))
            pygame.draw.line(self.screen, C["chef_coat"], (sx_, sy_), (hx_, hy_), 6)
            pygame.draw.line(self.screen, C["chef_outline"], (sx_, sy_), (hx_, hy_), 1)
            pygame.draw.circle(self.screen, C["person_skin"], (hx_, hy_), 3)
            if cooking and side == 1:
                # Chảo + muỗng
                pan = (hx_ + int(round(6 * ca)), hy_ - int(round(6 * sa)))
                pygame.draw.circle(self.screen, C["dish_skillet"], pan, 6)
                pygame.draw.circle(self.screen, C["dish_noodle_gold"], pan, 3)
        body = pygame.Surface((34, 34), pygame.SRCALPHA)
        pygame.draw.ellipse(body, C["chef_coat"], (4, 9, 26, 17))
        pygame.draw.ellipse(body, C["chef_outline"], (4, 9, 26, 17), 1)
        pygame.draw.rect(body, C["wood_dark"], (12, 22, 10, 4), border_radius=2)       # Dây tạp dề
        rot = pygame.transform.rotate(body, math.degrees(ang) - 90.0)
        self.screen.blit(rot, rot.get_rect(center=(csx, csy)))
        pygame.draw.circle(self.screen, C["chef_scarf"], (csx + int(round(6 * ca)), csy - int(round(6 * sa))), 4)
        hx, hy = csx + int(round(ca)), csy - int(round(sa))
        pygame.draw.circle(self.screen, C["chef_hat"], (hx, hy), 9)
        for p_ang in (0.4, 2.0, 3.6, 5.2):
            pygame.draw.circle(self.screen, C["chef_hat"],
                               (hx + int(round(5 * math.cos(p_ang))), hy + int(round(5 * math.sin(p_ang)))), 4)
        pygame.draw.circle(self.screen, C["chef_outline"], (hx, hy), 9, 1)
        pygame.draw.circle(self.screen, C["chef_outline"], (hx, hy), 4, 1)

    def draw_entrance_queue(self, sim_time: float) -> None:
        """Dây nhung đỏ 3 làn xếp hàng, cổng do bảo vệ mở/đóng và bảo vệ đứng ở cổng."""
        C = cfg.COLORS
        env = self.env
        w2s = self.world_to_screen
        p_left, p_pivot, p_right = w2s(*cfg.GUARD_ROPE_START), w2s(*cfg.GUARD_ROPE_GATE_PIVOT), w2s(*cfg.GUARD_ROPE_END)
        d1_top, d1_bot = w2s(cfg.GUARD_DIVIDER_1_X, 3.48), w2s(cfg.GUARD_DIVIDER_1_X, 1.66)
        d2_top, d2_bot = w2s(cfg.GUARD_DIVIDER_2_X, 2.66), w2s(cfg.GUARD_DIVIDER_2_X, 1.00)
        ex_top, ex_bot = w2s(cfg.GUARD_EXIT_DIVIDER_X, 3.48), w2s(cfg.GUARD_EXIT_DIVIDER_X, 1.00)
        w_bot = w2s(cfg.GUARD_ROPE_START[0], 1.00)
        rope = C["guard_rope_closed"]
        pygame.draw.line(self.screen, rope, p_left, p_pivot, 3)
        pygame.draw.line(self.screen, rope, p_left, w_bot, 2)
        pygame.draw.line(self.screen, rope, d1_top, d1_bot, 3)
        pygame.draw.line(self.screen, rope, d2_top, d2_bot, 3)
        pygame.draw.line(self.screen, rope, ex_top, ex_bot, 3)
        gate_open = env.guard_gate_open
        if gate_open:
            pygame.draw.line(self.screen, C["guard_rope_open"], p_right, (p_right[0] - 8, p_right[1] - 24), 4)
        else:
            pygame.draw.line(self.screen, rope, p_pivot, p_right, 4)
        for pt in (p_left, p_pivot, p_right, d1_bot, d2_top, d2_bot, ex_bot, w_bot):
            pygame.draw.circle(self.screen, C["stanchion_rim"], pt, 4)
            pygame.draw.circle(self.screen, C["stanchion_gold"], pt, 2)

        gx, gy = w2s(*cfg.SECURITY_GUARD_POS)
        self._shadow_circle(self.screen, (gx, gy), 10, offset=(2, 2), alpha=45)
        if gate_open:
            wave = 0.25 * math.sin(sim_time * 9.0)
            bx, by = gx + int(round(14 * math.cos(2.35 + wave))), gy - int(round(14 * math.sin(2.35 + wave)))
            baton = C["guard_rope_open"]
        else:
            bx, by = gx - 14, gy + int(round(2 * math.sin(sim_time * 3.0)))
            baton = rope
        pygame.draw.line(self.screen, C["guard_uniform"], (gx, gy), (bx, by), 4)
        pygame.draw.circle(self.screen, baton, (bx, by), 3)
        pygame.draw.ellipse(self.screen, C["guard_uniform"], (gx - 9, gy - 6, 18, 12))
        pygame.draw.ellipse(self.screen, C["white"], (gx - 9, gy - 6, 18, 12), 1)
        pygame.draw.circle(self.screen, C["guard_badge"], (gx - 7, gy), 2)
        pygame.draw.circle(self.screen, C["guard_badge"], (gx + 7, gy), 2)
        pygame.draw.circle(self.screen, C["guard_cap"], (gx, gy), 6)
        pygame.draw.circle(self.screen, C["guard_badge"], (gx - 2, gy), 2)

        q = env.queue_count()
        if gate_open:
            lbl, bg_c = "BẢO VỆ: MỜI VÀO", C["chef_btn_ready"]
        elif q > 0:
            lbl, bg_c = f"BẢO VỆ: CHỜ ({q} khách)", C["btn_red"]
        else:
            lbl, bg_c = "BẢO VỆ", C["guard_uniform"]
        gt = self.font_tiny.render(lbl, True, C["white"])
        gr = gt.get_rect(midleft=(gx + 12, gy - 8)).inflate(8, 2)
        pygame.draw.rect(self.screen, bg_c, gr, border_radius=4)
        pygame.draw.rect(self.screen, C["gold_trim"], gr, 1, border_radius=4)
        self.screen.blit(gt, gt.get_rect(center=gr.center))
