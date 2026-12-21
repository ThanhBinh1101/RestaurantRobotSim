"""
map_style.py — Trang trí bản đồ nhà hàng phong cách phố cổ Hội An (bản đồ gốc của dự án).

Chỉ phục vụ việc VẼ (map_art.py): màu sắc, biển hiệu, đèn lồng, đồ trong bếp & WC,
5 lối ra, dây xếp hàng nhung đỏ ở cửa vào, vị trí bảo vệ, các ô xếp hàng.
Hình học dùng cho robot (tường, bàn ghế, trạm sạc) nằm trong config.py.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

from config import MAP_HEIGHT, MAP_WIDTH, WALL_THICKNESS, ROBOT_BAYS

CHARGING_DOCKS: Tuple[Tuple[float, float], ...] = ROBOT_BAYS
DOCK_PAD_SIZE: float = 0.90

ZONE_CHARGING: Tuple[float, float, float, float] = (19.00, 10.80, 4.10, 4.40)
ZONE_WC: Tuple[float, float, float, float] = (23.38, 10.80, 2.34, 4.40)

VIP_RUG_RECTS: Tuple[Tuple[float, float, float, float], ...] = (
    (1.55, 16.25, 7.60, 2.70),
    (1.55, 1.05, 7.60, 2.70),
)
CENTER_B5_RUG: Tuple[float, float, float, float] = (5.15, 7.95, 2.80, 3.55)

DECOR_PLANTS: Tuple[Tuple[float, float, float, int], ...] = (
    (0.62, 19.38, 0.26, 1), (0.62, 15.82, 0.26, 2), (10.06, 15.82, 0.26, 3),
    (9.85, 14.65, 0.30, 4), (0.70, 14.70, 0.30, 5), (0.62, 0.62, 0.26, 6),
    (10.06, 4.18, 0.26, 7), (20.45, 3.85, 0.26, 8), (25.40, 10.20, 0.25, 9),
    (21.70, 10.20, 0.25, 10), (25.40, 0.60, 0.25, 11), (21.70, 0.60, 0.25, 12),
)
HOI_AN_LANTERNS: Tuple[Tuple[float, float, str], ...] = (
    (1.90, 19.05, "lantern_red"), (8.80, 19.05, "lantern_gold"),
    (3.65, 15.00, "lantern_red"), (7.15, 15.00, "lantern_gold"),
    (1.90, 0.95, "lantern_gold"), (8.80, 0.95, "lantern_red"),
    (3.65, 4.95, "lantern_red"), (7.15, 4.95, "lantern_gold"),
    (11.10, 14.90, "lantern_gold"), (13.60, 14.90, "lantern_red"), (15.90, 14.90, "lantern_orange"),
    (11.60, 0.65, "lantern_red"), (14.80, 0.65, "lantern_red"),
    (22.10, 9.20, "lantern_red"), (22.05, 7.20, "lantern_gold"),
    (22.20, 4.80, "lantern_jade"), (25.10, 6.20, "lantern_pink"),
)
DOOR_THRESHOLDS: Tuple[Tuple[float, float, float, float, str], ...] = (
    (3.50, 15.27, 3.80, 0.14, "wood_sill"),     # VIP 1 glass double doors
    (3.50, 4.59, 3.80, 0.14, "wood_sill"),      # VIP 2 entrance archway
    (21.17, 6.35, 0.14, 2.30, "patio_sill"),    # Outdoor Patio archway
)

# Decorative architectural fixtures for Kitchen & WC (data-driven UI)
KITCHEN_PREP_RECT: Tuple[float, float, float, float] = (11.10, 18.45, 14.20, 1.10)
KITCHEN_STOVE_RECT: Tuple[float, float, float, float] = (14.30, 18.52, 3.00, 0.94)
KITCHEN_BURNER_CENTERS: Tuple[Tuple[float, float], ...] = (
    (14.90, 18.98), (15.80, 18.98), (16.70, 18.98),
)
KITCHEN_OVEN_CENTER: Tuple[float, float] = (20.10, 18.95)
KITCHEN_BOARDS: Tuple[Tuple[float, float, float, float], ...] = (
    (12.10, 18.68, 0.75, 0.58),
    (13.20, 18.68, 0.75, 0.58),
    (17.80, 18.68, 0.75, 0.58),
)
KITCHEN_SINK_RECT: Tuple[float, float, float, float] = (22.50, 18.62, 2.40, 0.78)
KITCHEN_SINK_BASINS: Tuple[Tuple[float, float, float, float], ...] = (
    (22.65, 18.72, 0.95, 0.56),
    (23.80, 18.72, 0.95, 0.56),
)
KITCHEN_PASS_TRAYS: Tuple[Tuple[float, float], ...] = (
    (16.85, 15.92), (17.65, 15.92), (18.45, 15.92),
)
WC_TOILET_RECTS: Tuple[Tuple[float, float, float, float], ...] = (
    (24.75, 14.45, 0.65, 0.50),
    (24.75, 11.55, 0.65, 0.50),
)
WC_SINK_RECTS: Tuple[Tuple[float, float, float, float], ...] = (
    (23.65, 14.45, 0.55, 0.42),
    (23.65, 11.55, 0.55, 0.42),
)

@dataclass(frozen=True)
class ExitDoorSpec:
    door_id: str
    label: str
    door_rect: Tuple[float, float, float, float]   # (x, y, w, h) on outer wall
    exit_point: Tuple[float, float]                # Interior clear exit threshold point (m)
    badge_pos: Tuple[float, float]                 # Non-overlapping signboard center (m)
    scope: str = "PUBLIC"                          # "PUBLIC" | "VIP 1" | "VIP 2"
    arrow_dir: str = "S"                           # "N" | "S" | "E" | "W"

# 5 Dedicated Exit Doors (3 Public + 2 Private VIP) — eliminates bidirectional exit jams!
EXIT_DOORS: Tuple[ExitDoorSpec, ...] = (
    ExitDoorSpec("EXIT_SOUTH", "LỐI RA 1", (14.05, 0.0, 1.35, WALL_THICKNESS), (14.65, 1.05), (14.72, 0.62), "PUBLIC", "S"),
    ExitDoorSpec("EXIT_WEST", "LỐI RA 2", (0.0, 11.62, WALL_THICKNESS, 1.02), (0.72, 12.00), (1.30, 12.02), "PUBLIC", "W"),
    ExitDoorSpec("EXIT_PATIO", "LỐI RA 3", (MAP_WIDTH - WALL_THICKNESS, 6.25, WALL_THICKNESS, 1.40), (25.22, 6.95), (24.68, 6.95), "PUBLIC", "E"),
    ExitDoorSpec("EXIT_VIP1", "RA VIP 1", (7.60, MAP_HEIGHT - WALL_THICKNESS, 1.35, WALL_THICKNESS), (8.30, 19.15), (8.30, 19.46), "VIP 1", "N"),
    ExitDoorSpec("EXIT_VIP2", "RA VIP 2", (7.60, 0.0, 1.35, WALL_THICKNESS), (8.30, 0.85), (8.30, 0.54), "VIP 2", "S"),
)

# Entrance Security Guard ("BAO VE") & 3-Lane Serpentine Velvet-Rope Queue (East Exit Lane x=13.9..15.3 open!)
SECURITY_GUARD_POS: Tuple[float, float] = (14.22, 3.48)
GUARD_ROPE_START: Tuple[float, float] = (10.95, 3.48)
GUARD_ROPE_GATE_PIVOT: Tuple[float, float] = (12.78, 3.48)
GUARD_ROPE_END: Tuple[float, float] = (13.78, 3.48)
GUARD_DIVIDER_1_X: float = 12.78             # Brass velvet stanchion divider between Lane 1 & Lane 2
GUARD_DIVIDER_2_X: float = 11.88             # Brass velvet stanchion divider between Lane 2 & Lane 3
GUARD_EXIT_DIVIDER_X: float = 13.78          # Velvet divider separating Entrance Queue from Exit Lane
GUARD_GATE_EXIT_PT: Tuple[float, float] = (13.28, 4.08)
GUARD_THROAT_PT: Tuple[float, float] = (13.28, 3.35)
GUARD_RELEASE_INTERVAL_S: float = 1.25       # s: crisp single-file spacing for solo arrivals
GUARD_GROUP_MEMBER_INTERVAL_S: float = 0.72  # s: neat single-file cadence within the SAME admitted group
GUARD_GROUP_INTERVAL_S: float = 2.40         # s: orderly pause between consecutive groups
GUARD_MAX_ENTRY_ZONE_WALKERS: int = 3        # max concurrent non-group walkers inside 2.6m entrance corridor
GUARD_ENTRY_ZONE_RADIUS: float = 2.60        # m: radial entrance corridor monitored by Guard
GUARD_MAX_ACTIVE_ENTERING: int = 7           # max concurrent entering guests across entire 26x20m hall
GUARD_ROBOT_CLEAR_RADIUS: float = 1.55       # m: hold gate closed if a robot passes entrance
GUARD_PED_THROAT_RADIUS: float = 0.56        # m: ensure previous guest cleared velvet-rope threshold
GUARD_OPEN_ANIM_S: float = 0.90              # s: green open-gate visual pulse duration
# 12 primary serpentine slots (3 neat lanes x 4 rows, 0.60m spacing > 2*r+0.04) + 6 overflow slots (Test 13)
ENTRANCE_QUEUE_SLOTS: Tuple[Tuple[float, float], ...] = (
    # Lane 1 (East — straight into Guard Gate, heading North)
    (13.28, 3.05), (13.28, 2.45), (13.28, 1.85), (13.28, 1.25),
    # Lane 2 (Center — U-turn at bottom, heading North)
    (12.33, 1.25), (12.33, 1.85), (12.33, 2.45), (12.33, 3.05),
    # Lane 3 (West — U-turn at top, heading South)
    (11.38, 3.05), (11.38, 2.45), (11.38, 1.85), (11.38, 1.25),
    # Headless stress-test overflow slots (slots 12..17; user [+] button caps strictly at 12!)
    (14.40, 2.86), (14.40, 2.24), (14.40, 1.62),
    (14.40, 1.00), (15.10, 2.24), (15.10, 1.62),
)

ROBOT_HEADING_ARROW_M: float = 0.36

ZONE_SIGNBOARDS: Tuple[Tuple[str, Tuple[float, float], str, str, str], ...] = (
    ("PHÒNG VIP 1 (20 KHÁCH)", (5.35, 19.32), "sign_vip_fg", "sign_vip_bg", "lbl"),
    ("NHÀ BẾP & CHẾ BIẾN", (18.20, 17.20), "sign_kitchen_fg", "sign_kitchen_bg", "zone"),
    ("QUẦY RA MÓN", (17.68, 15.30), "sign_counter_fg", "sign_counter_bg", "sm"),
    ("QUẦY TRÀ & BAR", (13.50, 13.88), "sign_bar_fg", "sign_bar_bg", "lbl"),
    ("5 TRẠM SẠC (S1–S5)", (21.05, 13.00), "sign_dock_fg", "sign_dock_bg", "sm"),
    ("WC", (24.50, 13.70), "sign_wc_fg", "sign_wc_bg", "sm"),
    ("WC", (24.30, 12.50), "sign_wc_fg", "sign_wc_bg", "sm"),
    ("KHU ĂN CHÍNH HỘI AN", (13.75, 7.85), "sign_dining_fg", "sign_dining_bg", "sm"),
    ("PHÒNG VIP 2 (20 KHÁCH)", (5.35, 0.68), "sign_vip_fg", "sign_vip_bg", "lbl"),
    ("SẢNH ĐÓN TIẾP", (18.20, 1.95), "sign_ent_fg", "sign_ent_bg", "lbl"),
    ("CỬA VÀO", (12.35, 0.62), "sign_door_fg", "sign_door_bg", "sm"),
    ("SÂN VƯỜN HOA GIẤY", (23.55, 9.95), "sign_patio_fg", "sign_patio_bg", "sm"),
)

PEDESTRIAN_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (206, 56, 108),
    (58, 118, 168),
    (168, 86, 178),
    (218, 112, 48),
    (46, 146, 132),
    (186, 76, 58),
    (72, 92, 188),
)

COLORS: Dict[str, Tuple[int, int, int]] = {
    "bg_panel": (22, 20, 24),
    "panel_card": (34, 30, 34),
    "panel_border": (78, 64, 52),
    "text_primary": (244, 238, 228),
    "text_muted": (176, 164, 148),
    "white": (255, 255, 255),
    "gold_trim": (218, 174, 72),
    "shadow": (38, 22, 12),

    # Hoi An Architectural Floor & Surface Palette
    "teak_1": (241, 224, 194),
    "teak_2": (235, 216, 184),
    "teak_seam": (218, 196, 162),
    "vip_wood_1": (226, 188, 128),
    "vip_wood_2": (218, 178, 118),
    "vip_wood_seam": (196, 154, 96),
    "vip_rug": (148, 34, 38),
    "vip_rug_gold": (232, 186, 74),
    "vip_rug_inner": (216, 158, 68),
    "b5_rug": (164, 136, 114),
    "b5_rug_border": (112, 76, 54),
    "b5_rug_inner": (214, 186, 148),

    "kitchen_tile_1": (216, 232, 228),
    "kitchen_tile_2": (198, 220, 215),
    "kitchen_steel": (164, 182, 186),
    "kitchen_steel_border": (108, 126, 132),
    "kitchen_stove": (76, 86, 94),
    "kitchen_burner": (38, 42, 48),
    "kitchen_flame": (230, 120, 44),
    "oven_brick": (162, 74, 44),
    "oven_mid": (198, 108, 62),
    "oven_glow": (246, 146, 48),
    "oven_core": (255, 224, 120),
    "kitchen_board": (196, 146, 92),
    "kitchen_sink": (132, 158, 168),
    "kitchen_water": (186, 214, 224),
    "tray_dish": (250, 246, 236),
    "tray_food": (196, 76, 48),

    "bar_tile_1": (246, 222, 164),
    "bar_tile_2": (228, 194, 124),
    "bar_motif": (196, 138, 64),
    "stool_top": (184, 128, 68),
    "stool_rim": (96, 56, 26),
    "stool_inner": (216, 168, 102),

    "charge_tile_1": (212, 236, 222),
    "charge_tile_2": (182, 216, 196),
    "charge_motif": (112, 172, 138),
    "charge_border": (74, 142, 104),
    "dock_body": (44, 108, 78),
    "dock_rail": (132, 232, 172),
    "dock_border": (24, 62, 44),
    "dock_text": (220, 255, 232),

    "wc_tile_1": (232, 222, 238),
    "wc_tile_2": (214, 198, 224),
    "wc_motif": (178, 156, 194),
    "wc_fixture": (250, 250, 252),
    "wc_fixture_border": (148, 138, 160),

    "ent_tile_1": (226, 238, 234),
    "ent_tile_2": (176, 210, 206),
    "ent_motif": (76, 142, 146),
    "bench_wood": (132, 68, 42),
    "bench_cushion": (198, 128, 72),
    "bench_border": (78, 42, 22),

    "patio_1": (210, 218, 174),
    "patio_2": (198, 208, 162),
    "patio_seam": (174, 186, 140),

    "wall_ochre": (206, 154, 62),
    "wall_wood_trim": (78, 46, 26),
    "counter_body": (164, 78, 34),
    "counter_trim": (238, 186, 78),
    "wood_dark": (134, 76, 38),
    "wood_inlay": (216, 166, 86),
    "wood_border": (74, 40, 20),
    "lattice_body": (112, 64, 34),
    "planter_pot": (148, 78, 46),
    "planter_leaf": (52, 126, 64),
    "planter_leaf_light": (84, 164, 88),
    "boug_1": (222, 54, 128),
    "boug_2": (242, 92, 156),
    "boug_3": (252, 146, 188),
    "boug_4": (206, 42, 98),

    "door_frame": (112, 66, 36),
    "door_glass": (146, 202, 224),
    "wood_sill": (212, 174, 108),
    "patio_sill": (186, 206, 152),
    "pickup_fill": (246, 214, 154),
    "pickup_border": (186, 86, 28),
    "pickup_text": (142, 56, 14),

    "table_outer": (152, 94, 48),
    "table_inner": (178, 118, 68),
    "table_border": (86, 48, 24),
    "table_runner": (206, 156, 94),
    "vip_table_outer": (128, 68, 32),
    "vip_table_inner": (154, 88, 44),
    "vip_runner": (176, 44, 42),
    "porcelain_white": (248, 244, 232),
    "porcelain_blue": (76, 138, 142),
    "teapot_jade": (78, 148, 134),
    "chair_seat": (176, 104, 62),
    "chair_frame": (92, 50, 26),
    "vip_chair_seat": (184, 74, 52),
    "vip_chair_frame": (96, 44, 24),
    "booth_outer": (152, 42, 42),
    "booth_cushion": (194, 72, 62),
    "booth_border": (86, 26, 24),
    "parasol_cream": (248, 238, 214),
    "parasol_crimson": (186, 56, 48),
    "table_pill_reg": (74, 44, 24),
    "table_pill_vip": (128, 34, 30),
    "table_pill_text": (255, 248, 230),
    "service_dot": (38, 146, 92),

    "lantern_red": (226, 48, 44),
    "lantern_gold": (242, 174, 42),
    "lantern_orange": (238, 118, 44),
    "lantern_jade": (46, 176, 152),
    "lantern_pink": (236, 92, 148),
    "lantern_rim": (82, 32, 14),
    "lantern_rib": (248, 206, 98),
    "lantern_core": (255, 236, 155),

    # Signboards
    "sign_vip_fg": (255, 224, 130),
    "sign_vip_bg": (112, 32, 28),
    "sign_kitchen_fg": (32, 74, 92),
    "sign_kitchen_bg": (246, 250, 248),
    "sign_counter_fg": (255, 242, 198),
    "sign_counter_bg": (138, 52, 22),
    "sign_bar_fg": (255, 232, 162),
    "sign_bar_bg": (104, 52, 24),
    "sign_dock_fg": (22, 86, 52),
    "sign_dock_bg": (242, 252, 246),
    "sign_wc_fg": (94, 56, 118),
    "sign_wc_bg": (248, 244, 252),
    "sign_dining_fg": (96, 52, 24),
    "sign_dining_bg": (252, 244, 226),
    "sign_ent_fg": (28, 86, 92),
    "sign_ent_bg": (244, 252, 250),
    "sign_door_fg": (255, 242, 204),
    "sign_door_bg": (124, 44, 28),
    "sign_exit_fg": (244, 255, 246),
    "sign_exit_bg": (18, 118, 72),
    "exit_door_frame": (18, 86, 54),
    "exit_door_glass": (118, 224, 168),
    "exit_mat": (38, 156, 98),
    "sign_patio_fg": (46, 94, 38),
    "sign_patio_bg": (248, 252, 238),

    # Dynamic simulation visuals
    "person_skin": (238, 198, 162),
    "person_hair": (48, 34, 26),
    "person_outline": (62, 40, 28),
    "staff_walker": (22, 138, 128),
    "order_badge": (248, 194, 56),
    "robot_bumper": (38, 48, 62),
    "robot_body": (32, 108, 198),
    "robot_tray": (232, 240, 248),
    "robot_wheel": (25, 28, 34),
    "robot_heading": (232, 58, 52),
    "robot_trail": (66, 148, 235),
    "path_astar": (14, 165, 233),
    "path_dijkstra": (249, 115, 22),
    "lookahead": (250, 204, 21),
    "dwa_traj": (34, 197, 94),
    "lidar_ray": (110, 196, 236),
    "lidar_hit": (239, 68, 68),
    "goal": (220, 38, 38),
    "btn_bg": (56, 48, 44),
    "btn_hover": (84, 68, 58),
    "btn_active": (37, 99, 235),
    "btn_astar_bg": (11, 102, 168),
    "btn_dijkstra_bg": (176, 70, 10),
    "btn_green": (22, 118, 68),
    "btn_red": (176, 46, 52),
    "battery_bg": (30, 35, 42),
    "battery_ok": (34, 197, 94),
    "battery_warn": (245, 158, 11),
    "battery_crit": (239, 68, 68),
    "pause_badge_bg": (176, 46, 52),
    "select_ring": (255, 215, 64),
    "food_dish": (244, 174, 42),
    "food_dish_rim": (148, 52, 24),
    "charging_bolt": (96, 248, 156),
    "manual_badge": (142, 58, 214),
    "alert_banner_bg": (148, 32, 32),
    "btn_amber": (164, 86, 10),
    "order_cooking": (234, 138, 36),
    "order_ready": (245, 198, 42),
    "order_queued": (56, 189, 248),
    "order_delivering": (52, 211, 153),
    "order_overdue": (239, 68, 68),
    "order_overdue_text": (255, 196, 196),
    "order_overdue_row": (92, 26, 28),
    "order_row_alt": (42, 37, 42),
    "vip_tag_bg": (146, 36, 36),
    "chef_btn_idle": (118, 56, 28),
    "chef_btn_ready": (18, 122, 66),
    "chef_btn_hover": (14, 104, 56),
    "chef_btn_border": (252, 212, 74),
    "menu_selected": (166, 86, 14),
    "bubble_bg": (254, 249, 232),
    "bubble_border": (176, 46, 46),
    "bubble_text": (46, 24, 18),

    # Chef, Kitchen Flames, Security Guard & Vietnamese Dish Visuals
    "chef_coat": (250, 248, 242),
    "chef_hat": (255, 255, 255),
    "chef_scarf": (196, 42, 42),
    "chef_outline": (58, 44, 38),
    "flame_outer": (244, 118, 26),
    "flame_inner": (255, 224, 96),
    "steam_puff": (255, 255, 255),
    "guard_uniform": (26, 46, 86),
    "guard_cap": (18, 32, 64),
    "guard_badge": (246, 204, 72),
    "guard_rope_closed": (196, 36, 46),
    "guard_rope_open": (32, 178, 96),
    "stanchion_gold": (218, 174, 62),
    "stanchion_rim": (96, 66, 22),
    "dish_bowl_cream": (244, 236, 214),
    "dish_bowl_celadon": (186, 224, 206),
    "dish_noodle_gold": (232, 184, 76),
    "dish_turmeric": (244, 198, 48),
    "dish_pork": (176, 78, 52),
    "dish_shrimp": (238, 108, 76),
    "dish_herb": (46, 152, 68),
    "dish_skillet": (44, 46, 52),
    "dish_steak": (124, 58, 34),
    "dish_grill": (56, 26, 16),
    "dish_egg_yolk": (250, 196, 36),
    "dish_tea_amber": (208, 142, 46),
    "dish_lotus_pink": (242, 134, 166),
    "dish_lime": (132, 206, 62),
    "dish_vip_gold": (236, 184, 58),
    "dish_vip_crimson": (168, 38, 38),
}
