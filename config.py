"""
config.py — Single source of truth for the Hoi An Ancient Town Restaurant
Mobile Robot Simulator (26.0 m x 20.0 m).

Layout (17 tables, 102 seats, 5 charging bays — 100% C-space verified at 0.50 m):
  - VIP 1 (Top-Left, 20 seats) & VIP 2 (Bottom-Left, 20 seats)
  - Kitchen & Food Preparation (Top-Right) + Pass Counter (Quay Ra Mon) + Pickup Bay
  - Bar & Tea Area (Upper-Center)
  - Robot Charging Station (5 Docks S1-S5, Mid-Right) & Restrooms (WC)
  - Main Dining Area (12 tables B1-B12: square, round, 6-seat rug, red silk booths)
  - Entrance & Reception (Bottom-Center/Right)
  - Outdoor Patio / Terrace (3 tables P1-P3 served by robots via 2.3 m archway)

All physical coordinates are SI units (meters, seconds, radians), right-handed
2D Cartesian world frame (X right, Y up).
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math

# ---------------------------------------------------------------------------
# 1. Simulation Timing & Map Dimensions (26.0 m x 20.0 m)
# ---------------------------------------------------------------------------
DT: float = 0.05                    # Physics & control timestep (20 Hz)
MAX_FRAME_DT: float = 0.10          # Frame dt clamp
TARGET_FPS: int = 60                # Pygame render cap
DEFAULT_ENV_SEED: int = 42
DEFAULT_LIDAR_SEED: int = 101

MAP_WIDTH: float = 26.0             # World width (m)
MAP_HEIGHT: float = 20.0            # World height (m)
WALL_THICKNESS: float = 0.28        # Heritage ochre plaster wall thickness (m)

# ---------------------------------------------------------------------------
# 2. Robot Kinematics & Geometry (2D Differential Drive — Course Standard)
# ---------------------------------------------------------------------------
# Chassis 0.52m x 0.44m -> circumradius = 0.3406m < ROBOT_RADIUS = 0.35m
ROBOT_WHEELBASE: float = 0.44
ROBOT_LENGTH: float = 0.52
ROBOT_WIDTH: float = 0.44
ROBOT_WHEEL_LENGTH: float = 0.14
ROBOT_WHEEL_WIDTH: float = 0.07
ROBOT_RADIUS: float = 0.35
ROBOT_TRAIL_MAX_LEN: int = 800
ROBOT_TRAIL_MIN_STEP: float = 0.05
FLEET_TARGET_ROBOTS: int = 5

ROBOT_MAX_SPEED: float = 1.25       # m/s
ROBOT_MIN_SPEED: float = -0.25      # m/s
ROBOT_MAX_YAW_RATE: float = 2.20    # rad/s
ROBOT_MAX_ACCEL: float = 2.00       # m/s^2
ROBOT_MAX_DYAW_RATE: float = 5.50   # rad/s^2

# ---------------------------------------------------------------------------
# 3. Battery & Energy Model
# ---------------------------------------------------------------------------
BATTERY_MAX: float = 100.0
BATTERY_LOW_WARN: float = 20.0
BATTERY_CRITICAL: float = 10.0
BATTERY_RESUME_LEVEL: float = 90.0
BATTERY_PEAK_RESUME_LEVEL: float = 55.0   # Peak-hour urgent VIP/aging dispatch resume threshold
SMART_STAGING_MIN_BATTERY: float = 55.0   # Stage near Kitchen instead of distant dock when battery >= 55%
BATTERY_IDLE_DRAIN: float = 0.04
BATTERY_MOTION_V_DRAIN: float = 0.35
BATTERY_MOTION_W_DRAIN: float = 0.10
BATTERY_CARRY_DRAIN: float = 0.12
BATTERY_CHARGE_RATE: float = 12.0

# ---------------------------------------------------------------------------
# 4. LiDAR 2D Sensor & Occupancy Grid Mapping (Course Ch. 3.1 / BTH4)
# ---------------------------------------------------------------------------
LIDAR_NUM_BEAMS: int = 120
LIDAR_MAX_RANGE: float = 6.5
LIDAR_MIN_RANGE: float = 0.08
LIDAR_NOISE_STD: float = 0.02

OCC_GRID_RES: float = 0.25          # 104 x 80 cells
OCC_LOG_ODDS_OCC: float = 0.85
OCC_LOG_ODDS_FREE: float = -0.35
OCC_LOG_ODDS_MIN: float = -4.0
OCC_LOG_ODDS_MAX: float = 6.0

# ---------------------------------------------------------------------------
# 5. Costmap & Global Planners (A* / Dijkstra — C-Space 8-Connected Grid)
# ---------------------------------------------------------------------------
GRID_RESOLUTION: float = 0.20       # 130 x 100 cells
STATIC_INFLATION_MARGIN: float = 0.15   # Total C-space inflation = 0.50 m
LOCAL_INFLATION_MARGIN: float = 0.15
LOCAL_COSTMAP_TTL: float = 1.80
COSTMAP_SNAP_MAX_RADIUS: int = 12
LOCAL_ROBOT_CLEAR_CELLS: int = 1
# Soft corridor-centering traversal penalty (gentle tie-breaker keeping A* heuristic >96% tight!)
COSTMAP_SOFT_WALL_PENALTY_1: float = 0.08   # +8% cost on 1-cell strip hugging C-space wall (0.50-0.70m)
COSTMAP_SOFT_WALL_PENALTY_2: float = 0.02   # +2% cost on 2nd cell buffer (0.70-0.90m)
DWA_OBS_DEDUP_DIST: float = 1.25            # Keep LiDAR hits exact within 1.25m; deduplicate far hits at 0.12m
DWA_OBS_DEDUP_RES: float = 0.12
DWA_ROLLOUT_CHECK_STRIDE: int = 2           # Check clearance every 2nd rollout step (0.10s) + final step
DWA_WEIGHT_OMEGA_SMOOTH: float = 0.04       # Gentle angular-rate damping for smoother aisle tracking

# LiDAR-only dynamic cluster velocity estimation (zero ground-truth access)
LIDAR_CLUSTER_LINK_DIST: float = 0.36       # Tighter linkage so adjacent people don't fuse into 1 mega-blob
LIDAR_CLUSTER_MAX_SPREAD: float = 0.40      # Hard cap on cluster radius (m) -> preserves open passing lanes!
LIDAR_CLUSTER_DEPTH_OFFSET: float = 0.14
LIDAR_CLUSTER_MIN_RADIUS: float = 0.28
LIDAR_CLUSTER_MATCH_DIST: float = 0.42
LIDAR_CLUSTER_VEL_ALPHA: float = 0.35
LIDAR_CLUSTER_MAX_SPEED: float = 1.50
LIDAR_CLUSTER_MIN_TRACK_TICKS: int = 3
DWA_DYNAMIC_SAFETY_MARGIN: float = 0.16

# Soft LiDAR Traffic-Congestion Costmap (admissible >= 0 traversal penalties for A*/Dijkstra replanning)
LOCAL_CONGESTION_FRESH_TTL: float = 0.80    # s: active dynamic hits discourage crowded aisles
LOCAL_CONGESTION_FADE_TTL: float = 1.35     # s: short fading wake penalty (zero ghost-wall seals!)
LOCAL_CONGESTION_FRESH_COST: float = 2.8    # +2.8x cost around fresh hits -> takes parallel aisle without 15m ping-pong!
LOCAL_CONGESTION_FADE_COST: float = 0.6     # +0.6x gentle wake cost
LOCAL_PERSISTENT_BLOCK_TICKS: int = 28      # 1.40 s stationary dynamic hits -> hard-blocked (moving traffic stays soft!)

# ---------------------------------------------------------------------------
# 6. Lookahead, DWA Local Planner & Re-planning Parameters
# ---------------------------------------------------------------------------
LOOKAHEAD_DIST: float = 1.20
LOOKAHEAD_SEARCH_BACK: int = 2
LOOKAHEAD_SEARCH_AHEAD: int = 25
GOAL_TOLERANCE: float = 0.30
GOAL_SLOWDOWN_DIST: float = 1.15
GOAL_SLOWDOWN_MIN_V: float = 0.30

DWA_PREDICT_TIME: float = 1.50
DWA_SIM_DT: float = 0.05            # Exact match to physics DT
DWA_V_SAMPLES: int = 7
DWA_W_SAMPLES: int = 15
DWA_SAFETY_MARGIN: float = 0.12
DWA_SOFT_MARGIN: float = 0.04
DWA_CLEARANCE_CAP: float = 0.85
DWA_CLEARANCE_CAP_CLOSING: float = 1.25

# Normalized DWA objective weights: G(v, w) = alpha*heading + beta*dist + gamma*vel
DWA_WEIGHT_HEADING: float = 0.60
DWA_WEIGHT_CLEARANCE: float = 0.22
DWA_WEIGHT_VELOCITY: float = 0.18
DWA_RIGHT_BIAS: float = 0.14
DWA_RIGHT_BIAS_CLOSING: float = 0.26
DWA_FRONTAL_FOV_DEG: float = 34.0
DWA_FRONTAL_DIST: float = 3.20
DWA_PASS_MAX_OFFSET_M: float = 1.10
DWA_CLOSING_VEL_THRESH: float = 0.20
DWA_ALIGN_TURN_DEG: float = 60.0
DWA_REAR_SECTOR_DEG: float = 130.0
DWA_REAR_SAFE_CLEAR: float = 0.25
DWA_RECOVERY_REVERSE_V: float = -0.20
DWA_RECOVERY_TURN_W: float = 1.40

REPLAN_STUCK_TIME: float = 2.00
REPLAN_MIN_PROGRESS: float = 0.15
REPLAN_OSCILLATION_TIME: float = 3.60       # s: catch back-and-forth crowd oscillation trapped inside 0.45m box
REPLAN_OSCILLATION_RADIUS: float = 0.45     # m: spatial box radius (zero false replans on smooth wall detours!)
REPLAN_COOLDOWN: float = 2.20
NEAR_MISS_MARGIN: float = 0.18

# ---------------------------------------------------------------------------
# 7. Dynamic Obstacles: Seated Customers + Continuous Walking Floor Staff
# ---------------------------------------------------------------------------
PEDESTRIAN_RADIUS: float = 0.27         # Enlarged natural human shoulder footprint (m)
PEDESTRIAN_SPEED_MIN: float = 0.60
PEDESTRIAN_SPEED_MAX: float = 0.95
PEDESTRIAN_STAFF_SPEED_MIN: float = 0.60
PEDESTRIAN_STAFF_SPEED_MAX: float = 0.74
PEDESTRIAN_WAYPOINT_REACH: float = 0.45
PEDESTRIAN_SEAT_REACH: float = 0.55
PEDESTRIAN_WALL_INFLUENCE: float = 0.28
PEDESTRIAN_WALL_GAIN: float = 1.60
PEDESTRIAN_PEER_SEP: float = 0.18
PEDESTRIAN_PEER_GAIN: float = 1.10
PEDESTRIAN_PEER_ANTICIPATE_DIST: float = 1.75   # m: see oncoming pedestrians early & steer right smoothly!
PEDESTRIAN_PEER_KEEP_RIGHT_GAIN: float = 0.72   # Social-Force tangential keep-right lane formation strength
PEDESTRIAN_VEL_SMOOTH_ALPHA: float = 0.45       # Low-pass velocity inertia (eliminates jitter & heading snaps!)
PEDESTRIAN_HEADING_MAX_RATE: float = 4.20       # rad/s: natural human turning rate for smooth visuals
PEDESTRIAN_STATIC_PAD: float = 0.02
PEDESTRIAN_SPAWN_CLEAR: float = 0.10
PEDESTRIAN_ROBOT_SPAWN_GAP: float = 0.95
PEDESTRIAN_ROBOT_YIELD_GAP: float = 0.48   # Robot avoids first (>0.48m); humans yield only up close
PEDESTRIAN_ROBOT_STOP_GAP: float = 0.10    # Hard anti-overlap stop buffer (m) — humans stop & wait
PEDESTRIAN_ROBOT_YIELD_GAIN: float = 2.40  # Cooperative lateral + radial sidestep strength
PEDESTRIAN_PEER_HARD_FACTOR: float = 0.88  # Prevent crowded walking guests overlapping each other
PEDESTRIAN_STALL_REROUTE_S: float = 1.80   # s: crowd-trapped pedestrian detours around jammed robots + people
PEDESTRIAN_STANDOFF_YIELD_S: float = 0.65  # s: break mutual human-robot ring standoff cooperatively
GROUP_FOLLOW_SPACING_M: float = 0.70       # m: tidy single-file spacing between group mates
GROUP_PEEL_OFF_DIST_M: float = 2.20        # m: distance from shared table where followers split to own chairs
GROUP_STAGGER_LEAVE_S: float = 1.15        # s: staggered stand-up interval so groups exit in tidy column
HUMAN_ROUTER_GRID_RES: float = 0.20        # Exact grid for realistic human doorway routing
HUMAN_ROUTER_WALL_PENALTY_1: float = 0.35  # Corridor-centering weight: keeps humans off furniture corners
HUMAN_ROUTER_WALL_PENALTY_2: float = 0.10
# Hard no-entry box over 3-lane entrance velvet-rope queue for LEAVING & PATROL (East Exit Lane x>=13.95 stays open!)
ENTRANCE_QUEUE_NO_ENTRY_RECT: Tuple[float, float, float, float] = (10.72, 0.30, 13.84, 3.60)

CUSTOMER_MIN_STAY_S: float = 35.0
CUSTOMER_MAX_STAY_S: float = 75.0
STAGE1_INITIAL_WALKERS: int = 2
STAGE1_INITIAL_CUSTOMERS: int = 5
MAX_CUSTOMERS: int = 70                     # Absolute engine ceiling (used by headless crowd stress tests)
# Controlled User-Spawn Limits & Group-Arrival Settings (prevents chaotic spamming!)
USER_MAX_ACTIVE_CUSTOMERS: int = 36         # Hard cap on total diners in restaurant via user [+] button
USER_MAX_QUEUE_CUSTOMERS: int = 12          # Max guests waiting inside the 3 velvet-rope stanchion lanes
USER_MAX_QUEUE_GROUPS: int = 4              # Max distinct parties waiting in queue simultaneously
CUSTOMER_SPAWN_COOLDOWN_S: float = 2.50     # Minimum seconds between user [+] group spawns
CUSTOMER_SOLO_SPAWN_COOLDOWN_S: float = 0.90  # Minimum seconds between user [+] solo customer spawns
CUSTOMER_GROUP_SIZE_CHOICES: Tuple[int, ...] = (2, 2, 3, 3, 4)  # Realistic dining parties (2-4 guests)
# Auto-Simulation Mode (Autonomous Continuous Restaurant Flow: [U] AutoSim)
AUTOSIM_INTERVAL_MIN_S: float = 4.20        # s: min interval between automatic guest arrivals
AUTOSIM_INTERVAL_MAX_S: float = 7.50        # s: max interval between automatic guest arrivals
AUTOSIM_QUIET_INTERVAL_S: float = 1.80      # s: faster nudge if hall & queue are completely quiet
AUTOSIM_GROUP_PROB: float = 0.65            # 65% dining groups (2-4 guests), 35% solo customers (1 guest)
AUTOSIM_MAX_QUEUE_CUSTOMERS: int = 8        # Pause auto-spawning if entrance queue >= 8 guests
AUTOSIM_MAX_ACTIVE_CUSTOMERS: int = 26      # Maintain lively crowd without congestion flood

# Wide-boulevard dining waypoints (excludes entrance queue (13.2, 2.5) and tight VIP/Patio doorways!)
PEDESTRIAN_WALK_WAYPOINTS: Tuple[Tuple[float, float], ...] = (
    (4.3, 13.4), (4.3, 9.7), (4.3, 6.4), (9.7, 13.3), (9.7, 9.7),
    (9.7, 6.2), (13.7, 11.4), (13.7, 7.8), (13.7, 4.7), (17.7, 11.4),
    (17.7, 7.5),
)
# Structured clockwise perimeter patrol loop for calm floor-staff movement (wide 2.0m+ aisles only!)
STAFF_PATROL_LOOP: Tuple[Tuple[float, float], ...] = (
    (9.7, 13.3),
    (13.7, 11.4),
    (17.7, 11.4),
    (17.7, 7.5),
    (13.7, 4.7),
    (9.7, 6.2),
    (4.3, 6.4),
    (4.3, 13.4),
)
PEDESTRIAN_FALLBACK_WAYPOINT: Tuple[float, float] = (13.7, 7.8)

# ---------------------------------------------------------------------------
# 8. Hoi An Restaurant Layout: Walls, Zones, 17 Tables (102 Seats) & 5 Docks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RectSpec:
    x: float
    y: float
    w: float
    h: float
    kind: str = "wall"  # wall | planter_wall | counter | bar | bar_back | reception_desk | lattice_screen | planter_box | table | chair


@dataclass(frozen=True)
class SeatSpec:
    seat_id: int
    chair_rect: RectSpec
    seat_center: Tuple[float, float]
    approach_point: Tuple[float, float]
    facing_rad: float
    back_side: str = "N"  # N | S | E | W


@dataclass(frozen=True)
class TableSpec:
    table_id: int
    label: str
    is_vip: bool
    is_patio: bool
    shape: str                  # vip20 | rect | round | booth | umbrella
    capacity: int
    center: Tuple[float, float]
    size: Tuple[float, float]   # (w, h) bounding box for rect/vip/booth or (2r, 2r) for round
    radius: float               # > 0 for round/umbrella
    chairs: Tuple[RectSpec, ...]
    seats: Tuple[SeatSpec, ...]
    service_point: Tuple[float, float]
    has_rug: bool = False


# Named functional floor zones (x, y, w, h)
ZONE_VIP_1: Tuple[float, float, float, float] = (0.28, 15.20, 10.12, 4.52)
ZONE_VIP_2: Tuple[float, float, float, float] = (0.28, 0.28, 10.12, 4.52)
ZONE_KITCHEN: Tuple[float, float, float, float] = (10.68, 15.48, 15.04, 4.24)
ZONE_BAR: Tuple[float, float, float, float] = (10.50, 12.00, 5.90, 3.20)
ZONE_CHARGING: Tuple[float, float, float, float] = (19.00, 10.80, 4.10, 4.40)
ZONE_WC: Tuple[float, float, float, float] = (23.38, 10.80, 2.34, 4.40)
ZONE_ENTRANCE: Tuple[float, float, float, float] = (10.68, 0.28, 10.42, 3.96)
ZONE_PATIO: Tuple[float, float, float, float] = (21.38, 0.28, 4.34, 10.24)

# Decorative Hoi An carpets, solid bar stools, solid reception benches, solid corner plants & silk lanterns
VIP_RUG_RECTS: Tuple[Tuple[float, float, float, float], ...] = (
    (1.55, 16.25, 7.60, 2.70),
    (1.55, 1.05, 7.60, 2.70),
)
CENTER_B5_RUG: Tuple[float, float, float, float] = (5.15, 7.95, 2.80, 3.55)
BAR_STOOL_RADIUS: float = 0.18
BAR_STOOL_POSITIONS: Tuple[Tuple[float, float], ...] = (
    (11.50, 12.48), (12.40, 12.48), (13.30, 12.48),
    (14.20, 12.48), (15.10, 12.48), (15.90, 12.48),
)
RECEPTION_BENCHES: Tuple[Tuple[float, float, float, float], ...] = (
    (16.80, 0.65, 2.80, 0.70),
    (20.00, 1.55, 0.78, 1.95),
)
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


# Key service, staging, entrance & 5 Charging Docks (S1-S5)
PASS_COUNTER_RECT = RectSpec(16.30, 15.05, 2.75, 0.50, kind="counter")
KITCHEN_PICKUP_POINT: Tuple[float, float] = (17.75, 14.15)
ENTRANCE_DOOR_RECT: Tuple[float, float, float, float] = (11.40, 0.0, 2.50, WALL_THICKNESS)
ENTRANCE_POS: Tuple[float, float] = (13.20, 1.10)
ENTRANCE_EXIT_POS: Tuple[float, float] = (14.65, 1.05)
ENTRANCE_VESTIBULE_X_MAX: float = 15.60

# 5 Dedicated Exit Doors (3 Public + 2 Private VIP) — eliminates bidirectional exit jams!
EXIT_DOORS: Tuple[ExitDoorSpec, ...] = (
    ExitDoorSpec("EXIT_SOUTH", "LỐI RA 1", (14.05, 0.0, 1.35, WALL_THICKNESS), (14.65, 1.05), (14.72, 0.62), "PUBLIC", "S"),
    ExitDoorSpec("EXIT_WEST", "LỐI RA 2", (0.0, 11.62, WALL_THICKNESS, 1.02), (0.72, 12.00), (1.30, 12.02), "PUBLIC", "W"),
    ExitDoorSpec("EXIT_PATIO", "LỐI RA 3", (MAP_WIDTH - WALL_THICKNESS, 6.25, WALL_THICKNESS, 1.40), (25.22, 6.95), (24.68, 6.95), "PUBLIC", "E"),
    ExitDoorSpec("EXIT_VIP1", "RA VIP 1", (7.60, MAP_HEIGHT - WALL_THICKNESS, 1.35, WALL_THICKNESS), (8.30, 19.15), (8.30, 19.46), "VIP 1", "N"),
    ExitDoorSpec("EXIT_VIP2", "RA VIP 2", (7.60, 0.0, 1.35, WALL_THICKNESS), (8.30, 0.85), (8.30, 0.54), "VIP 2", "S"),
)
EXIT_LOAD_PENALTY_M: float = 2.20   # Equivalent distance penalty per guest already heading to an exit (auto load-balancing!)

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

CHARGING_DOCKS: Tuple[Tuple[float, float], ...] = (
    (19.85, 14.35),
    (21.05, 14.35),
    (22.25, 14.35),
    (20.15, 11.65),
    (21.95, 11.65),
)
DOCK_PAD_SIZE: float = 0.90
TABLE_CLICK_PAD_X: float = 0.42
TABLE_CLICK_PAD_Y: float = 0.48
PASS_COUNTER_CLICK_PAD_X: float = 0.30
PASS_COUNTER_CLICK_PAD_Y: float = 0.35
TOAST_DURATION_S: float = 3.50

STAGE1_ROBOT_START: Tuple[float, float, float] = (17.75, 14.15, -math.pi / 2.0)
STAGE1_DEFAULT_TABLE_LABEL: str = "B7"
STAGE1_VIP_DEMO_LABEL: str = "VIP 1"
STAGE1_PATIO_DEMO_LABEL: str = "P1"

# ---------------------------------------------------------------------------
# 8B. Stage 2: 5-Robot Fleet, Priority Rules, Charging & Manual Mode
# ---------------------------------------------------------------------------
FLEET_START_POSES: Tuple[Tuple[float, float, float], ...] = (
    (17.75, 14.15, -math.pi / 2.0),   # R1: staged at Kitchen Pickup (home dock S1)
    (21.05, 14.35, -math.pi / 2.0),   # R2: parked at Dock S2
    (22.25, 14.35, -math.pi / 2.0),   # R3: parked at Dock S3
    (20.15, 11.65, math.pi / 2.0),    # R4: parked at Dock S4
    (21.95, 11.65, math.pi / 2.0),    # R5: parked at Dock S5
)
KITCHEN_WAIT_SLOTS: Tuple[Tuple[float, float], ...] = (
    (17.75, 14.15),   # Primary Pass Counter pickup
    (16.55, 14.05),   # West pass apron wait slot (1.20 m clear)
    (17.75, 12.65),   # South-center staging slot (1.50 m south)
    (18.85, 11.75),   # South-east open apron staging slot
    (16.55, 11.75),   # South-west open apron staging slot
)
KITCHEN_STAGING_SLOTS: Tuple[Tuple[float, float], ...] = (
    (17.75, 14.15),
    (17.75, 12.65),
)
KITCHEN_APRON_MAX_ACTIVE: int = 2         # Spread 3rd+ pickup robot to outer staging slots first
STAGE2_DEMO_TABLES: Tuple[str, ...] = ("VIP 1", "VIP 2", "P1", "B5", "B9")

# Multi-robot priority hierarchy (higher value has right-of-way in narrow aisles)
PRIORITY_EMERGENCY_BATTERY: int = 5   # Critical battery <= 10% heading to dock
PRIORITY_CARRYING_VIP: int = 4        # Delivering dish to VIP 1 / VIP 2
PRIORITY_MANUAL_ROBOT: int = 4        # Human-controlled robot in Manual mode
PRIORITY_CARRYING_REGULAR: int = 3    # Delivering dish to Main Dining / Patio
PRIORITY_TO_PICKUP: int = 2           # Heading to Kitchen to collect food / low-battery charge
PRIORITY_RETURNING_EMPTY: int = 1     # Empty robot returning to Kitchen / home dock
PRIORITY_IDLE_OR_CHARGING: int = 0

# Inter-robot V2V priority yield & anti-deadlock parameters (robots still perceive via LiDAR!)
MULTI_ROBOT_CONFLICT_DIST: float = 2.35    # m: begin V2V right-of-way evaluation
MULTI_ROBOT_YIELD_DIST: float = 1.70       # m: lower-priority moving robot slows down
MULTI_ROBOT_HOLD_DIST: float = 1.18        # m: lower-priority moving robot holds for moving peer
MULTI_ROBOT_STATIONARY_CAUTION_DIST: float = 1.05  # m: gentle slowdown near parked P0 peer (NEVER hard-freeze!)
MULTI_ROBOT_STATIONARY_CAUTION_SPEED: float = 0.55 # m/s: courteous bypass speed near docked/idle robot
MULTI_ROBOT_YIELD_SPEED: float = 0.35      # m/s: courteous yield speed cap
MULTI_ROBOT_DEADLOCK_REPLAN_S: float = 1.40  # s: lower-priority stalled robot re-plans around aisle
MULTI_ROBOT_MUTUAL_ESCAPE_S: float = 1.60    # s: trigger anti-starvation escape when BOTH peers stall
MULTI_ROBOT_DOORWAY_ESCAPE_S: float = 1.05   # s: faster head-on doorway escape in narrow choke points
MULTI_ROBOT_ESCAPE_DURATION_S: float = 2.40  # s: temporary scoped right-of-way flip to clear choke point
MULTI_ROBOT_CLICK_RADIUS: float = 0.55     # m: click-select hitbox radius on map
ORDER_URGENT_WAIT_S: float = 30.0          # s: allow >=55% charging robot to assist urgent VIP/aging order

# Auto serving cycle & Manual keyboard driving parameters
KITCHEN_LOAD_TIME_S: float = 0.80          # s: pickup dish pause at Pass Counter
TABLE_SERVE_TIME_S: float = 1.20           # s: table delivery drop-off pause
PICKUP_ARRIVAL_DIST: float = 0.55          # m: close enough to Pass Counter pickup
DOCK_ARRIVAL_DIST: float = 0.50            # m: close enough to dedicated Charging Dock S1-S5
FLEET_MAP_UPDATE_STRIDE: int = 2           # Update shared occ_grid every Nth tick (10 Hz x 5 robots = 50 scans/s)
TEST_LOW_BATTERY_PCT: float = 18.0         # %: quick-test trigger below 20% threshold
MANUAL_V_SPEED: float = 1.05               # m/s: manual forward target speed
MANUAL_V_REVERSE: float = -0.25            # m/s: manual reverse target speed
MANUAL_W_SPEED: float = 1.80               # rad/s: manual turn target rate

ROBOT_FLEET_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (32, 108, 198),   # R1: Royal Blue
    (16, 152, 118),   # R2: Jade Emerald
    (142, 72, 198),   # R3: Imperial Violet
    (218, 122, 24),   # R4: Hoi An Amber
    (198, 46, 102),   # R5: Bougainvillea Crimson
)
# Darker high-contrast selector-pill colors (>= 5.2:1 WCAG AA with white text)
ROBOT_PILL_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (28, 98, 184),    # R1: Deep Royal Blue
    (14, 118, 90),    # R2: Deep Jade Emerald
    (128, 62, 184),   # R3: Deep Imperial Violet
    (166, 84, 12),    # R4: Deep Hoi An Amber
    (182, 40, 92),    # R5: Deep Bougainvillea Crimson
)


def _make_vip_20(table_id: int, label: str, cx: float, cy: float, service_pt: Tuple[float, float]) -> TableSpec:
    tw, th = 6.00, 1.22
    chairs: List[RectSpec] = []
    seats: List[SeatSpec] = []
    sid = 1
    for dx in (-2.59, -1.85, -1.11, -0.37, 0.37, 1.11, 1.85, 2.59):
        # North chair (facing South toward table)
        rn = RectSpec(cx + dx - 0.21, cy + th / 2.0 + 0.05, 0.42, 0.32, "chair")
        chairs.append(rn)
        seats.append(SeatSpec(sid, rn, (cx + dx, rn.y + 0.16), (cx + dx, rn.y + 0.62), -math.pi / 2.0, "N"))
        sid += 1
        # South chair (facing North toward table)
        rs = RectSpec(cx + dx - 0.21, cy - th / 2.0 - 0.37, 0.42, 0.32, "chair")
        chairs.append(rs)
        seats.append(SeatSpec(sid, rs, (cx + dx, rs.y + 0.16), (cx + dx, rs.y - 0.35), math.pi / 2.0, "S"))
        sid += 1
    for dy in (-0.34, 0.34):
        rw = RectSpec(cx - tw / 2.0 - 0.37, cy + dy - 0.21, 0.32, 0.42, "chair")
        chairs.append(rw)
        seats.append(SeatSpec(sid, rw, (rw.x + 0.16, cy + dy), (rw.x - 0.45, cy + dy), 0.0, "W"))
        sid += 1
        re = RectSpec(cx + tw / 2.0 + 0.05, cy + dy - 0.21, 0.32, 0.42, "chair")
        chairs.append(re)
        seats.append(SeatSpec(sid, re, (re.x + 0.16, cy + dy), (re.x + 0.72, cy + dy), -math.pi, "E"))
        sid += 1
    return TableSpec(
        table_id=table_id, label=label, is_vip=True, is_patio=False, shape="vip20",
        capacity=20, center=(cx, cy), size=(tw, th), radius=0.0,
        chairs=tuple(chairs), seats=tuple(seats), service_point=service_pt, has_rug=True,
    )


def _make_rect_table(
    table_id: int, label: str, cx: float, cy: float, w: float, h: float,
    seat_cfg: str, service_pt: Tuple[float, float],
    booth: bool = False, has_rug: bool = False, is_patio: bool = False,
    aisle_approach: bool = False,
) -> TableSpec:
    chairs: List[RectSpec] = []
    seats: List[SeatSpec] = []
    sid = 1
    if seat_cfg == "4_ns":
        for dx in (-w * 0.27, w * 0.27):
            rn = RectSpec(cx + dx - 0.21, cy + h / 2.0 + 0.05, 0.42, 0.32, "chair")
            chairs.append(rn)
            app_n = service_pt if aisle_approach else (cx + dx, rn.y + 0.62)
            seats.append(SeatSpec(sid, rn, (cx + dx, rn.y + 0.16), app_n, -math.pi / 2.0, "N"))
            sid += 1
            rs = RectSpec(cx + dx - 0.21, cy - h / 2.0 - 0.37, 0.42, 0.32, "chair")
            chairs.append(rs)
            app_s = service_pt if aisle_approach else (cx + dx, rs.y - 0.38)
            seats.append(SeatSpec(sid, rs, (cx + dx, rs.y + 0.16), app_s, math.pi / 2.0, "S"))
            sid += 1
        cap = 4
    elif seat_cfg == "6_ew":
        for dy in (-0.86, 0.0, 0.86):
            rw = RectSpec(cx - w / 2.0 - 0.37, cy + dy - 0.21, 0.32, 0.42, "chair")
            chairs.append(rw)
            seats.append(SeatSpec(sid, rw, (rw.x + 0.16, cy + dy), (rw.x - 0.48, cy + dy), 0.0, "W"))
            sid += 1
            re = RectSpec(cx + w / 2.0 + 0.05, cy + dy - 0.21, 0.32, 0.42, "chair")
            chairs.append(re)
            seats.append(SeatSpec(sid, re, (re.x + 0.16, cy + dy), (re.x + 0.72, cy + dy), -math.pi, "E"))
            sid += 1
        cap = 6
    else:
        # Booth: 2 upholstered benches (north & south), 2 guests per bench = 4 seats
        # Approach cleanly from the open service-point aisle side!
        bn = RectSpec(cx - w / 2.0 - 0.05, cy + h / 2.0 + 0.05, w + 0.10, 0.46, "chair")
        bs = RectSpec(cx - w / 2.0 - 0.05, cy - h / 2.0 - 0.51, w + 0.10, 0.46, "chair")
        chairs.extend([bn, bs])
        for dx in (-0.48, 0.48):
            seats.append(SeatSpec(sid, bn, (cx + dx, bn.y + 0.23), service_pt, -math.pi / 2.0, "N"))
            sid += 1
            seats.append(SeatSpec(sid, bs, (cx + dx, bs.y + 0.23), service_pt, math.pi / 2.0, "S"))
            sid += 1
        cap = 4
    return TableSpec(
        table_id=table_id, label=label, is_vip=False, is_patio=is_patio,
        shape="booth" if booth else "rect", capacity=cap, center=(cx, cy), size=(w, h),
        radius=0.0, chairs=tuple(chairs), seats=tuple(seats),
        service_point=service_pt, has_rug=has_rug,
    )


def _make_round_table(
    table_id: int, label: str, cx: float, cy: float, r: float,
    service_pt: Tuple[float, float], umbrella: bool = False, is_patio: bool = False,
) -> TableSpec:
    chairs: List[RectSpec] = []
    seats: List[SeatSpec] = []
    sid = 1
    for ang_deg, side in ((45, "N"), (135, "N"), (225, "S"), (315, "S")):
        a = math.radians(ang_deg)
        ch_x = cx + (r + 0.25) * math.cos(a)
        ch_y = cy + (r + 0.25) * math.sin(a)
        rect = RectSpec(ch_x - 0.20, ch_y - 0.20, 0.40, 0.40, "chair")
        chairs.append(rect)
        # Always approach/exit round tables from their open aisle service_point
        # so guests never clip diagonal chair corners on SEATED -> LEAVING.
        facing = math.atan2(cy - ch_y, cx - ch_x)
        seats.append(SeatSpec(sid, rect, (ch_x, ch_y), service_pt, facing, side))
        sid += 1
    return TableSpec(
        table_id=table_id, label=label, is_vip=False, is_patio=is_patio,
        shape="umbrella" if umbrella else "round", capacity=4, center=(cx, cy),
        size=(2.0 * r, 2.0 * r), radius=r, chairs=tuple(chairs), seats=tuple(seats),
        service_point=service_pt, has_rug=False,
    )


def build_restaurant_tables() -> List[TableSpec]:
    """12 Main Dining Tables (B1-B12) + 3 Outdoor Patio Tables (P1-P3) + 2x 20-Seat VIP Rooms."""
    return [
        # Left Wall Dining (B1, B2 square + B3 cozy red silk booth)
        _make_rect_table(1, "B1", 1.95, 13.30, 1.75, 1.15, "4_ns", (3.65, 13.30)),
        _make_rect_table(2, "B2", 1.95, 9.75, 1.75, 1.15, "4_ns", (3.65, 9.75), aisle_approach=True),
        _make_rect_table(3, "B3", 2.00, 6.45, 2.05, 1.00, "booth", (3.85, 6.45), booth=True),
        # Center-Left Column (B4 round, B5 6-seat family rug table, B6 round)
        _make_round_table(4, "B4", 6.45, 13.35, 0.80, (4.65, 13.35)),
        _make_rect_table(5, "B5", 6.55, 9.75, 1.30, 2.40, "6_ew", (4.70, 9.75), has_rug=True),
        _make_round_table(6, "B6", 6.45, 6.40, 0.80, (4.65, 6.40)),
        # Center-Right 2x2 Round Dining (B7-B10)
        _make_round_table(7, "B7", 11.85, 9.70, 0.78, (10.05, 9.70)),
        _make_round_table(8, "B8", 15.65, 9.70, 0.78, (13.85, 9.70)),
        _make_round_table(9, "B9", 11.85, 6.00, 0.78, (10.05, 6.00)),
        _make_round_table(10, "B10", 15.65, 6.00, 0.78, (13.85, 6.00)),
        # Right Booth Column (B11 upper, B12 lower -> wide 2.0m avenue to Patio!)
        _make_rect_table(11, "B11", 19.65, 9.45, 2.00, 0.90, "booth", (17.75, 9.45), booth=True),
        _make_rect_table(12, "B12", 19.65, 5.45, 2.00, 0.90, "booth", (17.75, 5.45), booth=True),
        # Outdoor Patio / Terrace (P1, P2, P3 — served by robots, full 4-corner access!)
        _make_round_table(13, "P1", 23.85, 8.40, 0.68, (22.35, 7.65), umbrella=True, is_patio=True),
        _make_rect_table(14, "P2", 24.05, 5.45, 1.04, 1.04, "4_ns", (22.45, 5.45), is_patio=True),
        _make_round_table(15, "P3", 23.85, 2.50, 0.68, (22.35, 3.85), umbrella=True, is_patio=True),
        # 2 Luxury 20-Seat Private VIP Rooms (full 360-deg perimeter robot circulation!)
        _make_vip_20(16, "VIP 1", 5.35, 17.60, (5.35, 15.95)),
        _make_vip_20(17, "VIP 2", 5.35, 2.40, (5.35, 4.05)),
    ]


def build_static_walls() -> List[RectSpec]:
    """Hoi An heritage outer walls, VIP rooms, Kitchen + Pass Counter, Bar, Charging/WC, Patio & Dividers."""
    t = WALL_THICKNESS
    return [
        # Outer walls (26.0 m x 20.0 m)
        RectSpec(0.0, 0.0, MAP_WIDTH, t, "wall"),
        RectSpec(0.0, MAP_HEIGHT - t, MAP_WIDTH, t, "wall"),
        RectSpec(0.0, 0.0, t, MAP_HEIGHT, "wall"),
        RectSpec(MAP_WIDTH - t, 10.60, t, MAP_HEIGHT - 10.60, "wall"),
        RectSpec(MAP_WIDTH - t, 0.0, t, 10.60, "planter_wall"),

        # VIP Room 1 (Top-Left, 3.80 m doorway x=3.50..7.30)
        RectSpec(10.40, 15.20, t, 4.52, "wall"),
        RectSpec(0.28, 15.20, 3.22, t, "wall"),
        RectSpec(7.30, 15.20, 3.38, t, "wall"),

        # Kitchen & Food Preparation (Top-Right) + Pass Counter (Quay Ra Mon)
        RectSpec(10.68, 15.20, 5.62, t, "wall"),
        PASS_COUNTER_RECT,
        RectSpec(19.05, 15.20, 6.67, t, "wall"),

        # Bar & Tea Area (Upper-Center — counter tucked up so solid stools leave 1.67 m highway!)
        RectSpec(10.80, 12.75, 5.20, 0.55, "bar"),
        RectSpec(10.80, 12.75, 0.55, 1.95, "bar"),
        RectSpec(11.80, 14.45, 3.90, 0.58, "bar_back"),

        # 5-Robot Charging Station & Restrooms (WC)
        RectSpec(23.10, 10.80, t, 4.40, "wall"),
        RectSpec(23.10, 13.00, 2.62, t, "wall"),
        RectSpec(19.20, 10.52, 6.52, t, "wall"),

        # Patio Partition Wall (2.30 m archway y=6.35..8.65 between B11 & B12)
        RectSpec(21.10, 0.28, t, 6.07, "wall"),
        RectSpec(21.10, 8.65, t, 1.87, "wall"),

        # VIP Room 2 (Bottom-Left, 3.80 m doorway x=3.50..7.30)
        RectSpec(10.40, 0.28, t, 4.52, "wall"),
        RectSpec(0.28, 4.52, 3.22, t, "wall"),
        RectSpec(7.30, 4.52, 3.38, t, "wall"),

        # Entrance & Reception (Bottom-Center/Right)
        RectSpec(15.60, 0.28, t, 1.75, "wall"),
        RectSpec(15.60, 4.24, 5.50, t, "wall"),
        RectSpec(17.20, 2.85, 2.00, 0.72, "reception_desk"),

        # Heritage Wooden Lattice Screen & Bougainvillea Planter Dividers
        RectSpec(0.28, 11.35, 3.00, 0.22, "lattice_screen"),
        RectSpec(0.28, 8.05, 3.00, 0.34, "planter_box"),
        RectSpec(8.45, 8.50, 0.34, 2.50, "planter_box"),
    ]


# ---------------------------------------------------------------------------
# 9. Restaurant Menu & SLA Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MenuItem:
    code: str
    name: str
    cook_time_s: float
    price_vnd: int


RESTAURANT_MENU: Tuple[MenuItem, ...] = (
    MenuItem("M1", "Cao Lầu Hội An", 6.0, 65000),
    MenuItem("M2", "Mì Quảng Đặc Biệt", 5.0, 60000),
    MenuItem("M3", "Cơm Gà Hội An", 6.0, 75000),
    MenuItem("M4", "Bánh Bao Bánh Vạc", 4.0, 85000),
    MenuItem("M5", "Bò Bít Tết Thượng Hạng", 10.0, 220000),
    MenuItem("M6", "Trà Mót Thảo Mộc", 2.0, 35000),
    MenuItem("M7", "Mâm Tiệc Hội An VIP", 12.0, 480000),
)
ORDER_EXTRA_DISH_COOK_S: float = 1.5
ORDER_SLA_WARN_S: float = 45.0
SERVED_DISH_DISPLAY_S: float = 90.0
SERVED_DISH_MAX_REGULAR: int = 4
SERVED_DISH_MAX_VIP: int = 6
APOLOGY_BUBBLE_DURATION_S: float = 5.0
CHEF_BUTTON_WORLD_RECT: Tuple[float, float, float, float] = (16.15, 15.02, 3.05, 0.58)
STAGE3_ORDER_DASHBOARD_ROWS: int = 9
STAGE3_SIDE_PANEL_W: int = 466
STAGE3_STARTER_ORDERS: Tuple[Tuple[str, int, float], ...] = (
    ("B7", 0, 2.0),
    ("P1", 5, 1.0),
    ("VIP 1", 6, 3.0),
)

# ---------------------------------------------------------------------------
# 10. Pygame UI Configuration, Vietnamese Heritage Signboards & Hoi An Palette
# ---------------------------------------------------------------------------
# 34 px/m -> 884 + 326 = 1210 x 680 px (Stage 1-2); 884 + 466 = 1350 x 680 px (Stage 3)
PIXELS_PER_METER: int = 34
MAP_PIXEL_W: int = int(MAP_WIDTH * PIXELS_PER_METER)
MAP_PIXEL_H: int = int(MAP_HEIGHT * PIXELS_PER_METER)
SIDE_PANEL_W: int = 326
WINDOW_WIDTH: int = MAP_PIXEL_W + SIDE_PANEL_W
STAGE3_WINDOW_WIDTH: int = MAP_PIXEL_W + STAGE3_SIDE_PANEL_W
WINDOW_HEIGHT: int = MAP_PIXEL_H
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
