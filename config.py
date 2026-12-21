"""
config.py — Toàn bộ tham số của mô phỏng robot phục vụ nhà hàng (26.0 m x 20.0 m).

Bố cục (17 bàn đánh số, 102 ghế):
  - Phòng VIP 1 (trên trái) & VIP 2 (dưới trái), mỗi phòng 1 bàn 20 ghế
  - Nhà bếp (trên phải) + Quầy ra món + 5 TRẠM SẠC S1–S5 (robot chờ việc + sạc) + WC
  - Quầy bar (giữa trên), Khu ăn chính B1-B12, Sân vườn P1-P3, Cửa vào (dưới)

Đơn vị SI (m, s, rad), hệ trục 2D thuận tay phải (X sang phải, Y lên trên).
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
# 2. Loại robot và động học
# ---------------------------------------------------------------------------
# "OMNI": omni 3 bánh (mặc định, tài liệu "Kinematics of Omni Robot") | "DIFF": vi sai 2 bánh
ROBOT_KIND: str = "OMNI"
ROBOT_KIND_TEXT: Dict[str, str] = {"OMNI": "Omni 3 bánh", "DIFF": "Vi sai 2 bánh"}

# Omni: thân tam giác đều, 3 bánh omni ở trung điểm 3 cạnh, cách tâm d = O_R A_i.
# Bán kính ngoại tiếp tam giác = 2d = 0.34 m < ROBOT_RADIUS = 0.35 m (vòng tròn va chạm).
OMNI_WHEEL_DIST: float = 0.17       # d (m)
OMNI_WHEEL_RADIUS: float = 0.05     # r (m): v_i = ω_i · r
OMNI_WHEEL_MAX_SPEED: float = 1.25  # giới hạn vận tốc dài mỗi bánh (m/s)

# Vi sai: thân 0.52 m x 0.44 m -> bán kính ngoại tiếp 0.3406 m < ROBOT_RADIUS = 0.35 m
ROBOT_WHEELBASE: float = 0.44
ROBOT_LENGTH: float = 0.52
ROBOT_WIDTH: float = 0.44
ROBOT_WHEEL_LENGTH: float = 0.14
ROBOT_WHEEL_WIDTH: float = 0.07
ROBOT_RADIUS: float = 0.35
ROBOT_TRAIL_MAX_LEN: int = 800
ROBOT_TRAIL_MIN_STEP: float = 0.05
FLEET_INITIAL_ROBOTS: int = 4       # Số robot khi khởi động
FLEET_MIN_ROBOTS: int = 1
FLEET_MAX_ROBOTS: int = 5           # = số trạm sạc S1–S5 cạnh bếp

ROBOT_MAX_SPEED: float = 1.25       # m/s
ROBOT_MIN_SPEED: float = -0.25      # m/s (vi sai: lùi chậm)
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
# 4b. Định vị: odometry có nhiễu + bộ lọc hạt MCL (localization.py)
# ---------------------------------------------------------------------------
LOCALIZATION_ENABLED: bool = True   # False -> robot dùng vị trí thật (để so sánh)
# Encoder: (sai tỉ lệ quãng đường, sai tỉ lệ góc quay, lệch hướng rad/m do hai bánh lệch bán kính)
ODOM_BIAS: Tuple[float, float, float] = (0.02, 0.01, 0.01)
ODOM_NOISE: Tuple[float, float] = (0.02, 0.03)          # nhiễu ngẫu nhiên tỉ lệ theo Δs, Δθ
LOC_NUM_PARTICLES: int = 150
LOC_INIT_STD: Tuple[float, float] = (0.05, 0.03)        # độ tản ban đầu (m, rad)
LOC_MOTION_ALPHA: Tuple[float, float, float, float] = (0.06, 0.02, 0.08, 0.04)
LOC_BEAM_STRIDE: int = 3                # dùng 40/120 tia cho mô hình đo
LOC_HIT_SIGMA: float = 0.08             # độ lệch chuẩn mô hình đo (m)
LOC_Z_HIT: float = 0.85
LOC_Z_RAND: float = 0.05                # tia chạm người / robot (không có trong bản đồ)
LOC_LIKELIHOOD_TEMPER: float = 0.25     # làm "mềm" likelihood vì các tia không độc lập
LOC_UPDATE_MIN_MOTION: float = 0.04     # cập nhật LiDAR sau mỗi 4 cm chuyển động ...
LOC_UPDATE_MAX_TICKS: int = 10          # ... hoặc tối đa 10 chu kỳ
LOC_RESAMPLE_JITTER: Tuple[float, float] = (0.004, 0.003)
LOC_FIELD_RES: float = 0.05
LOC_FIELD_MAX_DIST: float = 1.0
LOC_TELEPORT_DIST: float = 0.5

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
DWA_WEIGHT_OMEGA_SMOOTH: float = 0.04       # vi sai: phạt đổi ω đột ngột
DWA_WEIGHT_SMOOTH: float = 0.04             # omni: phạt đổi vận tốc đột ngột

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
DWA_V_SAMPLES: int = 7             # vi sai: số mẫu v
DWA_W_SAMPLES: int = 15            # vi sai: số mẫu ω
DWA_VEL_SAMPLES: int = 11          # omni: lưới 11 x 11 mẫu (v_x, v_y) trong cửa sổ động
DWA_HEADING_GAIN: float = 2.5      # omni: ω = K·(hướng mong muốn - hướng mũi robot)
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
DWA_RECOVERY_SPEED: float = 0.30          # omni: tốc độ né khi không còn quỹ đạo an toàn

REPLAN_STUCK_TIME: float = 2.00
REPLAN_MIN_PROGRESS: float = 0.15
REPLAN_OSCILLATION_TIME: float = 3.60       # s: catch back-and-forth crowd oscillation trapped inside 0.45m box
REPLAN_OSCILLATION_RADIUS: float = 0.45     # m: spatial box radius (zero false replans on smooth wall detours!)
REPLAN_COOLDOWN: float = 2.20
NEAR_MISS_MARGIN: float = 0.18


# ---------------------------------------------------------------------------
# 7. Chướng ngại vật động: người trong nhà hàng (khách + nhân viên)
# ---------------------------------------------------------------------------
PEDESTRIAN_RADIUS: float = 0.27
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
PEDESTRIAN_VEL_SMOOTH_ALPHA: float = 0.45   # Lọc thông thấp vận tốc (đi mượt, không giật)
PEDESTRIAN_HEADING_MAX_RATE: float = 4.20   # rad/s
PEDESTRIAN_STATIC_PAD: float = 0.02
PEDESTRIAN_SPAWN_CLEAR: float = 0.10
PEDESTRIAN_ROBOT_SPAWN_GAP: float = 0.95
PEDESTRIAN_ROBOT_YIELD_GAP: float = 0.48    # Robot né trước (> 0.48 m); người chỉ nhường khi rất gần
PEDESTRIAN_ROBOT_STOP_GAP: float = 0.10     # Người dừng lại, không bao giờ đi xuyên qua robot
PEDESTRIAN_ROBOT_YIELD_GAIN: float = 2.40
PEDESTRIAN_PEER_HARD_FACTOR: float = 0.88
PEDESTRIAN_STALL_REROUTE_S: float = 1.80    # Kẹt quá lâu -> tìm đường vòng
HUMAN_ROUTER_GRID_RES: float = 0.20
HUMAN_ROUTER_WALL_PENALTY_1: float = 0.35
HUMAN_ROUTER_WALL_PENALTY_2: float = 0.10

PEOPLE_STAFF_COUNT: int = 3                 # Nhân viên đi tuần liên tục
PEOPLE_MAX_CUSTOMERS: int = 12              # Số khách tối đa cùng lúc trong quán
CUSTOMER_SPAWN_INTERVAL_S: Tuple[float, float] = (7.0, 12.0)
QUEUE_MAX_LEN: int = 10                      # Số khách tối đa đứng xếp hàng trước cổng bảo vệ
QUEUE_INITIAL: int = 4                       # Số khách đã xếp hàng sẵn lúc mở cửa
CUSTOMER_STAY_S: Tuple[float, float] = (30.0, 60.0)       # Thời gian ngồi tại bàn
CUSTOMER_CALL_DELAY_S: Tuple[float, float] = (1.5, 5.0)   # Ngồi xuống bao lâu thì bấm nút gọi robot
CUSTOMER_CALL_PROB: float = 0.6                           # Xác suất một khách bấm gọi robot

# Điểm đi bộ trên các lối đi rộng
PEDESTRIAN_WALK_WAYPOINTS: Tuple[Tuple[float, float], ...] = (
    (4.3, 13.4), (4.3, 9.7), (4.3, 6.4), (9.7, 13.3), (9.7, 9.7),
    (9.7, 6.2), (13.7, 11.4), (13.7, 7.8), (13.7, 4.7), (17.7, 11.4),
    (17.7, 7.5),
)
# Vòng tuần tra của nhân viên
STAFF_PATROL_LOOP: Tuple[Tuple[float, float], ...] = (
    (9.7, 13.3), (13.7, 11.4), (17.7, 11.4), (17.7, 7.5),
    (13.7, 4.7), (9.7, 6.2), (4.3, 6.4), (4.3, 13.4),
)
PEDESTRIAN_FALLBACK_WAYPOINT: Tuple[float, float] = (13.7, 7.8)

# ---------------------------------------------------------------------------
# 8. Bố cục nhà hàng: tường, khu vực, 17 bàn (102 ghế), khu tập kết robot
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RectSpec:
    x: float
    y: float
    w: float
    h: float
    kind: str = "wall"  # wall | counter | bar | divider | table | chair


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



# Khu vực chức năng (x, y, w, h)
ZONE_VIP_1: Tuple[float, float, float, float] = (0.28, 15.20, 10.12, 4.52)
ZONE_VIP_2: Tuple[float, float, float, float] = (0.28, 0.28, 10.12, 4.52)
ZONE_KITCHEN: Tuple[float, float, float, float] = (10.68, 15.48, 15.04, 4.24)
ZONE_BAR: Tuple[float, float, float, float] = (10.50, 12.00, 5.90, 3.20)
ZONE_ROBOT_BAY: Tuple[float, float, float, float] = (19.00, 10.80, 4.10, 4.40)   # 5 trạm sạc S1–S5
ZONE_WC: Tuple[float, float, float, float] = (23.38, 10.80, 2.34, 4.40)
ZONE_ENTRANCE: Tuple[float, float, float, float] = (10.68, 0.28, 10.42, 3.96)
ZONE_PATIO: Tuple[float, float, float, float] = (21.38, 0.28, 4.34, 10.24)

# Vật cản tĩnh nhỏ: ghế quầy bar, ghế chờ sảnh, chậu cây
BAR_STOOL_RADIUS: float = 0.18
BAR_STOOL_POSITIONS: Tuple[Tuple[float, float], ...] = (
    (11.50, 12.48), (12.40, 12.48), (13.30, 12.48),
    (14.20, 12.48), (15.10, 12.48), (15.90, 12.48),
)
RECEPTION_BENCHES: Tuple[Tuple[float, float, float, float], ...] = (
    (16.80, 0.65, 2.80, 0.70),
    (20.00, 1.55, 0.78, 1.95),
)
DECOR_PLANTS: Tuple[Tuple[float, float, float], ...] = (
    (0.62, 19.38, 0.26), (0.62, 15.82, 0.26), (10.06, 15.82, 0.26),
    (9.85, 14.65, 0.30), (0.70, 14.70, 0.30), (0.62, 0.62, 0.26),
    (10.06, 4.18, 0.26), (20.45, 3.85, 0.26), (25.40, 10.20, 0.25),
    (21.70, 10.20, 0.25), (25.40, 0.60, 0.25), (21.70, 0.60, 0.25),
)

# Thiết bị trong bếp (chỉ để vẽ, nằm sau tường bếp)
KITCHEN_PREP_RECT: Tuple[float, float, float, float] = (11.10, 18.45, 14.20, 1.10)
KITCHEN_STOVE_RECT: Tuple[float, float, float, float] = (14.30, 18.52, 3.00, 0.94)
KITCHEN_SINK_RECT: Tuple[float, float, float, float] = (22.50, 18.62, 2.40, 0.78)

# Quầy ra món, điểm nhận món, cửa vào/ra của khách
PASS_COUNTER_RECT = RectSpec(16.30, 15.05, 2.75, 0.50, kind="counter")
KITCHEN_PICKUP_POINT: Tuple[float, float] = (17.75, 14.15)
ENTRANCE_DOOR_RECT: Tuple[float, float, float, float] = (11.40, 0.0, 2.50, WALL_THICKNESS)
ENTRANCE_POS: Tuple[float, float] = (13.20, 1.10)      # Khách xuất hiện tại đây
EXIT_POS: Tuple[float, float] = (14.65, 1.05)          # Khách rời quán tại đây

# KHU TẬP KẾT ROBOT cạnh nhà bếp: 5 trạm sạc S1–S5 (vừa là chỗ chờ việc, vừa là chỗ sạc)
ROBOT_BAYS: Tuple[Tuple[float, float], ...] = (
    (19.85, 14.35), (21.05, 14.35), (22.25, 14.35),   # Hàng trên (sát tường bếp)
    (20.15, 11.65), (21.95, 11.65),                   # Hàng dưới
)
ROBOT_BAY_HEADINGS: Tuple[float, ...] = (
    -math.pi / 2.0, -math.pi / 2.0, -math.pi / 2.0,
    math.pi / 2.0, math.pi / 2.0,
)
FLEET_START_POSES: Tuple[Tuple[float, float, float], ...] = tuple(
    # th = hướng MŨI robot. Vi sai: θ = th. Omni: θ (góc của x_R) = th - 90° (đổi trong robot_agent)
    (bx, by, th) for (bx, by), th in zip(ROBOT_BAYS, ROBOT_BAY_HEADINGS)
)
DEFAULT_ROBOT_POSE: Tuple[float, float, float] = FLEET_START_POSES[0]
BAY_PAD_SIZE: float = 0.90

# Các ô chờ nhận món trước quầy (tránh nhiều robot dồn vào một điểm)
KITCHEN_WAIT_SLOTS: Tuple[Tuple[float, float], ...] = (
    (17.75, 14.15),   # Điểm nhận món chính
    (16.55, 14.05),
    (17.75, 12.65),
    (18.85, 11.75),
    (16.55, 11.75),
)
KITCHEN_APRON_MAX_ACTIVE: int = 2

TABLE_CLICK_PAD_X: float = 0.42
TABLE_CLICK_PAD_Y: float = 0.48
TOAST_DURATION_S: float = 3.50

# ---------------------------------------------------------------------------
# 8B. Đội robot: ưu tiên nhường đường, sạc pin, điều khiển tay
# ---------------------------------------------------------------------------
# Thứ tự ưu tiên khi gặp nhau ở lối hẹp (số lớn được đi trước)
PRIORITY_EMERGENCY_BATTERY: int = 5   # Pin nguy cấp <= 10% đang về sạc
PRIORITY_CARRYING_VIP: int = 4        # Đang mang món tới phòng VIP
PRIORITY_MANUAL_ROBOT: int = 4        # Robot đang được lái tay
PRIORITY_CARRYING_REGULAR: int = 3    # Đang mang món tới bàn thường
PRIORITY_TO_PICKUP: int = 2           # Đang tới bếp nhận món / về sạc
PRIORITY_RETURNING_EMPTY: int = 1     # Đang quay về, không mang món
PRIORITY_IDLE_OR_CHARGING: int = 0

MULTI_ROBOT_CONFLICT_DIST: float = 2.35
MULTI_ROBOT_YIELD_DIST: float = 1.70
MULTI_ROBOT_HOLD_DIST: float = 1.18
MULTI_ROBOT_STATIONARY_CAUTION_DIST: float = 1.05
MULTI_ROBOT_STATIONARY_CAUTION_SPEED: float = 0.55
MULTI_ROBOT_YIELD_SPEED: float = 0.35
MULTI_ROBOT_DEADLOCK_REPLAN_S: float = 1.40
MULTI_ROBOT_MUTUAL_ESCAPE_S: float = 1.60
MULTI_ROBOT_DOORWAY_ESCAPE_S: float = 1.05
MULTI_ROBOT_ESCAPE_DURATION_S: float = 2.40
MULTI_ROBOT_CLICK_RADIUS: float = 0.55

KITCHEN_LOAD_TIME_S: float = 0.80          # Thời gian nhận món tại quầy
TABLE_SERVE_TIME_S: float = 1.20           # Thời gian dừng tại bàn
PICKUP_ARRIVAL_DIST: float = 0.55
DOCK_ARRIVAL_DIST: float = 0.50
FLEET_MAP_UPDATE_STRIDE: int = 2           # Cập nhật bản đồ LiDAR chung mỗi 2 tick
TEST_LOW_BATTERY_PCT: float = 18.0         # Phím [B]: hạ pin xuống 18% để thử về sạc
MANUAL_V_SPEED: float = 1.05
MANUAL_V_REVERSE: float = -0.25
MANUAL_STRAFE_SPEED: float = 0.70     # omni: tốc độ đi ngang / lùi khi lái tay
MANUAL_W_SPEED: float = 1.80

ROBOT_FLEET_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (37, 99, 235),    # R1 xanh dương
    (5, 150, 105),    # R2 xanh lục
    (147, 51, 234),   # R3 tím
    (217, 119, 6),    # R4 cam
    (219, 39, 119),   # R5 hồng
    (8, 145, 178),    # R6 xanh ngọc
    (101, 163, 13),   # R7 xanh chanh
    (185, 28, 28),    # R8 đỏ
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
    """Tường bao, phòng VIP, bếp + quầy ra món, quầy bar, khu tập kết robot, sân vườn, sảnh."""
    t = WALL_THICKNESS
    return [
        # Tường bao 26.0 m x 20.0 m
        RectSpec(0.0, 0.0, MAP_WIDTH, t, "wall"),
        RectSpec(0.0, MAP_HEIGHT - t, MAP_WIDTH, t, "wall"),
        RectSpec(0.0, 0.0, t, MAP_HEIGHT, "wall"),
        RectSpec(MAP_WIDTH - t, 10.60, t, MAP_HEIGHT - 10.60, "wall"),
        RectSpec(MAP_WIDTH - t, 0.0, t, 10.60, "planter_wall"),

        # Phòng VIP 1 (cửa rộng 3.80 m, x = 3.50..7.30)
        RectSpec(10.40, 15.20, t, 4.52, "wall"),
        RectSpec(0.28, 15.20, 3.22, t, "wall"),
        RectSpec(7.30, 15.20, 3.38, t, "wall"),

        # Nhà bếp + Quầy ra món
        RectSpec(10.68, 15.20, 5.62, t, "wall"),
        PASS_COUNTER_RECT,
        RectSpec(19.05, 15.20, 6.67, t, "wall"),

        # Quầy bar
        RectSpec(10.80, 12.75, 5.20, 0.55, "bar"),
        RectSpec(10.80, 12.75, 0.55, 1.95, "bar"),
        RectSpec(11.80, 14.45, 3.90, 0.58, "bar_back"),

        # Trạm sạc S1–S5 và khu WC
        RectSpec(23.10, 10.80, t, 4.40, "wall"),
        RectSpec(23.10, 13.00, 2.62, t, "wall"),
        RectSpec(19.20, 10.52, 6.52, t, "wall"),

        # Vách sân vườn (cửa vòm 2.30 m, y = 6.35..8.65)
        RectSpec(21.10, 0.28, t, 6.07, "wall"),
        RectSpec(21.10, 8.65, t, 1.87, "wall"),

        # Phòng VIP 2 (cửa rộng 3.80 m, x = 3.50..7.30)
        RectSpec(10.40, 0.28, t, 4.52, "wall"),
        RectSpec(0.28, 4.52, 3.22, t, "wall"),
        RectSpec(7.30, 4.52, 3.38, t, "wall"),

        # Sảnh đón tiếp
        RectSpec(15.60, 0.28, t, 1.75, "wall"),
        RectSpec(15.60, 4.24, 5.50, t, "wall"),
        RectSpec(17.20, 2.85, 2.00, 0.72, "reception_desk"),

        # Vách ngăn & bồn cây
        RectSpec(0.28, 11.35, 3.00, 0.22, "lattice_screen"),
        RectSpec(0.28, 8.05, 3.00, 0.34, "planter_box"),
        RectSpec(8.45, 8.50, 0.34, 2.50, "planter_box"),
    ]


# ---------------------------------------------------------------------------
# 9. Gọi robot, lưu trữ & lập lịch phục vụ
# ---------------------------------------------------------------------------
ORDER_SLA_WARN_S: float = 45.0             # Bàn chờ quá 45 s -> đánh dấu QUÁ HẠN
ORDER_DB_PATH: str = "data/orders.db"      # CSDL SQLite lưu các lượt gọi (tương đối với thư mục dự án)
ORDER_RESTORE_PENDING: bool = True         # Khởi động lại -> nạp lại các bàn chưa được phục vụ
ORDER_VIP_FIRST: bool = True               # Lập lịch: VIP trước, sau đó tới trước phục vụ trước (FIFO)

# ---------------------------------------------------------------------------
# 10. Giao diện Pygame
# ---------------------------------------------------------------------------
PIXELS_PER_METER: int = 34
MAP_PIXEL_W: int = int(MAP_WIDTH * PIXELS_PER_METER)     # 884 px
MAP_PIXEL_H: int = int(MAP_HEIGHT * PIXELS_PER_METER)    # 680 px
SIDE_PANEL_W: int = 456
WINDOW_WIDTH: int = MAP_PIXEL_W + SIDE_PANEL_W
WINDOW_HEIGHT: int = MAP_PIXEL_H
