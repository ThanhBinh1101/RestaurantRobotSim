# PROJECT_STATE.md — Hoi An Restaurant Mobile Robot Simulation System

> **Single Source of Truth** for architecture, locked conventions, mathematical models, module interfaces, and stage-by-stage verification status. Automatically updated after every completed stage.

---

## 1. Current Project Status
- **Active / Completed Stage**: **Stage 3 (v3.5 — 5 Dedicated Exit Doors + Plan 1 Orderly Human Flow + Shared-Corridor Anti-Jam + Random Solo + Auto-Sim)**: Added **5 Dedicated Load-Balanced Exit Doors (`EXIT_DOORS`)** — 3 Public (`LỐI RA 1` South East-Lane `(14.65, 1.05)`, `LỐI RA 2` West Dining `(0.72, 12.00)`, `LỐI RA 3` East Patio Garden `(25.22, 6.95)`) + 2 Private VIP (`RA VIP 1` North `(8.30, 19.15)`, `RA VIP 2` South `(8.30, 0.85)`) with jade-green architectural doors, floor mats, exit arrows & dynamic load-balanced selection — on top of Plan 1 pedestrian flow, Anti-Jam v3.3, Random Solo (`[+]1Kh`), and Autonomous Restaurant Simulation (`[U] AutoSim`). (**VERIFIED: 11/11 Stage 3 + 10/10 Stage 2 + 13/13 Stage 1 = 34/34 QA PASS — READY FOR USER APPROVAL**)
- **Next Stage**: Stage 4 — Performance / FPS Tuning, Auto-Chef Benchmark Mode (`A* + DWA` vs `Dijkstra + DWA`), CSV + `matplotlib` Comparative Charts for BTL Report, and Final `README.md` (Awaiting Explicit User Approval)
- **Python Environment**: `c:\Users\HackerBin\OneDrive\Documents\Mobile_Robot_Code\.venv` (`Python 3.9.13`, `numpy 2.0.2`, `matplotlib 3.9.4`, `pygame 2.6.1`)
- **Project Root**: `c:\Users\HackerBin\OneDrive\Documents\Mobile_Robot_Code\RestaurantRobotSim`

---

## 2. Locked Course Conventions & Mathematical Models
Strictly derived from HCMUTE `MobileRobotSim` course materials:
1. **Coordinate System**:
   - Right-handed 2D World Frame $R_0 = (O_0, \mathbf{x}_0, \mathbf{y}_0)$ in **meters (m)**, X right, Y up.
   - Robot Frame $R_R$: forward axis $+\mathbf{x}_R$, heading $\theta \in [-\pi, \pi)$ wrapped via `normalize_angle(a) = (a + pi) % (2*pi) - pi`.
   - Pygame rendering (`PIXELS_PER_METER = 34`, map `884 × 680 px`, Stage 1–2 panel `326 px` → `1210 × 680 px`, Stage 3 Order Dashboard panel `466 px` → `1350 × 680 px`) flips Y only at draw time; **all physics, LiDAR, costmap, mapping, and planning operate purely in world meters**.
2. **2D Differential Drive Kinematics** (`kinematics.py`):
   - Wheelbase $L = 0.44\text{ m}$, chassis $0.52\text{ m} \times 0.44\text{ m}$ (exact circumradius $0.3406\text{ m} < R_{\text{robot}} = 0.35\text{ m}$).
   - Velocity & acceleration limits: $v \in [-0.25, 1.25]\text{ m/s}$, $|\omega| \le 2.20\text{ rad/s}$, $a_{\max} = 2.00\text{ m/s}^2$, $\dot{\omega}_{\max} = 5.50\text{ rad/s}^2$, `DT = 0.05 s` (20 Hz).
   - Forward: $v = \frac{v_L + v_R}{2}$, $\omega = \frac{v_R - v_L}{L}$.
   - Inverse: $v_L = v - \omega\frac{L}{2}$, $v_R = v + \omega\frac{L}{2}$.
   - Non-holonomic constraint: $\Delta x\sin\theta_k - \Delta y\cos\theta_k = 0$.
   - Discrete Euler step: $x_{k+1} = x_k + v\cos\theta_k\,\Delta t$, $y_{k+1} = y_k + v\sin\theta_k\,\Delta t$, $\theta_{k+1} = \operatorname{wrap}(\theta_k + \omega\,\Delta t)$.
3. **Battery & Energy Model** (`kinematics.py`):
   - Drain rate: $p_{\text{idle}}(0.04) + k_v(0.35)|v| + k_\omega(0.10)|\omega| + p_{\text{carry}}(0.12)\mathbb{I}_{\text{carry}}$ [%/s].
   - Thresholds: Low warning `20%`, Critical `10%`, Resume-ready charge `90%`, Charge rate `12.0 %/s`.
4. **LiDAR 2D Sensor & Real-Time Occupancy Grid Mapping** (`lidar.py`, `costmap.py` — Course Ch. 3.1 / BTH4):
   - 2D 360° analytical raycasting (`num_beams = 120`, `max_range = 6.5 m`, `min_range = 0.08 m`, Gaussian range noise `sigma = 0.02 m`).
   - **Real-Time LiDAR Occupancy Grid** (`LidarOccupancyGrid`, `res = 0.25 m`, `104 × 80` cells):
     - Log-odds $l(m_i) = \log\frac{P(m_i)}{1 - P(m_i)}$, initialized $l_0 = 0.0 \iff P = 0.5$.
     - Integer Bresenham line tracing per ray: free cells `l += -0.35`, hit endpoint `l += +0.85`, clamped to `[-4.0, +6.0]`.
   - **Hard Sensor Isolation Rule**: `planners.py` and `costmap.py` have ZERO imports of `environment.py` and ZERO references to `Pedestrian`. Dynamic avoidance uses exclusively noisy LiDAR hits + 2-frame EMA cluster tracking (`TrackedLidarCluster`).
5. **Global–Local Navigation** (`planners.py`, `costmap.py`, `lidar.py` — Plan A Optimized):
   - **Global**: Flat 1D 8-connected grid (`GRID_RESOLUTION = 0.20 m`, `130 × 100` cells), exact Euclidean C-space inflation `0.50 m` + soft corridor-centering traversal cost (`+8%` ring 1, `+2%` ring 2, keeping A* heuristic `>96%` tight & `3.20×` faster than Dijkstra), LOS path smoothing densified every `0.25 m`, corner-cutting prevention; switchable **A\*** ($f=g+h$, Euclidean $h$) and **Dijkstra** ($h=0$).
   - **Lookahead**: Sliding target point at arc-length $L_d = 1.20\text{ m}$ ahead along the smoothed global path.
   - **DWA (Local)**: Exact 1-step $V_d$, `DWA_SIM_DT = 0.05 s`, `predict_time = 1.50 s`, fixed-scale normalized objective ($\alpha = 0.60, \beta = 0.22, \gamma = 0.18$, gentle `omega_smooth` damping in static aisles, disabled near moving dynamic obstacles), L2-cache `float32` vectorized static clearance (`~4.7×` faster) + full `0.05 s` predictive rollout over LiDAR-tracked clusters, AABB pre-culled LiDAR (`~3.4×` faster), bounded right-hand passing rule, rate-limited 3-hemisphere recovery.
   - **Re-planning**: Automatically triggered when progress $< 0.15\text{ m}$ OR DWA blocked for $> 2.0\text{ s}$.

---

## 3. Hoi An Restaurant Floorplan & Locked Coordinates (`26.0 m × 20.0 m`)
User-approved architectural floorplan (100% C-space verified at `0.50 m` inflation — **17 Tables / 102 Seats**):
- **Kitchen & Pass Counter (`NHÀ BẾP & CHẾ BIẾN`)**: Top-Right `x ∈ [10.68, 25.72], y ∈ [15.48, 19.72]` — Pass Counter `QUẦY RA MÓN` `(16.30, 15.05, 2.75, 0.50)`, Kitchen Pickup / Robot Staging Point `(17.75, 14.15)`.
- **Bar & Tea Area (`QUẦY TRÀ & BAR`)**: Upper-Center `x ∈ [10.50, 16.40], y ∈ [12.00, 15.20]` — L-shaped wooden bar counter + 6 rattan stools.
- **5 Robot Charging & Rest Docks (`S1–S5`, for 5-robot fleet)**: Mid-Right `x ∈ [19.00, 23.10], y ∈ [10.80, 15.20]` — `S1 (19.85, 14.35)`, `S2 (21.05, 14.35)`, `S3 (22.25, 14.35)`, `S4 (20.15, 11.65)`, `S5 (21.95, 11.65)`.
- **Restrooms (`WC`)**: Far Mid-Right `x ∈ [23.38, 25.72], y ∈ [10.80, 15.20]` (closed non-navigable room).
- **2 Private Luxury VIP Rooms (20 Seats Each = 40 VIP Seats, Full 360° Robot Perimeter Access)**:
  - **`VIP 1`** (Top-Left `x ∈ [0.28, 10.40], y ∈ [15.20, 19.72]`, `3.80 m` doorway `x ∈ [3.50, 7.30]`): banquet table `(5.35, 17.60)`, `6.00 × 1.22 m`, **20 seats** (`8N + 8S + 2W + 2E`), service point `(5.35, 15.95)`, full `1.14 m` North/South & `1.68 m` East/West perimeter aisles.
  - **`VIP 2`** (Bottom-Left `x ∈ [0.28, 10.40], y ∈ [0.28, 4.80]`, `3.80 m` doorway `x ∈ [3.50, 7.30]`): banquet table `(5.35, 2.40)`, `6.00 × 1.22 m`, **20 seats** (`8N + 8S + 2W + 2E`), service point `(5.35, 4.05)`, full `1.14 m` North/South & `1.68 m` East/West perimeter aisles.
- **Main Dining Area (`KHU ĂN CHÍNH HỘI AN` — 12 Tables `B1–B12`, 50 Seats)**:
  - Left column: `B1` square `(1.95, 13.30)`, `B2` square `(1.95, 9.75)`, `B3` red silk booth `(2.00, 6.45)` — separated by wooden lattice screen & bougainvillea planter.
  - Center-Left column: `B4` round `(6.45, 13.35)`, `B5` 6-seat family rug table `(6.55, 9.75)`, `B6` round `(6.45, 6.40)`.
  - Center-Right 2×2 round dining: `B7 (11.85, 9.70)`, `B8 (15.65, 9.70)`, `B9 (11.85, 6.00)`, `B10 (15.65, 6.00)`.
  - Right silk booths flanking the `2.0 m` Patio boulevard: `B11 (19.65, 9.45)`, `B12 (19.65, 5.45)`.
- **Outdoor Patio / Terrace (`SÂN VƯỜN HOA GIẤY` — 3 Tables `P1–P3`, 12 Seats, Robot-Served, Full 4-Corner Access)**:
  - `x ∈ [21.38, 25.72], y ∈ [0.28, 10.52]`, connected via `2.30 m` archway (`x = 21.10, y ∈ [6.35, 8.65]`).
  - `P1` silk parasol `(23.85, 8.40)` (service `(22.35, 7.65)`), `P2` square `(24.05, 5.45)` (service `(22.45, 5.45)`), `P3` silk parasol `(23.85, 2.50)` (service `(22.35, 3.85)`).
- **Entrance, Reception & 5 Dedicated Exit Doors (`CỬA VÀO` / `SẢNH ĐÓN TIẾP` / `LỐI RA 1–3`, `RA VIP 1–2`)**: Bottom-Center/Right `x ∈ [10.68, 21.10], y ∈ [0.28, 4.24]`, Glass Entrance `x ∈ [11.40, 13.90]`, Lobby Spawn `(13.20, 1.10)`, solid Reception Desk + 2 solid Waiting Benches; **5 Dedicated Exit Doors** splitting departing guests into 5 non-overlapping streams (`LỐI RA 1` South `(14.65, 1.05)`, `LỐI RA 2` West `(0.72, 12.00)`, `LỐI RA 3` East Patio `(25.22, 6.95)`, private `RA VIP 1` `(8.30, 19.15)`, private `RA VIP 2` `(8.30, 0.85)` — outer walls stay 100% solid for robots!).
- **Human Roles & Priority-Yield Physics** (`environment.py`, exact `0.20 m` static BFS `_HumanAisleRouter` verifying 102/102 seats):
  - `CUSTOMER` & `STAFF_WALKER`: Robot avoids FIRST via LiDAR (`gap > 0.48 m`: humans walk normally); up close (`0.10 < gap <= 0.48 m`) humans sidestep cooperatively; at `gap <= 0.10 m` or if blocked by furniture/crowd, humans **stop & wait** without ever walking through a robot (`0` pass-throughs) and resume once robot clears. (Scripted QA test pedestrians keep `ignore_robots=True` so blind-obstacle DWA tests remain strict.)

---

## 4. Stage 2 Fleet Architecture & Locked Multi-Robot Rules
- **Modules Added / Upgraded**:
  - `robot_agent.py` (`RobotAgent`): Encapsulates individual robot (`R1..R5`), unique fleet color, dedicated home dock (`S1..S5`), `AUTO`/`MANUAL` mode, serving round-trip state machine (`IDLE → TO_PICKUP → LOADING → DELIVERING → SERVING → RETURNING → IDLE`), low-battery warning (`<=20%`) & auto-charge (`GOING_TO_CHARGE → CHARGING → >=90% IDLE`), smooth 1-step $V_d$ braking on dock entry, and non-destructive `preview_plan` guard on unreachable clicks.
  - `fleet.py` (`FleetManager`): Manages 5 concurrent robots, injects peer robot circles exclusively into each robot's `Lidar2D.scan(..., dynamic_circles=...)`, updates collaborative `LidarOccupancyGrid` (`FLEET_MAP_UPDATE_STRIDE = 2`, 50 scans/s across 5 robots), arbitrates 5 Pass Counter apron slots (`KITCHEN_WAIT_SLOTS`), runs V2V priority yield & anti-deadlock replanning (`>1.60 s`), enforces pre-step Manual wall/peer bumper guard strictly inside 1-step $V_d$, and passes all 5 robot circles to `env.step_pedestrians()`.
  - `ui_pygame.py` (`Stage2PygameUI`) & `main.py`: 5 robot selector pills (`R1..R5` with live battery %), map click-select (`[1]–[5]` + Numpad), `[Tab]` Manual/Auto toggle (`WASD`/Arrows with `W+S` cancel), `Demo 5 Robot`, `[B] Pin 18%`, `Về Sạc S#`, golden dish icon, vector charging bolt, floating low-battery banner with `(+N)` overflow, and collaborative 5-robot LiDAR mini-map.
- **Multi-Robot Priority Hierarchy** (strict total order `(priority, -robot_id)` + LiDAR right-hand rule):
  - `P5`: Critical battery (`<=10%`) emergency return to dock.
  - `P4`: Carrying hot dish to `VIP 1`/`VIP 2`, or human-driven `MANUAL` robot.
  - `P3`: Carrying dish to Main Dining (`B1–B12`) or Outdoor Patio (`P1–P3`).
  - `P2`: Heading to Kitchen Pickup or low-battery (`<=20%`) auto-charge.
  - `P1`: Returning empty / direct floor navigation.
  - `P0`: Idle / Loading / Serving / Charging.

---

## 5. Stage 3 Order Management, Pass Counter Chef Gate & VIP Dispatch Architecture
- **Modules Added / Upgraded**:
  - `orders.py` (`Order`, `SpeechBubble`, `OrderManager`, `format_vnd`, `format_vnd_short`): Pure domain module (zero `pygame` or `environment.py` imports) implementing the 6-state order lifecycle (`COOKING → READY_ON_COUNTER → QUEUED_FOR_ROBOT → ASSIGNED → DELIVERING → COMPLETED`), 7-dish Vietnamese Hội An menu (`M1–M7`, cook time `2–12 s`, price `35.000đ–480.000đ`), strict Pass Counter Chef Gate (`[C]` / `[F]`), VIP-first queue ordering (`VIP > Overdue > FIFO`), single-fire SLA Overdue alert (`> 45 s`), idempotent `complete_order()`, automatic late-delivery apology speech bubble + log, and `table_served_dishes` tracking (`SERVED_DISH_DISPLAY_S = 90 s`, up to 4 regular / 6 VIP plated dishes per table).
  - `dispatcher.py` (`OrderDispatcher`): Bridges `RestaurantEnvironment.drain_new_customer_orders()` (including consolidated multi-dish group orders), `OrderManager`, and `FleetManager` (zero access to `env.pedestrians`); includes **`AutoSim` continuous restaurant scheduler (`set_auto_sim`, `[U] AutoSim`)** spawning a balanced 65% group / 35% solo mix every `4.2–7.5 s` within safe queue/hall caps (`<=8` queued, `<=26` active) + Auto-Chef coordination; synchronizes robot-order lifecycles & carried `carrying_dish_code`, recovers aborted orders, preserves apology `priority_msg`, and dispatches queued orders **VIP-first with Anti-Table-Pileup + Wall-Aware ETA + Opportunistic Peak-Hour Charging Assist (`>=55%`)**.
  - `environment.py`: Added `drain_new_customer_orders()`, **Cohesive Customer Groups (`spawn_customer_group`, `2–4` guests)** with **Leader–Follower single-file walking (`0.70 m` spacing, peel-off `<= 2.20 m` from table)** & **`1.15 s` staggered departure**, **Solo Random Customers (`spawn_solo_customer`, `0.9 s` cooldown)**, **3-Lane Serpentine Velvet-Rope Queue & Group-Batch Security Guard (`BẢO VỆ`)** with **1-way no-entry velvet-rope barrier** (keeps 100% of `LEAVING`/`PATROL` on the East Exit Lane), **Social-Force Predictive Keep-Right Lane Formation (`1.75 m` lookahead) + Velocity/Heading Inertia (`4.2 rad/s` cap)**, **Corridor-Centered A* `_HumanAisleRouter`** avoiding both robots & stalled human clusters on reroute, **Calm Perimeter `STAFF_PATROL_LOOP`**, and **Cooperative Crowd Anti-Standoff Dispersion** (preserving `0` robot pass-throughs).
  - `costmap.py`, `planners.py` & `fleet.py` (Anti-Jam v3.3): Diameter-capped vectorized LiDAR clustering (`LIDAR_CLUSTER_LINK_DIST = 0.36 m`, `MAX_SPREAD = 0.40 m`), vectorized `float32` multi-cluster DWA rollout, soft admissible LiDAR traffic-congestion costmap (`+2.8x` fresh / `+0.6x` fading + persistent stationary blocker tracking), spatial-box anti-oscillation replan (`0.45 m / 3.6 s`), and scoped `escape_peer_id` V2V doorway escape (`1.05 s` head-on, never freezing innocent higher-priority robots).
  - `robot_agent.py`: Added `active_order_id` & `carrying_dish_code`, extended `is_available_for_dispatch()` to accept empty `RETURNING` robots (`battery > 20%`), and added non-destructive `preview_plan()` guard in `assign_table_delivery()`.
  - `ui_pygame.py` (`Stage3PygameUI`), `main.py` & temporary preview `demo_optimized_preview.py`: Single-`set_mode` `1350 × 680 px` dashboard (`884 px` map + `466 px` control & order panel), **animated Kitchen Chef**, **custom top-down Vietnamese dish graphics (`M1–M7`)**, **3-lane serpentine stanchion maze + `BẢO VỆ` group status badge**, **group cohesion rings & leader badges (`N1`, `N2`, ...)**, **rate-limited `[+] Nhóm` button** (live cooldown/full visual feedback), **Selective Trajectory Display** (`[V] QĐ`, hidden by default), clickable `[C] RA MÓN (N)`, auto-stacking apology bubbles, 7-dish quick menu bar, `[F] AutoBếp`, `[T] Test Trễ`, 9-row Order Dashboard, Compact Telemetry, and exact `208 × 160` Collaborative 5-Robot LiDAR Mini-Map.

---

## 6. Stage Roadmap
- **Stage 1** (Verified & Locked — 13/13 QA PASS): 1 robot, `26×20 m` Hội An 2.5D floorplan, solid furniture, 360° VIP & 4-corner Patio access, priority human-yield physics, real-time LiDAR Occupancy Grid, A*/Dijkstra + Lookahead + LiDAR-only DWA + Re-planning (>2 s).
- **Stage 2** (Verified & Locked — 10/10 QA PASS): `robot_agent.py`, `fleet.py`, `Stage2PygameUI` — **5 concurrent robots (`R1–R5`)**, dedicated Charging Docks (`S1–S5`), low-battery (`<=20%`) alert & auto-recharge (`>=90%`), LiDAR peer detection, priority & right-hand anti-deadlock rules, click-select **Manual** (`WASD`/Arrows) / **Auto** (`Kitchen ↔ Table`).
- **Stage 3** (Verified — **11/11 Stage 3 + 10/10 Stage 2 + 13/13 Stage 1 = 34/34 QA PASS**): `orders.py`, `dispatcher.py`, `Stage3PygameUI`, Plan A Optimizations + v3.3 Shared-Corridor Anti-Jam, Cohesive Dining Groups + Solo Random Customers (`[+] 1Kh`), Autonomous Restaurant Simulation (`[U] AutoSim`), 3-Lane Serpentine Queue + Group-Batch Security Guard. Temporary stress-test preview: `demo_optimized_preview.py` (`[F1]–[F6]`, to be cleaned up on Stage 4 approval).
- **Stage 4** (Next — Awaiting User Approval): FPS tuning, Auto-Chef benchmark runner, CSV + `matplotlib` comparative performance charts (`A* + DWA` vs `Dijkstra + DWA`: completion time, path length, velocity smoothness, near-misses, nodes expanded), cleanup of temporary preview file, and final `README.md`.
