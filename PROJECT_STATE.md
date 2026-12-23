# PROJECT_STATE.md — Hoi An Restaurant Mobile Robot Simulation System

> **Single Source of Truth** for architecture, locked course conventions, mathematical models, module interfaces, and Stage 1–4 verification results.

---

## 1. Current Project Status
- **Status**: **STAGE 4 COMPLETE & FINALIZED (v4.0 — Full Production Release)**
- **Verification**: **39 / 39 Automated QA Tests PASS** (`13/13` Stage 1 + `10/10` Stage 2 + `11/11` Stage 3 + `5/5` Stage 4), **0 Truth Collisions**, **0 Robot-Robot Collisions**, **100% LiDAR-Only Sensor Isolation (AST Verified)**, **~209–328 FPS** headless / locked **60 FPS** live, audited by **3 QA Agents (Math/Academic, Simulation/Edge-Case, Code/UX)** with visual screenshot verification.
- **Python Environment**: `c:\Users\HackerBin\OneDrive\Documents\Mobile_Robot_Code\.venv` (`Python 3.9.13`, `numpy 2.0.2`, `matplotlib 3.9.4`, `pygame 2.6.1`)
- **Project Root**: `c:\Users\HackerBin\OneDrive\Documents\Mobile_Robot_Code\RestaurantRobotSim`
- **Unified Entry Point**: `main.py` (with `demo_optimized_preview.py` delegating directly to `main.run_simulation()`).

---

## 2. Locked Course Conventions & Mathematical Models
Strictly derived from HCMUTE `MobileRobotSim` course materials:
1. **Coordinate System**:
   - Right-handed 2D World Frame $R_0 = (O_0, \mathbf{x}_0, \mathbf{y}_0)$ in **meters (m)**, X right, Y up.
   - Robot Frame $R_R$: forward axis $+\mathbf{x}_R$, heading $\theta \in [-\pi, \pi)$ wrapped via `normalize_angle(a) = (a + pi) % (2*pi) - pi`.
   - Pygame rendering (`PIXELS_PER_METER = 34`, map `884 × 680 px`, dashboard panel `466 px` → `1350 × 680 px` logical canvas with `VIDEORESIZE` scaling, `F11` fullscreen, and `1.0×–2.5×` map zoom/pan) flips Y strictly at draw time.
2. **Dual Robot Kinematics (`kinematics.py`)**:
   - **2D Differential Drive (`DIFF`, `Kinematics of 2D differential Robot.pdf`)**:
     - Wheelbase $L = 0.44\text{ m}$, chassis $0.52\text{ m} \times 0.44\text{ m}$ (circumradius $0.3406\text{ m} < R_{\text{robot}} = 0.35\text{ m}$).
     - Limits: $v \in [-0.25, 1.25]\text{ m/s}$, $|\omega| \le 2.20\text{ rad/s}$, $a_{\max} = 2.00\text{ m/s}^2$, $\dot{\omega}_{\max} = 5.50\text{ rad/s}^2$, `DT = 0.05 s`.
     - Forward: $v = \frac{v_L + v_R}{2}$, $\omega = \frac{v_R - v_L}{L}$; Inverse: $v_L = v - \omega\frac{L}{2}$, $v_R = v + \omega\frac{L}{2}$; non-holonomic constraint $\Delta x\sin\theta_k - \Delta y\cos\theta_k = 0$.
   - **3-Wheel Symmetric Omni-Directional (`OMNI`, `Kinematics of Omni Robot.pdf` Eq. 1–6)**:
     - Symmetric $120^\circ$ mounts ($30^\circ, 150^\circ, 270^\circ$), radius $d = 0.24\text{ m} < 0.35\text{ m}$, exact world Jacobian $J(\theta)$ ($\det J = \frac{3\sqrt{3}}{2d} = 10.8253$) and closed-form $J(\theta)^{-1}$ ($\|J J^{-1} - I\|_\infty < 10^{-15}$).
     - Enforces 1-step acceleration ball $\|\Delta \mathbf{v}_R\| \le a_{\max}\Delta t$, translational disk $\|\mathbf{v}_R\| \le 1.25\text{ m/s}$, yaw slew, and convex per-wheel saturation ($|v_i| \le 1.65\text{ m/s}$).
3. **Battery & Energy Model (`kinematics.py`, `robot_agent.py`, `fleet.py`)**:
   - Drain: $p_{\text{idle}}(0.04) + k_v(0.35)\|\mathbf{v}\| + k_\omega(0.10)|\omega| + p_{\text{carry}}(0.12)\mathbb{I}_{\text{carry}}$ [%/s], plus cumulative gross energy tracker `total_battery_consumed_pct`.
   - 4-Layer Smart Battery Safety (`package_a_antijam=True`): proactive top-up `48%` (paused during high-load $\ge 4$ queued orders), post-serve charge `36%`, early return `32%`, distance-aware emergency critical floor ($\ge 22\%$, Priority `P5` + nearest unoccupied dock `S1–S5`), resume ready at `90%` (or `58%–68%` peak-hour urgent assist).
4. **LiDAR 2D Sensor & Real-Time Occupancy Grid Mapping (`lidar.py`, `costmap.py` — Ch. 3.1 / BTH4)**:
   - 2D 360° analytical raycasting (`120` beams, `[0.08, 6.5] m`, Gaussian noise $\sigma = 0.02\text{ m}$).
   - Collaborative 5-robot Bayesian Log-Odds Occupancy Grid (`0.25 m`, `104 × 80`, $l_{\text{free}} = -0.35$, $l_{\text{occ}} = +0.85$, clamped `[-4.0, +6.0]`, integer Bresenham tracing).
   - **Strict Sensor Isolation (AST Audited)**: `planners.py`, `costmap.py`, `robot_agent.py`, `orders.py` have ZERO `environment` imports and ZERO `Pedestrian` references; `fleet.py` & `dispatcher.py` never read `env.pedestrians`.
5. **Global–Local Navigation (`planners.py`, `costmap.py`)**:
   - **Global**: 8-connected C-space (`0.20 m`, `0.50 m` inflation, admissible soft corridor-centering costs `1.0 / 1.02 / 1.08`), LOS path smoothing densified every `0.25 m`, switchable **A\*** ($f=g+h$, Euclidean $h$) and **Dijkstra** ($h=0$).
   - **Lookahead**: Arc-length sliding target $L_d = 1.35\text{ m}$ along global path.
   - **Local DWA (Diff & Holonomic Omni)**: Exact 1-step $V_d$ / acceleration ball, `predict_time = 1.05 s`, `DWA_SIM_DT = 0.05 s`, LiDAR-only static + tick-1 tracked dynamic cluster rollout, braking-distance safety floor, bounded right-hand passing, and automatic Re-planning if stalled $> 2.0\text{ s}$ or oscillating $> 3.6\text{ s}$.

---

## 3. Architecture & Module Map (`RestaurantRobotSim/`)

| Module | Responsibility |
|---|---|
| `config.py` | Single source of truth for all SI parameters, kinematics, layout, menu, VIP 15–20 rules, colors & UI constants. |
| `kinematics.py` | `DifferentialRobot` (2-wheel) & `OmniRobot` (3-wheel $120^\circ$) models, exact Jacobians, 1-step $V_d$ & battery energy tracker. |
| `lidar.py` | Analytical 360° `Lidar2D` raycasting with AABB pre-culling, circle intersection & Gaussian noise. |
| `costmap.py` | `GlobalCostmap`, LiDAR-only `LocalCostmap` (EMA cluster velocity tracker + soft traffic congestion), `LidarOccupancyGrid`. |
| `planners.py` | `AStarPlanner`, `DijkstraPlanner`, `LookaheadTracker`, `DWAPlanner` (Diff + Holonomic Omni), `GlobalLocalNavigator`. |
| `environment.py` | `26×20 m` Hội An floorplan (17 tables / 102 seats, 5 docks, 5 exit doors), `_HumanAisleRouter`, Security Guard wave-metering, VIP 15–20 banquet delegations & priority-yield physics. |
| `robot_agent.py` | `RobotAgent` (`R1–R5`) state machine (`IDLE/TO_PICKUP/LOADING/DELIVERING/SERVING/RETURNING/CHARGING/MANUAL`), 2-tray multi-stop & smooth `AUTO <-> MANUAL` transition. |
| `fleet.py` | `FleetManager` orchestrating 5 robots, LiDAR peer injection, Call-Up `PICKUP` queue, V2V priority/anti-deadlock & non-sticky `MANUAL` safety bumper. |
| `orders.py` | Pure domain `OrderManager` (7-dish Hội An menu `M1–M7`, Pass Counter Chef Gate, VIP + Aging priority, SLA `>45 s` alert & robot apology bubbles). |
| `dispatcher.py` | `OrderDispatcher` bridging seated orders, kitchen, closed-loop `AutoSim`, Same-Table Batching & Overflow 2-Tray Multi-Stop dispatch. |
| `logger.py` | Real-time `SimulationLogger` tracking completion time, distance, exact 2D vector `RMS Δv` / `RMS Δω`, hysteresis LiDAR near-misses, truth collisions & CSV export. |
| `benchmark_report.py` | Stage 4 BTL controlled benchmark runner (`A*` vs `Dijkstra` × `Diff` vs `Omni`), live session `[E] Xuất BTL` exporter & high-DPI `matplotlib` chart generator. |
| `ui_pygame.py` | High-FPS 2.5D Hội An Pygame renderer, Startup `R1–R5` Configurator Modal, Floating On-Table Menu Popup, 8 hierarchical chefs, zoom/pan, fullscreen & 10-row Order Dashboard. |
| `main.py` | Final unified production entry point (`run_simulation()`). |
| `tests/test_stage1..4_qa.py` | 39 automated QA verification tests covering kinematics, AST isolation, multi-robot conflicts, orders, VIP 15–20, Auto/Manual, popup UI & BTL benchmark. |

---

## 4. Stage 4 BTL Benchmark Results (`data/reports/btl_benchmark_summary.csv`, `seed=42`, 10 Multi-Zone Orders)

| Algorithm | Robot Type | Done | Time (s) | Total Dist (m) | Avg Nodes | Plan Time (ms) | RMS $\Delta\mathbf{v}$ ($\text{m/s}^2$) | RMS $\Delta\omega$ ($\text{rad/s}^2$) | Near-Miss | Replans | Battery Used (%) | Truth Cols |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A\* + DWA** | DIFF (2B) | 10/10 | 68.5 | 255.3 | **519.6** | **1.32** | 1.009 | 2.22 | 31 | 3 | 27.0% | **0** |
| **Dijkstra + DWA** | DIFF (2B) | 10/10 | 69.5 | 239.0 | 1500.7 | 3.35 | 0.984 | 2.20 | 28 | 5 | 25.8% | **0** |
| **A\* + DWA** | OMNI (3B) | 10/10 | 106.2 | 306.6 | **479.9** | **1.30** | 1.477 | — | 56 | 18 | 33.1% | **0** |
| **Dijkstra + DWA** | OMNI (3B) | 10/10 | 93.5 | 303.0 | 1408.2 | 2.87 | 1.518 | — | 58 | 11 | 32.0% | **0** |

**Key BTL Takeaway**: `A* + DWA` achieves identical route optimality with **`2.89×` fewer expanded grid nodes** (`519.6` vs `1500.7`) and **`2.54×` faster global planning** (`1.32 ms` vs `3.35 ms`) than `Dijkstra + DWA`, maintaining **0 collisions** across all 4 controlled scenarios.
