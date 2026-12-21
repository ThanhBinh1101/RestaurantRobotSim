"""
tests/test_navigation.py — Kiểm thử tự động phần lõi điều hướng (không cần cửa sổ).

  1. Động học omni 3 bánh + vi sai 2 bánh, kích thước robot, giới hạn LiDAR
  2. Cách ly cảm biến: planners/costmap KHÔNG đọc vị trí người (chỉ dùng LiDAR)
  3. Mặt bằng 17 bàn / 102 ghế, 5 trạm sạc S1–S5 cạnh bếp; A* và Dijkstra cho cùng độ dài, A* duyệt ít ô hơn
  4. Bản đồ chiếm dụng LiDAR (log-odds + Bresenham)
  5. Vòng đời khách: vào -> ngồi -> (gọi robot) -> ra về
  6. Đi qua nhiều khu: B7, VIP 1, VIP 2, P1, P3, trạm S3, quầy ra món
  7. Né người đi ngược chiều (chỉ dùng LiDAR)
  8. Né người cắt ngang 90 độ (Dijkstra + DWA)
  9. Lối đi bị chặn -> tự lập lại đường (> 2 s)
 10. Bấm vào vùng không tới được (bếp kín) / sát tường
 11. Nhà hàng đông người: không va chạm, bản đồ LiDAR phủ > 25%
 12. Ghế bar, ghế chờ, quầy, chậu cây là vật cản; tới được góc phòng VIP/sân vườn
 13. Đám đông: người nhường robot, không ai đi xuyên qua robot

Chạy:  python tests/test_navigation.py            (robot omni 3 bánh — mặc định)
       python tests/test_navigation.py DIFF       (robot vi sai 2 bánh)
"""

import ast
import math
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # In tiếng Việt kể cả khi chuyển hướng ra file trên Windows
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import config as cfg

ROBOT_KIND = (sys.argv[1].upper() if len(sys.argv) > 1 else os.environ.get("ROBOT_KIND", cfg.ROBOT_KIND))
cfg.ROBOT_KIND = "DIFF" if ROBOT_KIND == "DIFF" else "OMNI"
from costmap import GlobalCostmap, LidarOccupancyGrid, bresenham_line
from environment import RestaurantEnvironment
from kinematics import (
    DifferentialRobot,
    forward_kinematics,
    icr_radius,
    inverse_kinematics,
    non_holonomic_residual,
)
import kinematics_omni as omni
from kinematics_omni import OmniRobot, make_robot
from lidar import Lidar2D
from logger import SimulationLogger
from planners import AStarPlanner, DijkstraPlanner, GlobalLocalNavigator


def _robot(x, y, theta=0.0):
    """Robot theo loại đang kiểm thử; `theta` là hướng MŨI robot."""
    return make_robot(cfg.ROBOT_KIND, x, y, theta)


def _spawn_customers(env, n, robot_positions=None, max_steps=4000):
    """Khách vào lần lượt qua cửa (cửa trống mới vào được người tiếp theo)."""
    spawned = 0
    for _ in range(max_steps):
        if spawned >= n:
            break
        if env.spawn_customer(robot_positions) is not None:
            spawned += 1
        env.step_pedestrians(cfg.DT, robot_circles=[(x, y, cfg.ROBOT_RADIUS) for x, y in (robot_positions or [])])
    return spawned


def test_1_kinematics_and_geometry():
    robot = DifferentialRobot(5.0, 5.0, theta=0.73)
    assert robot.circumradius < cfg.ROBOT_RADIUS

    for v_des, w_des in [(0.8, 0.0), (1.0, 0.5), (0.0, 1.5), (-0.2, -0.8)]:
        vl, vr = inverse_kinematics(v_des, w_des, cfg.ROBOT_WHEELBASE)
        v_chk, w_chk = forward_kinematics(vl, vr, cfg.ROBOT_WHEELBASE)
        assert abs(v_chk - v_des) < 1e-12 and abs(w_chk - w_des) < 1e-12

    robot.set_wheel_velocities(-1.25, -1.25)
    assert robot.v >= cfg.ROBOT_MIN_SPEED - 1e-9
    robot.set_wheel_velocities(-1.25, 1.25)
    assert abs(robot.omega) <= cfg.ROBOT_MAX_YAW_RATE + 1e-9

    vl, vr = 0.6, 1.0
    v, w = forward_kinematics(vl, vr, cfg.ROBOT_WHEELBASE)
    assert abs(icr_radius(vl, vr, cfg.ROBOT_WHEELBASE) - (v / w)) < 1e-12
    assert icr_radius(0.8, 0.8, cfg.ROBOT_WHEELBASE) is None

    robot.reset(5.0, 5.0, theta=0.73)
    robot.set_velocity_vw(0.9, 0.6)
    prev_th = robot.theta
    dx, dy, _ = robot.step(cfg.DT)
    assert abs(non_holonomic_residual(dx, dy, prev_th)) < 1e-12
    assert -math.pi <= robot.theta < math.pi

    # --- Omni 3 bánh: động học nghịch / thuận khớp nhau tuyệt đối
    for cmd in [(1.0, 0.0, 0.0), (0.0, 0.8, 0.0), (0.3, -0.7, 1.2), (0.0, 0.0, 2.0)]:
        w = omni.inverse_kinematics(*cmd)
        back = omni.forward_kinematics(*w)
        assert max(abs(a - b) for a, b in zip(cmd, back)) < 1e-12, (cmd, back)
    # Đi ngang 1 m/s theo x_R: v1 = v2 = -0.5, v3 = 1 (như hình 1 của tài liệu)
    w = omni.inverse_kinematics(1.0, 0.0, 0.0)
    assert np.allclose(w, (-0.5, -0.5, 1.0))
    # Công thức (3) nguyên văn của tài liệu cho 1.5 m/s -> lệch hệ số 3/2
    assert abs(omni.forward_kinematics_document(*w)[0] - 1.5) < 1e-12
    # Ma trận J (công thức 5) có hệ số đúng
    J = omni.world_jacobian(0.4)
    vx, vy = omni.body_to_world(0.3, -0.2, 0.4)
    assert np.allclose(J @ np.array(omni.inverse_kinematics(0.3, -0.2, 0.5)), (vx, vy, 0.5))
    # Robot omni đi được theo mọi hướng mà không cần quay (holonomic)
    orob = OmniRobot(5.0, 5.0, theta=0.3)
    orob.set_velocity_world(0.0, 0.6, 0.0)
    th0 = orob.theta
    dx, dy, dth = orob.step(1.0)
    assert abs(dx) < 1e-12 and abs(dy - 0.6) < 1e-12 and abs(orob.theta - th0) < 1e-12
    # Giới hạn bánh: bánh nhanh nhất <= OMNI_WHEEL_MAX_SPEED
    orob.set_wheel_velocities(3.0, -3.0, 1.0)
    assert max(abs(v) for v in orob.wheel_speeds) <= cfg.OMNI_WHEEL_MAX_SPEED + 1e-12
    assert orob.circumradius < cfg.ROBOT_RADIUS

    lidar = Lidar2D(noise_std=0.0)
    scan_in = lidar.scan(5.0, 5.0, 0.0, np.array([[4.0, 4.0, 6.0, 6.0]]))
    assert abs(scan_in.min_range - cfg.LIDAR_MIN_RANGE) < 1e-9
    assert np.all((scan_in.angles_world >= -math.pi) & (scan_in.angles_world < math.pi))
    return (f"PASS (omni: IK/FK roundtrip < 1e-12, (3) tài liệu lệch 1.5x, đi ngang không quay; "
            f"vi sai: roundtrip + non-holonomic OK; bán kính {orob.circumradius:.2f}/{robot.circumradius:.4f} m < {cfg.ROBOT_RADIUS} m)")


def test_2_sensor_isolation_ast():
    for fname in ("planners.py", "costmap.py"):
        src = (ROOT / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "environment" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                assert "environment" not in (node.module or "")
        assert "Pedestrian" not in src
    return "PASS (planners.py & costmap.py have 0 imports/references to environment or Pedestrian)"


def test_3_hoian_floorplan_and_global_planners():
    env = RestaurantEnvironment(num_customers=0, num_staff=0, auto_customers=False, seed=1)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    astar = AStarPlanner(gcm)
    dijkstra = DijkstraPlanner(gcm)

    # Exact Hoi An counts: 12 Main Dining + 3 Patio + 2x 20-seat VIP = 17 tables / 102 seats, 5 docks
    reg = [t for t in env.tables if not t.is_vip and not t.is_patio]
    patio = [t for t in env.tables if t.is_patio]
    vip = [t for t in env.tables if t.is_vip]
    total_seats = sum(t.capacity for t in env.tables)
    assert len(reg) == 12, f"Expected 12 main dining tables, got {len(reg)}"
    assert len(patio) == 3, f"Expected 3 outdoor patio tables, got {len(patio)}"
    assert len(vip) == 2, f"Expected 2 VIP rooms, got {len(vip)}"
    assert total_seats == 102, f"Expected 102 total seats, got {total_seats}"
    for vt in vip:
        assert vt.capacity == 20 and len(vt.chairs) == 20 and len(vt.seats) == 20
    assert len(cfg.ROBOT_BAYS) == cfg.FLEET_MAX_ROBOTS == 5

    # Every one of the 102 seats must be cleanly reachable by customers from Entrance
    unreachable_seats = [
        (t.label, s.seat_id)
        for t in env.tables
        for s in t.seats
        if len(env._router.route(cfg.ENTRANCE_POS, s.approach_point)) <= 1
    ]
    assert not unreachable_seats, f"Unreachable human seats: {unreachable_seats[:5]}"

    # Mọi điểm phục vụ bàn (17), ô đỗ ở bếp (8) và quầy ra món phải nằm trong vùng trống
    for tbl in env.tables:
        assert gcm.is_free(*gcm.world_to_grid(*tbl.service_point)), f"{tbl.label} service_point blocked!"
    for idx, dk in enumerate(cfg.ROBOT_BAYS, start=1):
        assert gcm.is_free(*gcm.world_to_grid(*dk)), f"Trạm S{idx} {dk} blocked!"
    assert gcm.is_free(*gcm.world_to_grid(*env.kitchen_pickup)), "Kitchen pickup blocked!"

    start = env.kitchen_pickup
    targets = [t.service_point for t in env.tables] + list(cfg.ROBOT_BAYS)
    astar_nodes, dijk_nodes = 0, 0
    for tgt in targets:
        ra = astar.plan(start, tgt)
        rd = dijkstra.plan(start, tgt)
        assert ra.success and rd.success
        len_a = sum(math.hypot(ra.path[i+1][0]-ra.path[i][0], ra.path[i+1][1]-ra.path[i][1]) for i in range(len(ra.path)-1))
        len_d = sum(math.hypot(rd.path[i+1][0]-rd.path[i][0], rd.path[i+1][1]-rd.path[i][1]) for i in range(len(rd.path)-1))
        # Hai thuật toán cùng tối ưu chi phí lưới, nhưng khi có nhiều đường đồng chi phí, chúng có thể chọn
        # đường khác nhau -> sau khi làm mượt (cắt góc LOS) độ dài lệch nhau tối đa ~2 ô lưới.
        assert abs(len_a - len_d) < 2 * cfg.GRID_RESOLUTION, f"Length mismatch A*={len_a:.4f} vs Dijkstra={len_d:.4f}"
        astar_nodes += ra.nodes_expanded
        dijk_nodes += rd.nodes_expanded

    assert astar_nodes < dijk_nodes
    return (
        f"PASS (17 tables / 102 seats, 102/102 seats routed, 17 tables + 5 bays + pickup free, "
        f"A*={astar_nodes} vs Dijkstra={dijk_nodes} nodes -> {dijk_nodes / max(1, astar_nodes):.2f}x faster)"
    )


def test_4_lidar_occupancy_grid_math():
    line = bresenham_line(2, 3, 10, 15)
    assert line[0] == (2, 3) and line[-1] == (10, 15)

    env = RestaurantEnvironment(num_customers=0, num_staff=0, auto_customers=False, seed=2)
    occ = LidarOccupancyGrid()
    lidar = Lidar2D(seed=2)
    assert occ.cols == 104 and occ.rows == 80
    assert abs(float(occ.get_probability_map()[0, 0]) - 0.5) < 1e-6

    scan = lidar.scan(13.75, 7.85, 0.0, env.static_aabbs, None)
    for _ in range(5):
        occ.update(13.75, 7.85, scan.ray_endpoints, scan.hit_mask)
    prob = occ.get_probability_map()
    occ_cells = int(np.sum(prob > 0.70))
    free_cells = int(np.sum(prob < 0.30))
    assert occ_cells > 20 and free_cells > 100
    assert float(np.min(occ.log_odds)) >= cfg.OCC_LOG_ODDS_MIN - 1e-6
    assert float(np.max(occ.log_odds)) <= cfg.OCC_LOG_ODDS_MAX + 1e-6
    return f"PASS (104x80 grid, Bresenham + Log-Odds [{cfg.OCC_LOG_ODDS_MIN}, {cfg.OCC_LOG_ODDS_MAX}], occ={occ_cells}, free={free_cells})"


def test_5_seated_customer_lifecycle():
    env = RestaurantEnvironment(num_customers=0, num_staff=0, auto_customers=False, seed=5)
    assert _spawn_customers(env, 8) == 8
    calls = []
    for _ in range(900):
        env.step_pedestrians(cfg.DT)
        calls += env.drain_table_calls()
        if len(env.pedestrians) == 8 and all(p.state == "SEATED" for p in env.pedestrians):
            break
    assert all(p.state == "SEATED" for p in env.pedestrians), [p.state for p in env.pedestrians]
    for _ in range(140):                      # chờ hết thời gian bấm nút gọi (tối đa 5 s)
        env.step_pedestrians(cfg.DT)
        calls += env.drain_table_calls()
    assert 1 <= len(calls) <= 8, f"Unexpected number of table calls: {len(calls)}"
    for p in env.pedestrians:
        p.stay_timer_s = 0.05
    for _ in range(900):
        env.step_pedestrians(cfg.DT)
        if not env.pedestrians:
            break
    assert len(env.pedestrians) == 0, f"{len(env.pedestrians)} customers failed to exit!"
    return f"PASS (8/8 customers entered, sat down, {len(calls)} table calls, all left)"


def _run_nav_episode(env, robot, nav, lidar, goal, max_time_s=45.0, freeze_peds=False, occ_grid=None):
    nav.set_goal(robot.position, goal, sim_time=0.0)
    t = 0.0
    static_cols, ped_cols = 0, 0
    min_lidar = 99.0
    max_a, max_dw = 0.0, 0.0
    steps = int(max_time_s / cfg.DT)
    for _ in range(steps):
        t += cfg.DT
        if not freeze_peds:
            env.step_pedestrians(cfg.DT, robot_circles=[(robot.x, robot.y, robot.radius)])
        scan = lidar.scan(robot.x, robot.y, robot.theta, env.static_aabbs, env.get_dynamic_circles())
        if occ_grid is not None:
            occ_grid.update(robot.x, robot.y, scan.ray_endpoints, scan.hit_mask)
        min_lidar = min(min_lidar, scan.min_range)
        prev_vx, prev_vy, prev_w = robot.vel3
        info = nav.compute_control(robot.pose, robot.vel3, scan.hit_points_world, t)
        robot.set_velocity_world(info.vx_cmd, info.vy_cmd, info.omega_cmd, dt=cfg.DT)
        vx_n, vy_n, w_n = robot.vel3
        max_a = max(max_a, math.hypot(vx_n - prev_vx, vy_n - prev_vy) / cfg.DT)
        max_dw = max(max_dw, abs(w_n - prev_w) / cfg.DT)
        robot.step(cfg.DT)
        col, reason = env.check_robot_collision(robot.x, robot.y, robot.radius)
        if col:
            if reason == "static":
                static_cols += 1
            else:
                ped_cols += 1
        if info.reached:
            return True, t, static_cols, ped_cols, min_lidar, nav.replan_count, max_a, max_dw
    return False, t, static_cols, ped_cols, min_lidar, nav.replan_count, max_a, max_dw


def test_6_edge_multizone_vip_patio_and_docks():
    env = RestaurantEnvironment(num_customers=0, num_staff=0, auto_customers=False, seed=7)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    robot = _robot(*cfg.DEFAULT_ROBOT_POSE)
    lidar = Lidar2D(seed=7)
    nav = GlobalLocalNavigator(gcm, algorithm="A*")

    route = [
        ("B7", env.get_table_by_label("B7").service_point),
        ("VIP 1", env.get_table_by_label("VIP 1").service_point),
        ("VIP 2", env.get_table_by_label("VIP 2").service_point),
        ("Patio P1", env.get_table_by_label("P1").service_point),
        ("Patio P3", env.get_table_by_label("P3").service_point),
        ("Trạm S3", cfg.ROBOT_BAYS[2]),
        ("Kitchen", env.kitchen_pickup),
    ]
    total_t, worst_a, worst_dw = 0.0, 0.0, 0.0
    for name, pt in route:
        ok, dur, sc, _, _, _, ma, mdw = _run_nav_episode(env, robot, nav, lidar, pt, max_time_s=45.0)
        assert ok, f"Failed to reach {name}; pos={robot.position}"
        assert sc == 0, f"Static collision going to {name}!"
        assert ma <= cfg.ROBOT_MAX_ACCEL + 1e-5 and mdw <= cfg.ROBOT_MAX_DYAW_RATE + 1e-5
        total_t += dur
        worst_a, worst_dw = max(worst_a, ma), max(worst_dw, mdw)
    return f"PASS (S1->B7->VIP1->VIP2->P1->P3->S3->Pickup in {total_t:.1f}s, 0 cols, max|a|={worst_a:.2f}, max|dw|={worst_dw:.2f})"


def test_7_edge_head_on_pedestrian():
    env = RestaurantEnvironment(num_customers=0, num_staff=0, auto_customers=False, seed=11)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    robot = _robot(4.20, 5.40, theta=math.pi / 2.0)
    lidar = Lidar2D(seed=11)
    nav = GlobalLocalNavigator(gcm, algorithm="A*")

    # Oncoming pedestrian along the 2.68 m wide Left Boulevard centerline (x=4.20)
    env.add_scripted_pedestrian((4.20, 14.20), (4.20, 5.00), speed=0.75)
    ok, dur, sc, pc, min_l, _, ma, mdw = _run_nav_episode(env, robot, nav, lidar, (4.20, 14.50), max_time_s=30.0)
    assert ok and sc == 0 and pc == 0, f"Head-on fail: ok={ok}, sc={sc}, pc={pc}, pos={robot.position}"
    assert ma <= cfg.ROBOT_MAX_ACCEL + 1e-5 and mdw <= cfg.ROBOT_MAX_DYAW_RATE + 1e-5
    return f"PASS (head-on avoided via LiDAR only in {dur:.1f}s, 0 cols, min_lidar={min_l:.2f}m)"


def test_8_edge_crossing_pedestrian():
    env = RestaurantEnvironment(num_customers=0, num_staff=0, auto_customers=False, seed=12)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    robot = _robot(9.65, 7.85, theta=0.0)
    lidar = Lidar2D(seed=12)
    nav = GlobalLocalNavigator(gcm, algorithm="Dijkstra")

    # 90-deg crossing pedestrian through the Center-South intersection (13.75, 7.85)
    env.add_scripted_pedestrian((13.75, 4.70), (13.75, 11.40), speed=0.78)
    ok, dur, sc, pc, min_l, _, ma, mdw = _run_nav_episode(env, robot, nav, lidar, (17.80, 7.85), max_time_s=30.0)
    assert ok and sc == 0 and pc == 0, f"Crossing fail: ok={ok}, sc={sc}, pc={pc}, pos={robot.position}"
    assert ma <= cfg.ROBOT_MAX_ACCEL + 1e-5 and mdw <= cfg.ROBOT_MAX_DYAW_RATE + 1e-5
    return f"PASS (Dijkstra+DWA avoided 90-deg crossing in {dur:.1f}s, 0 cols, min_lidar={min_l:.2f}m)"


def test_9_edge_blocked_aisle_replanning():
    env = RestaurantEnvironment(num_customers=0, num_staff=0, auto_customers=False, seed=13)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    robot = _robot(13.75, 7.85, theta=math.pi / 2.0)
    lidar = Lidar2D(seed=13)
    nav = GlobalLocalNavigator(gcm, algorithm="A*")

    # Block vertical aisle between B7 and B8 at y=9.70 (wide alternate corridors exist at x=9.8 & x=17.7)
    for bx in (13.10, 13.75, 14.40):
        env.add_scripted_pedestrian((bx, 9.70), (bx, 9.70), speed=0.0)

    ok, dur, sc, pc, _, rep, ma, mdw = _run_nav_episode(env, robot, nav, lidar, (13.75, 11.40), max_time_s=45.0, freeze_peds=True)
    assert rep >= 1 and ok and sc == 0 and pc == 0, f"Replan fail: rep={rep}, ok={ok}, sc={sc}, pc={pc}"
    assert ma <= cfg.ROBOT_MAX_ACCEL + 1e-5 and mdw <= cfg.ROBOT_MAX_DYAW_RATE + 1e-5
    return f"PASS (replan_count={rep} after >2s, rerouted & reached in {dur:.1f}s, 0 cols)"


def test_10_ux_click_edge_cases():
    env = RestaurantEnvironment(num_customers=0, num_staff=0, auto_customers=False, seed=14)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    robot = _robot(*cfg.DEFAULT_ROBOT_POSE)
    lidar = Lidar2D(seed=14)
    nav = GlobalLocalNavigator(gcm, algorithm="A*")

    # Closed Kitchen interior & closed WC interior must clear goal cleanly without busy-looping
    for ux_pt in ((18.0, 17.5), (23.0, 18.0)):
        res = nav.set_goal(robot.position, ux_pt, sim_time=0.0)
        assert not res.success and nav.goal is None
    t0 = time.perf_counter()
    for step in range(20):
        nav.compute_control(robot.pose, (0.0, 0.0, 0.0), np.empty((0, 2)), sim_time=(step + 1) * cfg.DT)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 20.0

    # Wall click near South Entrance snaps to valid free cell and reaches with 0 replans
    robot.reset(13.20, 3.00, theta=-math.pi / 2.0 - robot.FRONT_OFFSET)
    ok, dur, sc, _, _, rep, _, _ = _run_nav_episode(env, robot, nav, lidar, (13.20, 0.05), max_time_s=12.0)
    assert ok and sc == 0 and rep == 0
    return f"PASS (Kitchen interior cleared: 20 ticks={elapsed_ms:.2f}ms; wall click snapped & reached in {dur:.1f}s)"


def test_11_busy_stress_and_fps():
    env = RestaurantEnvironment(num_customers=0, num_staff=2, auto_customers=False, seed=99)
    robot = _robot(*cfg.DEFAULT_ROBOT_POSE)
    assert _spawn_customers(env, 10, robot_positions=[robot.position]) == 10

    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    occ = LidarOccupancyGrid()
    lidar = Lidar2D(seed=99)
    nav = GlobalLocalNavigator(gcm, algorithm="A*")

    # Two consecutive busy legs: Kitchen -> VIP 1 -> Outdoor Patio P1
    legs = [
        env.get_table_by_label("VIP 1").service_point,
        env.get_table_by_label("P1").service_point,
    ]
    t, static_cols, ped_cols, ticks = 0.0, 0, 0, 0
    t0 = time.perf_counter()
    for tgt in legs:
        nav.set_goal(robot.position, tgt, sim_time=t)
        reached = False
        for _ in range(1100):
            ticks += 1
            t += cfg.DT
            env.step_pedestrians(cfg.DT, robot_circles=[(robot.x, robot.y, robot.radius)])
            scan = lidar.scan(robot.x, robot.y, robot.theta, env.static_aabbs, env.get_dynamic_circles())
            occ.update(robot.x, robot.y, scan.ray_endpoints, scan.hit_mask)
            info = nav.compute_control(robot.pose, robot.vel3, scan.hit_points_world, t)
            robot.set_velocity_world(info.vx_cmd, info.vy_cmd, info.omega_cmd, dt=cfg.DT)
            robot.step(cfg.DT)
            col, reason = env.check_robot_collision(robot.x, robot.y, robot.radius)
            if col:
                if reason == "static":
                    static_cols += 1
                else:
                    ped_cols += 1
            if info.reached:
                reached = True
                break
        assert reached, f"Failed leg to {tgt} in busy restaurant! pos={robot.position}"
    compute_hz = ticks / max(time.perf_counter() - t0, 1e-6)

    assert static_cols == 0 and ped_cols == 0, f"Busy collisions: static={static_cols}, ped={ped_cols}"
    assert occ.get_explored_ratio() > 0.25, "LiDAR Occupancy Grid did not map enough area!"
    return (
        f"PASS (10 customers + 2 staff, Kitchen->VIP1->Patio P1 in {t:.1f}s, 0 cols, "
        f"mapped={occ.get_explored_ratio()*100:.1f}%, compute={compute_hz:.0f} Hz)"
    )


def test_12_solid_furniture_and_vip_patio_corners():
    env = RestaurantEnvironment(num_customers=0, num_staff=0, auto_customers=False, seed=21)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    lidar = Lidar2D(seed=21)
    nav = GlobalLocalNavigator(gcm, algorithm="A*")

    # 1. Verify Bar stools, Reception benches, Reception desk & corner plants are 100% solid
    for sx, sy in cfg.BAR_STOOL_POSITIONS:
        assert env.check_robot_collision(sx, sy, cfg.ROBOT_RADIUS)[0], f"Bar stool ({sx},{sy}) not solid!"
    for bx, by, bw, bh in cfg.RECEPTION_BENCHES:
        assert env.check_robot_collision(bx + bw * 0.5, by + bh * 0.5, cfg.ROBOT_RADIUS)[0], "Reception bench not solid!"
    assert env.check_robot_collision(18.2, 3.2, cfg.ROBOT_RADIUS)[0], "Reception desk not solid!"
    for px, py, _ in cfg.DECOR_PLANTS:
        assert env.check_robot_collision(px, py, cfg.ROBOT_RADIUS)[0], f"Decor plant ({px},{py}) not solid!"

    # 2. Actually navigate robot into VIP 1 back corner, Patio NE & SE corners, and Reception interior!
    legs = [
        ("VIP1 N-back", (5.35, 15.95, math.pi / 2.0), (5.35, 19.15)),
        ("VIP2 S-back", (5.35, 4.05, -math.pi / 2.0), (5.35, 0.85)),
        ("Patio NE", (22.35, 7.65, math.pi / 2.0), (24.55, 9.90)),
        ("Patio SE", (22.35, 3.85, -math.pi / 2.0), (24.55, 1.05)),
        ("Reception", (13.20, 3.00, 0.0), (18.20, 2.00)),
    ]
    total_t = 0.0
    for name, start_pose, target in legs:
        robot = _robot(*start_pose)
        nav.reset()
        ok, dur, sc, _, _, _, ma, mdw = _run_nav_episode(env, robot, nav, lidar, target, max_time_s=35.0)
        assert ok, f"Failed reaching corner {name} {target}; pos={robot.position}"
        assert sc == 0, f"Static collision going to {name}!"
        assert ma <= cfg.ROBOT_MAX_ACCEL + 1e-5 and mdw <= cfg.ROBOT_MAX_DYAW_RATE + 1e-5
        total_t += dur
    return f"PASS (6 bar stools, 2 benches, desk & 12 plants 100% solid; VIP1/VIP2 back + Patio NE/SE + Reception reached in {total_t:.1f}s, 0 cols)"


def test_13_crowded_human_yield_and_zero_passthrough():
    # Part A: Parked robot in busy corridor with 20 customers + 2 staff -> humans yield/stop, 0 pass-through!
    env = RestaurantEnvironment(num_customers=0, num_staff=2, auto_customers=False, seed=77, initial_robot_positions=[(13.75, 7.85)])
    parked = _robot(13.75, 7.85, theta=0.0)
    spawned_extra = _spawn_customers(env, cfg.PEOPLE_MAX_CUSTOMERS, robot_positions=[parked.position])
    assert spawned_extra >= 10, f"Expected crowded spawn, got {spawned_extra}"

    parked_cols = 0
    for _ in range(360):  # 18 s with robot parked in the main intersection
        env.step_pedestrians(cfg.DT, robot_circles=[(parked.x, parked.y, parked.radius)])
        col, _ = env.check_robot_collision(parked.x, parked.y, parked.radius)
        if col:
            parked_cols += 1
    assert parked_cols == 0, f"Humans walked through parked robot ({parked_cols} ticks)!"

    # Part B: Active robot navigating through crowded restaurant (18+ customers + 2 staff) with cooperative yield
    robot = _robot(*cfg.DEFAULT_ROBOT_POSE)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    lidar = Lidar2D(seed=77)
    nav = GlobalLocalNavigator(gcm, algorithm="A*")
    t, sc, pc = 0.0, 0, 0
    for lbl in ("B7", "VIP 1", "P1"):
        tgt = env.get_table_by_label(lbl).service_point
        nav.set_goal(robot.position, tgt, sim_time=t)
        reached = False
        for _ in range(1350):  # up to 67.5 s per leg (22 m VIP1->Patio P1 amid 20 moving people)
            t += cfg.DT
            env.step_pedestrians(cfg.DT, robot_circles=[(robot.x, robot.y, robot.radius)])
            scan = lidar.scan(robot.x, robot.y, robot.theta, env.static_aabbs, env.get_dynamic_circles())
            info = nav.compute_control(robot.pose, robot.vel3, scan.hit_points_world, t)
            robot.set_velocity_world(info.vx_cmd, info.vy_cmd, info.omega_cmd, dt=cfg.DT)
            robot.step(cfg.DT)
            col, reason = env.check_robot_collision(robot.x, robot.y, robot.radius)
            if col:
                if reason == "static":
                    sc += 1
                else:
                    pc += 1
            if info.reached:
                reached = True
                break
        assert reached, f"Crowded nav failed leg {lbl}; pos={robot.position}"
    assert sc == 0 and pc == 0, f"Crowded collisions: static={sc}, ped={pc}"
    return f"PASS ({spawned_extra} customers + 2 staff: 0 parked pass-throughs, B7->VIP1->P1 in {t:.1f}s with 0 cols)"


if __name__ == "__main__":
    tests = [
        ("1. Kinematics, Geometry & LiDAR Bounds", test_1_kinematics_and_geometry),
        ("2. Sensor Isolation AST Audit", test_2_sensor_isolation_ast),
        ("3. Floorplan (17 tables / 102 seats / 5 charging bays) & A*/Dijkstra", test_3_hoian_floorplan_and_global_planners),
        ("4. Real-Time LiDAR Occupancy Grid (Log-Odds + Bresenham)", test_4_lidar_occupancy_grid_math),
        ("5. Customer Lifecycle (enter -> sit -> call robot -> leave)", test_5_seated_customer_lifecycle),
        ("6. Edge Case: Multi-Zone, VIP 1/2, Patio P1/P3, Docks & Accel Bounds", test_6_edge_multizone_vip_patio_and_docks),
        ("7. Edge Case: Head-On Pedestrian (LiDAR-only)", test_7_edge_head_on_pedestrian),
        ("8. Edge Case: 90-deg Crossing Pedestrian (Dijkstra+DWA)", test_8_edge_crossing_pedestrian),
        ("9. Edge Case: Blocked Aisle Re-planning (>2s)", test_9_edge_blocked_aisle_replanning),
        ("10. Edge Case: Unreachable Kitchen & Wall Click Safety", test_10_ux_click_edge_cases),
        ("11. Stress Test: Busy Restaurant (VIP 1 + Patio P1) + LiDAR Map", test_11_busy_stress_and_fps),
        ("12. Solid Bar Stools, Reception Benches & VIP/Patio Corners", test_12_solid_furniture_and_vip_patio_corners),
        ("13. Crowded Rush: Priority Human-Yield & Zero Pass-Through", test_13_crowded_human_yield_and_zero_passthrough),
    ]
    print(f"Loại robot: {cfg.ROBOT_KIND_TEXT[cfg.ROBOT_KIND]}\n")
    failed = 0
    for name, fn in tests:
        try:
            msg = fn()
            print(f"[OK]   {name}: {msg}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    print(f"\nSUMMARY: {len(tests) - failed}/{len(tests)} PASSED")
    sys.exit(1 if failed else 0)
