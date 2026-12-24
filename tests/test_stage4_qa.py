"""
tests/test_stage4_qa.py — Automated Verification Suite for Stage 4 Finalization & User Polish Requests.

Verifies:
  1. Auto <-> Manual Mode Switching & Non-Sticky Wall/Pedestrian Driving (DIFF & OMNI, V_d bounds,
     in-place rotation against wall, automatic return/dock charging upon MANUAL -> AUTO, 0 collisions)
  2. VIP 15-20 Guest Banquet Parties & Strict VIP Seating Rules (1-4 guests NEVER sit in 20-seat VIP;
     15-20 VIP delegation streams smoothly via door buffer & wave-metering with 0 corridor deadlock!)
  3. Unified [+ Thêm Khách] Arrival Mixer (`spawn_mixed_arrival`) + Cleaned Sidebar (removed 6 clutter
     buttons, 0 overlap across all buttons & floating popup)
  4. Floating On-Table Menu Popup (opens beside clicked table, flips cleanly at right/Patio edge & under
     2.0x zoom, clicking dish places exact order & auto-closes, clicking outside closes cleanly)
  5. Startup R1-R5 Configurator Modal (individual DIFF/OMNI choice + presets + Start CTA, 0 overlap)
  6. Stage 4 Controlled BTL Benchmark (`benchmark_report.py`): A* vs Dijkstra & Diff vs Omni —
     A* expands strictly fewer nodes than Dijkstra, 0 truth collisions across all 4 scenarios,
     CSV datasets & high-DPI matplotlib PNG charts created cleanly!
  7. Live Session Export (`[E] Xuất BTL`) + AST Sensor Isolation Check across all modules
  8. Pre-Service Initial Full-Map Odometry + LiDAR Scan (both DIFF & OMNI): blank 0% start,
     encoder Odometry dead-reckoning, 19/19 tour completion, >=98% scannable map built, 0 collisions,
     UI mapping button hit-test & map preserved cleanly upon opening SERVICE!
"""

import ast
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from benchmark_report import export_live_session_report, run_btl_benchmark
from costmap import GlobalCostmap
from dispatcher import OrderDispatcher
from environment import RestaurantEnvironment
from fleet import FleetManager
from kinematics import DifferentialRobot, OmniRobot
from odometry_mapper import InitialMapScanner
from orders import OrderManager


def test_1_auto_manual_switching_and_wall_rotation():
    env = RestaurantEnvironment(0, 0, seed=71, package_a_antijam=True)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5, algorithm="A*")
    fleet.agents[1].set_robot_type(cfg.ROBOT_TYPE_OMNI)

    # 1. Switch R1 (DIFF) to MANUAL, drive into hall, touch wall & verify in-place rotation works within V_d!
    fleet.select_robot(0)
    m_mode, msg1 = fleet.toggle_selected_mode(sim_time=0.0)
    assert m_mode == "MANUAL" and "MANUAL" in msg1
    r1 = fleet.agents[0]
    r1.robot.reset(17.75, 14.55, math.pi / 2.0)  # Very close to Pass Counter
    t = 0.0
    th0 = r1.robot.theta
    max_a, max_dw = 0.0, 0.0
    for _ in range(25):
        t += cfg.DT
        pv, pw = r1.robot.v, r1.robot.omega
        # Drive forward + turn left simultaneously against wall -> MUST rotate away cleanly without sticking!
        fleet.step(cfg.DT, t, manual_cmd=(cfg.MANUAL_V_SPEED, cfg.MANUAL_W_SPEED))
        max_a = max(max_a, abs(r1.robot.v - pv) / cfg.DT)
        max_dw = max(max_dw, abs(r1.robot.omega - pw) / cfg.DT)
    assert abs(r1.robot.theta - th0) > 0.40, "Robot froze rotation when grazing wall in MANUAL!"
    assert max_a <= cfg.ROBOT_MAX_ACCEL + 1e-5 and max_dw <= cfg.ROBOT_MAX_DYAW_RATE + 1e-5
    assert not env.check_robot_collision(r1.robot.x, r1.robot.y, r1.robot.radius, include_pedestrians=False)[0]

    # 2. Place R1 out in the middle of Main Dining (13.75, 7.85) -> toggle MANUAL -> AUTO -> MUST auto-return!
    r1.robot.reset(13.75, 7.85, 0.0)
    a_mode, msg2 = fleet.toggle_selected_mode(sim_time=t)
    assert a_mode == "AUTO" and r1.state == "RETURNING", f"Expected auto-return on MANUAL->AUTO, got {r1.state} ({msg2})"
    assert r1.navigator.goal is not None

    # 3. Park R2 (OMNI) on its home dock S2 at 60% battery in MANUAL -> toggle MANUAL -> AUTO -> MUST resume CHARGING!
    fleet.select_robot(1)
    r2 = fleet.agents[1]
    fleet.toggle_selected_mode(sim_time=t)  # AUTO -> MANUAL
    r2.robot.reset(r2.home_dock_xy[0], r2.home_dock_xy[1], -math.pi / 2.0)
    r2.robot.battery_pct = 60.0
    a2_mode, _ = fleet.toggle_selected_mode(sim_time=t)  # MANUAL -> AUTO
    assert a2_mode == "AUTO" and r2.state == "CHARGING" and r2.robot.is_charging, f"Expected CHARGING on dock, got {r2.state}"

    # 4. Verify R1 parked at 0.37m from wall (inside 0.50m C-space) recovers cleanly when switched to AUTO!
    fleet.select_robot(0)
    fleet.toggle_selected_mode(sim_time=t)  # -> MANUAL
    r1.robot.reset(17.75, 14.66, -math.pi / 2.0)  # 0.39 m from Pass Counter bottom (y=15.05) -> inside 0.50m C-space!
    fleet.toggle_selected_mode(sim_time=t)  # -> AUTO
    ok_nav, _ = r1.send_to_point(env.get_table_by_label("B7").service_point, sim_time=t)
    assert ok_nav, "Failed to plan from close-to-wall Manual pose!"
    for _ in range(360):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        if r1.state == "IDLE":
            break
    assert r1.state == "IDLE" and fleet.total_collisions() == 0
    return f"PASS (Wall-turn OK, MANUAL->AUTO resumes RETURNING/CHARGING, close-wall 0.39m recovery OK, 0 cols)"


def test_2_vip_15_to_20_banquet_and_no_solo_in_vip():
    env = RestaurantEnvironment(0, 0, seed=88, package_a_antijam=True)
    # 1. Spawn 12 solo customers and 8 regular groups (2-4) -> ZERO of them may EVER be seated in VIP 1 or VIP 2!
    for _ in range(12):
        p, _ = env.spawn_solo_customer(at_entrance=False, enforce_user_limit=False)
        assert p is not None and p.assigned_table not in ("VIP 1", "VIP 2"), f"Solo seated in VIP: {p.assigned_table}!"
    for sz in (2, 3, 4, 2, 3, 4):
        grp, _ = env.spawn_customer_group(group_size=sz, at_entrance=False, enforce_user_limit=False)
        assert grp and all(p.assigned_table not in ("VIP 1", "VIP 2") for p in grp), (
            f"Small group ({sz}) seated in VIP: {grp[0].assigned_table}!"
        )
    assert env.has_empty_vip_room()

    # 2. Spawn a VIP Banquet Party at Entrance -> MUST be 15..20 guests, seated together in VIP 1/2, queue <= 12!
    env2 = RestaurantEnvironment(0, 2, seed=89, package_a_antijam=True)
    gcm = GlobalCostmap(env2.width, env2.height, env2.static_aabbs)
    fleet = FleetManager(env2, gcm, num_robots=5, algorithm="A*")
    om = OrderManager()
    disp = OrderDispatcher(env2, fleet, om, auto_chef=True, auto_sim=False)

    created, msg = env2.spawn_vip_group(group_size=None, at_entrance=True, robot_positions=fleet.get_robot_positions(), enforce_user_limit=True)
    assert created and "Đoàn VIP" in msg
    vip_size = created[0].group_size
    vip_tbl = created[0].assigned_table
    assert cfg.VIP_MIN_GROUP_SIZE <= vip_size <= cfg.VIP_MAX_GROUP_SIZE, f"Invalid VIP group size: {vip_size}"
    assert vip_tbl in ("VIP 1", "VIP 2")
    assert len(created) + env2.get_pending_door_count() == vip_size
    assert env2.get_queued_customer_count() <= cfg.USER_MAX_QUEUE_CUSTOMERS

    # Run simulation until all 15-20 VIP guests sit down and their VIP banquet order is delivered!
    t = 0.0
    max_q = 0
    for _ in range(2000):  # up to 100 s
        t += cfg.DT
        fleet.step(cfg.DT, t, pending_orders=len(om.get_queued_orders()))
        disp.step(cfg.DT, t)
        max_q = max(max_q, env2.get_queued_customer_count())
        if env2.get_table_seated_count(vip_tbl) == vip_size and om.completed_count >= 1:
            break

    seated_vip = env2.get_table_seated_count(vip_tbl)
    assert seated_vip >= cfg.VIP_MIN_GROUP_SIZE, f"Only {seated_vip}/{vip_size} VIP guests seated in {vip_tbl}!"
    assert max_q <= cfg.USER_MAX_QUEUE_CUSTOMERS, f"VIP wave overflowed 12-slot queue: {max_q}"
    assert om.completed_count >= 1, "VIP Banquet order was not delivered!"
    assert fleet.total_collisions() == 0 and fleet.robot_robot_collision_count == 0
    return (
        f"PASS (0 small groups in VIP; VIP party {seated_vip}/{vip_size} seated in {vip_tbl} "
        f"[queue<={max_q}/12], banquet delivered in {t:.1f}s, 0 cols)"
    )


def test_3_unified_arrival_and_floating_table_menu_popup():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from ui_pygame import Stage3PygameUI

    env = RestaurantEnvironment(0, 2, seed=91, package_a_antijam=True)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5, algorithm="A*")
    om = OrderManager()
    disp = OrderDispatcher(env, fleet, om, auto_chef=False)
    ui = Stage3PygameUI(env)

    # 1. Verify unified spawn_mixed_arrival produces solo, regular group & VIP party over multiple spawns
    saw_vip, saw_reg = False, False
    for _ in range(18):
        env.user_spawn_cooldown_s = 0.0
        env.reset_people(num_customers=0, num_walkers=0)
        grp, _ = env.spawn_mixed_arrival(at_entrance=True, enforce_user_limit=True)
        if grp:
            if grp[0].group_size >= cfg.VIP_MIN_GROUP_SIZE:
                saw_vip = True
            else:
                saw_reg = True
        if saw_vip and saw_reg:
            break
    assert saw_vip and saw_reg, f"spawn_mixed_arrival missing diversity: saw_vip={saw_vip}, saw_reg={saw_reg}"

    # 2. Open Table Menu Popup on Patio P2 (far right edge!) & VIP 1 (top left!) at BOTH 1.0x and 2.0x zoom!
    for zoom_val in (1.0, 2.0):
        ui.reset_map_zoom()
        if zoom_val > 1.0:
            ui.adjust_map_zoom(zoom_val)
        for lbl in ("P2", "VIP 1", "B7"):
            tbl = env.get_table_by_label(lbl)
            ui.open_table_menu(tbl)
            assert ui.active_menu_table is tbl and ui._table_menu_rect is not None
            r = ui._table_menu_rect
            assert 0 <= r.left and r.right <= cfg.MAP_PIXEL_W and 0 <= r.top and r.bottom <= cfg.MAP_PIXEL_H, (
                f"Popup clipped out of map for {lbl} @ {zoom_val}x: {r}"
            )
            ui.render_stage3(fleet, om, False, sim_time=1.0, fps=60.0)

    # 3. Click dish M7 inside popup -> MUST return ("order", tbl, M7) & auto-close popup!
    ui.reset_map_zoom()
    ui.close_table_menu()
    tbl_b7 = env.get_table_by_label("B7")
    ui.open_table_menu(tbl_b7)
    m7_rect = ui._table_menu_item_rects[6][1]
    act, out_tbl, out_item = ui.handle_table_menu_click(m7_rect.center)
    assert act == "order" and out_tbl is tbl_b7 and out_item.code == "M7"
    assert ui.active_menu_table is None, "Popup did not auto-close after placing dish order!"

    # 4. Open again & click outside -> MUST close cleanly!
    ui.open_table_menu(tbl_b7)
    act_out, _, _ = ui.handle_table_menu_click((5, 5))
    assert act_out == "outside" and ui.active_menu_table is None

    # 5. Verify cleaned sidebar buttons have ZERO overlap & exact requested layout
    for i, b1 in enumerate(ui.buttons):
        for j in range(i + 1, len(ui.buttons)):
            assert not b1.rect.colliderect(ui.buttons[j].rect), f"Sidebar overlap: {b1.key} vs {ui.buttons[j].key}"
    ui.quit()
    return f"PASS (Unified mixer VIP+Reg OK; Table Menu Popup non-clipping @1x/2x & M7 order click OK; {len(ui.buttons)} clean buttons)"


def test_4_btl_benchmark_and_live_export_charts():
    with tempfile.TemporaryDirectory() as tmp:
        out = run_btl_benchmark(output_dir=Path(tmp), seed=42)
        results = out["results"]
        assert len(results) == 4
        diff_a, diff_d, omni_a, omni_d = results

        for r in results:
            assert r.orders_completed == r.total_orders == 10, f"{r.algorithm}/{r.robot_type} only done {r.orders_completed}/10"
            assert r.collision_count == 0 and r.robot_robot_collisions == 0, f"Collision in {r.algorithm}/{r.robot_type}!"

        # Fundamental Course Property: A* expands strictly fewer nodes than Dijkstra on the exact same map!
        assert diff_a.avg_nodes_expanded < diff_d.avg_nodes_expanded * 0.60, (
            f"Expected A* nodes << Dijkstra! A*={diff_a.avg_nodes_expanded:.1f}, Dijkstra={diff_d.avg_nodes_expanded:.1f}"
        )
        assert omni_a.avg_nodes_expanded < omni_d.avg_nodes_expanded * 0.60

        for k in ("summary_csv", "detail_csv", "chart_astar_vs_dijkstra", "chart_diff_vs_omni"):
            p = Path(out[k])
            assert p.exists() and p.stat().st_size > 500, f"Missing/empty output {k}: {p}"

        # Also test fast live-session export ([E] Xuất BTL)
        env = RestaurantEnvironment(0, 0, seed=1)
        gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
        fleet = FleetManager(env, gcm, num_robots=5)
        om = OrderManager()
        csv_p, png_p = export_live_session_report(fleet, om, sim_time=12.5, output_dir=Path(tmp))
        assert csv_p.exists() and png_p.exists() and png_p.stat().st_size > 1000

        ratio = diff_d.avg_nodes_expanded / max(diff_a.avg_nodes_expanded, 1.0)
        return (
            f"PASS (All 4 scenarios 10/10 & 0 cols; A* {ratio:.2f}x fewer nodes than Dijkstra; "
            f"Diff A*={diff_a.completion_time_s:.1f}s vs Omni A*={omni_a.completion_time_s:.1f}s; CSV+PNG verified)"
        )


def test_5_full_ast_sensor_isolation_audit():
    for fname in ("planners.py", "costmap.py", "robot_agent.py", "orders.py", "odometry_mapper.py"):
        src = (ROOT / fname).read_text(encoding="utf-8")
        assert "Pedestrian" not in src, f"{fname} mentions Pedestrian!"
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "environment" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                assert "environment" not in (node.module or "")
    for fname in ("fleet.py", "dispatcher.py"):
        src = (ROOT / fname).read_text(encoding="utf-8")
        assert "env.pedestrians" not in src, f"{fname} accessed env.pedestrians!"
    return "PASS (All 7 core modules strictly honor LiDAR-only sensor isolation)"


def test_6_initial_odometry_full_map_scan_diff_and_omni():
    # 1. Zero-noise encoder Odometry math identity check (DIFF & OMNI) + zero stationary drift
    d_bot = DifferentialRobot(x=2.0, y=3.0, theta=0.25, odom_noise_rel=0.0)
    d_bot.reset_odometry(2.0, 3.0, 0.25)
    d_bot.set_velocity_vw(0.0, 0.0)
    d_bot.step(cfg.DT)
    assert d_bot.odom_error_m == 0.0, "Stationary DIFF robot drifted in Odometry!"
    for _ in range(40):
        d_bot.set_velocity_vw(0.8, 0.45, dt=cfg.DT)
        d_bot.step(cfg.DT)
    assert d_bot.odom_error_m < 0.02, f"Zero-noise DIFF odometry mismatch: {d_bot.odom_error_m:.4f} m"

    o_bot = OmniRobot(x=2.0, y=3.0, theta=0.25, odom_noise_rel=0.0)
    o_bot.reset_odometry(2.0, 3.0, 0.25)
    o_bot.set_velocity_omni(0.0, 0.0, 0.0)
    o_bot.step(cfg.DT)
    assert o_bot.odom_error_m == 0.0, "Stationary OMNI robot drifted in Odometry!"
    for _ in range(40):
        o_bot.set_velocity_omni(0.6, -0.4, 0.5, dt=cfg.DT)
        o_bot.step(cfg.DT)
    assert o_bot.odom_error_m < 0.02, f"Zero-noise OMNI odometry mismatch: {o_bot.odom_error_m:.4f} m"

    # 2. Full 19-waypoint restaurant mapping tour for BOTH R1 DIFF and R1 OMNI
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from ui_pygame import Stage3PygameUI

    summary_parts = []
    for rtype in (cfg.ROBOT_TYPE_DIFF, cfg.ROBOT_TYPE_OMNI):
        env = RestaurantEnvironment(0, 0, seed=cfg.DEFAULT_ENV_SEED, package_a_antijam=True)
        gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
        fleet = FleetManager(env, gcm, num_robots=5, algorithm="A*")
        fleet.agents[0].set_robot_type(rtype)
        scanner = InitialMapScanner(fleet.agents[0], fleet.occ_grid)
        scanner.reset_to_wait()
        assert scanner.phase == InitialMapScanner.WAIT_FOR_SCAN
        assert fleet.occ_grid.get_explored_cells() == 0

        if rtype == cfg.ROBOT_TYPE_DIFF:
            # Verify UI Wait button render & hit-test before scan starts
            ui = Stage3PygameUI(env)
            om = OrderManager()
            ui.render_stage3(fleet, om, True, sim_time=0.0, fps=60.0, auto_sim=False, scanner=scanner)
            assert "start_scan" in ui._mapping_hit_rects and "skip_scan" in ui._mapping_hit_rects
            assert ui.hit_test_mapping_button(ui._mapping_hit_rects["start_scan"].center) == "start_scan"
        else:
            ui = None

        scanner.start_scan(sim_time=0.0)
        peers = np.array(fleet.get_robot_circles(exclude_idx=0), dtype=np.float64)
        t = 0.0
        cols = 0
        for _ in range(7000):  # up to 350 s sim-time ceiling
            t += cfg.DT
            scanner.step_scan_tick(cfg.DT, t, env.static_aabbs, peer_circles=peers)
            r = fleet.agents[0].robot
            if env.check_robot_collision(r.x, r.y, r.radius, include_pedestrians=False)[0]:
                cols += 1
            if scanner.phase == InitialMapScanner.SCAN_COMPLETE:
                break

        cells = fleet.occ_grid.get_explored_cells()
        cov = scanner.coverage_pct
        err_m = fleet.agents[0].robot.odom_error_m
        assert scanner.phase == InitialMapScanner.SCAN_COMPLETE, f"{rtype} failed to finish 19-leg tour (wp={scanner.wp_idx})"
        assert cols == 0, f"{rtype} collided {cols} times during initial map scan!"
        assert cov >= 98.0 and cells >= 5950, f"{rtype} map coverage too low: {cov:.1f}% ({cells} cells)"
        assert err_m < 0.35, f"{rtype} Odometry drift too high: {err_m:.3f} m"

        if ui is not None:
            scanner.pure_map_view = True
            ui.render_stage3(fleet, om, True, sim_time=t, fps=60.0, auto_sim=False, scanner=scanner)
            assert ui.hit_test_mapping_button(ui._mapping_hit_rects["start_service"].center) == "start_service"
            ui.quit()

        # Transition to SERVICE must keep 100% of built map cells & refill R1 battery
        scanner.complete_and_open_service()
        assert scanner.phase == InitialMapScanner.SERVICE
        assert fleet.occ_grid.get_explored_cells() == cells
        assert fleet.agents[0].robot.battery_pct == cfg.BATTERY_MAX
        summary_parts.append(f"{rtype}:{cov:.1f}%({cells}c,err={err_m:.2f}m,0col)")

    return "PASS (" + " | ".join(summary_parts) + ")"


if __name__ == "__main__":
    tests = [
        ("1. Auto <-> Manual Mode Switching & Non-Sticky Wall Driving", test_1_auto_manual_switching_and_wall_rotation),
        ("2. VIP 15-20 Banquet Parties & Zero Solo Guests in VIP", test_2_vip_15_to_20_banquet_and_no_solo_in_vip),
        ("3. Unified [+ Thêm Khách] & Floating On-Table Menu Popup", test_3_unified_arrival_and_floating_table_menu_popup),
        ("4. Stage 4 BTL Benchmark (A* vs Dijkstra, Diff vs Omni) & Charts", test_4_btl_benchmark_and_live_export_charts),
        ("5. Full Codebase AST Sensor Isolation Audit", test_5_full_ast_sensor_isolation_audit),
        ("6. Pre-Service Initial Full-Map Odometry + LiDAR Scan (DIFF & OMNI)", test_6_initial_odometry_full_map_scan_diff_and_omni),
    ]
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
