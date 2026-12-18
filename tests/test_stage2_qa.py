"""
tests/test_stage2_qa.py — Automated Headless Verification Suite for Stage 2 (5-Robot Fleet).

Verifies:
  1. AST Sensor Isolation Audit across planners.py, costmap.py, robot_agent.py & fleet.py
  2. 5-Robot Initialization (R1-R5), Dedicated Docks (S1-S5) & LiDAR Peer Robot Detection
  3. Multi-Robot Priority Hierarchy (Emergency Batt 5 > VIP/Manual 4 > Regular 3 > Pickup 2 > Empty 1 > Idle 0)
  4. Narrow-Aisle Head-On Multi-Robot Conflict (Carrying VIP R1 vs Returning Empty R2 -> 0 cols)
  5. Mode MANUAL Keyboard Driving (slew limits, wall anti-tunneling) while R2-R5 run AUTO concurrently
  6. Mode AUTO Full Serving Round-Trip (Kitchen Pickup -> Loading -> Delivering -> Serving -> Return)
  7. Low-Battery (<=20%) Alert + Auto-Recharge to >=90% at Dedicated Dock + Critical (<=10%) Emergency Abort
  8. Hot A* <-> Dijkstra Switching across all 5 active robots without freezing
  9. Full 5-Robot Simultaneous Busy Stress Test (VIP 1, VIP 2, Patio P1, B5, B9 + 12 customers + 2 staff)
 10. Stage 2 Pygame UI Render FPS, Robot Click Selection & Button Ergonomics
"""

import ast
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import config as cfg
from costmap import GlobalCostmap
from environment import RestaurantEnvironment
from fleet import FleetManager


def test_1_stage2_sensor_isolation():
    for fname in ("planners.py", "costmap.py", "robot_agent.py"):
        src = (ROOT / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "environment" not in alias.name, f"{fname} imports environment!"
            elif isinstance(node, ast.ImportFrom):
                assert "environment" not in (node.module or ""), f"{fname} imports from environment!"
        assert "Pedestrian" not in src, f"{fname} references Pedestrian!"

    # fleet.py may import RestaurantEnvironment ONLY for LiDAR scanning, collision auditing & stepping people,
    # NEVER accessing env.pedestrians inside _compute_priority_overrides or planners!
    fleet_src = (ROOT / "fleet.py").read_text(encoding="utf-8")
    assert "env.pedestrians" not in fleet_src, "fleet.py must never read env.pedestrians directly!"
    return "PASS (planners/costmap/robot_agent 0 env imports; fleet.py never reads env.pedestrians)"


def test_2_fleet_init_and_lidar_peer_detection():
    # 20 seeds startup collision-free check
    for sd in range(20):
        env = RestaurantEnvironment(5, 2, seed=sd, initial_robot_positions=[p[:2] for p in cfg.FLEET_START_POSES])
        gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
        fleet = FleetManager(env, gcm, num_robots=5)
        assert len(fleet.agents) == 5
        for i, a in enumerate(fleet.agents):
            assert not env.check_robot_collision(a.robot.x, a.robot.y, a.robot.radius)[0], f"Seed {sd} {a.name} collided!"
            for j in range(i + 1, 5):
                b = fleet.agents[j]
                assert math.hypot(a.robot.x - b.robot.x, a.robot.y - b.robot.y) >= (a.robot.radius + b.robot.radius + 0.30)

    # Prove LiDAR straight-ahead beam (0 rad = middle index) physically detects a peer robot 1.5 m ahead
    env = RestaurantEnvironment(0, 0, seed=1)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=2)
    r1, r2 = fleet.agents[0], fleet.agents[1]
    r1.robot.reset(13.75, 7.85, 0.0)
    r2.robot.reset(22.35, 7.65, 0.0)  # far away
    fleet.refresh_all_lidars(force_map_update=True)
    fwd_idx = int(np.argmin(np.abs(r1.last_scan.angles_world)))
    far_fwd = float(r1.last_scan.ranges[fwd_idx])

    r2.robot.reset(15.25, 7.85, math.pi)  # 1.50 m directly ahead -> surface at 1.50 - 0.35 = 1.15 m
    fleet.refresh_all_lidars(force_map_update=True)
    near_fwd = float(r1.last_scan.ranges[fwd_idx])
    assert near_fwd < 1.25 and near_fwd < far_fwd - 1.5, f"LiDAR did not detect peer robot! far={far_fwd:.2f}, near={near_fwd:.2f}"
    return f"PASS (5 robots & S1-S5 collision-free across 20 seeds; LiDAR fwd beam detects peer at {near_fwd:.2f}m vs {far_fwd:.2f}m)"


def test_3_priority_hierarchy():
    env = RestaurantEnvironment(0, 0, seed=1)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5)
    r1, r2, r3, r4, r5 = fleet.agents

    r1.state = "GOING_TO_CHARGE"; r1.robot.battery_pct = 9.0
    r2.state = "DELIVERING"; r2.robot.carrying_food = True; r2.target_is_vip = True
    r3.state = "DELIVERING"; r3.robot.carrying_food = True; r3.target_is_vip = False
    r4.state = "TO_PICKUP"
    r5.state = "RETURNING"
    assert r1.get_priority() == 5 > r2.get_priority() == 4 > r3.get_priority() == 3 > r4.get_priority() == 2 > r5.get_priority() == 1

    r5.set_mode("MANUAL")
    assert r5.get_priority() == cfg.PRIORITY_MANUAL_ROBOT == 4
    return "PASS (Emergency 5 > VIP/Manual 4 > Regular 3 > Pickup 2 > Returning 1 > Idle 0)"


def test_4_head_on_multirobot_priority_conflict():
    env = RestaurantEnvironment(0, 0, seed=10)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=2)
    r1, r2 = fleet.agents[0], fleet.agents[1]

    # R1 carrying hot VIP dish (Priority 4) heading North along Left Boulevard
    r1.robot.reset(4.20, 6.20, math.pi / 2.0)
    r1.robot.carrying_food = True
    r1.target_is_vip = True
    r1.state = "DELIVERING"
    r1.target_table_label = "VIP 1"
    r1.target_table_xy = (4.20, 14.20)
    r1._plan_to((4.20, 14.20), sim_time=0.0)

    # R2 empty returning (Priority 1) heading South directly head-on along same boulevard!
    r2.robot.reset(4.20, 13.80, -math.pi / 2.0)
    r2.robot.carrying_food = False
    r2.state = "RETURNING"
    r2._plan_to((4.20, 5.80), sim_time=0.0)

    t = 0.0
    r2_yielded = False
    r1_done, r2_done = False, False
    for _ in range(700):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        if r2.last_yield_reason:
            r2_yielded = True
        if r1.state in ("SERVING", "RETURNING", "IDLE"):
            r1_done = True
        if r2.state == "IDLE":
            r2_done = True
        if r1_done and r2_done:
            break

    assert r1_done and r2_done, f"Deadlock! r1={r1.state}@{r1.robot.position}, r2={r2.state}@{r2.robot.position}"
    assert fleet.robot_robot_collision_count == 0, f"Robot-robot collision count={fleet.robot_robot_collision_count}!"
    assert fleet.total_collisions() == 0, f"Total collisions={fleet.total_collisions()}!"
    return f"PASS (VIP R1 & Empty R2 passed head-on in {t:.1f}s, R2 yielded={r2_yielded}, 0 R-R & 0 static cols)"


def test_5_manual_mode_and_concurrent_auto():
    env = RestaurantEnvironment(0, 0, seed=15)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5)

    # R1 switches to MANUAL; R2 gets an AUTO delivery to B7 concurrently!
    r1, r2 = fleet.agents[0], fleet.agents[1]
    r1.set_mode("MANUAL")
    r1.robot.reset(13.75, 7.85, 0.0)
    ok, _ = r2.assign_table_delivery(env.get_table_by_label("B7"), env.kitchen_pickup, sim_time=0.0)
    assert ok

    t, max_a, max_dw = 0.0, 0.0, 0.0
    # Drive R1 straight forward for 0.8 s, then turn left for 0.8 s, verifying strict 1-step V_d slew bounds
    for step in range(32):
        t += cfg.DT
        pv, pw = r1.robot.v, r1.robot.omega
        cmd = (cfg.MANUAL_V_SPEED, 0.0) if step < 16 else (0.5, cfg.MANUAL_W_SPEED)
        fleet.step(cfg.DT, t, manual_cmd=cmd)
        max_a = max(max_a, abs(r1.robot.v - pv) / cfg.DT)
        max_dw = max(max_dw, abs(r1.robot.omega - pw) / cfg.DT)
    assert max_a <= cfg.ROBOT_MAX_ACCEL + 1e-5 and max_dw <= cfg.ROBOT_MAX_DYAW_RATE + 1e-5
    assert r1.robot.x > 14.20 and r1.robot.theta > 0.30

    # Drive R1 from open apron straight North into Pass Counter -> must brake cleanly in V_d without tunneling or trail corruption!
    r1.robot.reset(17.75, 14.35, math.pi / 2.0)
    for _ in range(40):
        t += cfg.DT
        pv, pw = r1.robot.v, r1.robot.omega
        fleet.step(cfg.DT, t, manual_cmd=(cfg.MANUAL_V_SPEED, 0.0))
        max_a = max(max_a, abs(r1.robot.v - pv) / cfg.DT)
        max_dw = max(max_dw, abs(r1.robot.omega - pw) / cfg.DT)
    assert not env.check_robot_collision(r1.robot.x, r1.robot.y, r1.robot.radius, include_pedestrians=False)[0]
    assert not any(env.check_robot_collision(tx, ty, r1.robot.radius, include_pedestrians=False)[0] for tx, ty in r1.robot.trail)
    assert max_a <= cfg.ROBOT_MAX_ACCEL + 1e-5 and max_dw <= cfg.ROBOT_MAX_DYAW_RATE + 1e-5
    assert r1.manual_contact_warn, "Expected wall contact warning in Manual mode!"

    # Also verify unreachable Kitchen click during active mission does NOT wipe R2's mission!
    prev_state, prev_goal = r2.state, r2.navigator.goal
    ok_bad, _ = r2.send_to_point((18.0, 17.5), sim_time=t)
    assert not ok_bad and r2.state == prev_state and r2.navigator.goal == prev_goal

    # Verify R2 kept moving autonomously while R1 was Manual!
    assert r2.logger.total_distance_m > 1.0, f"R2 did not move concurrently while R1 was Manual! dist={r2.logger.total_distance_m}"
    return f"PASS (Manual max|a|={max_a:.2f}, max|dw|={max_dw:.2f}, wall/trail guard + unreachable-click guard OK; R2 moved {r2.logger.total_distance_m:.1f}m AUTO)"


def test_6_auto_roundtrip_kitchen_table_return():
    env = RestaurantEnvironment(0, 0, seed=18)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=2)
    r1, r2 = fleet.agents[0], fleet.agents[1]

    assert r1.assign_table_delivery(env.get_table_by_label("VIP 1"), cfg.KITCHEN_WAIT_SLOTS[0], sim_time=0.0)[0]
    assert r2.assign_table_delivery(env.get_table_by_label("P1"), cfg.KITCHEN_WAIT_SLOTS[1], sim_time=0.0)[0]

    seen_carry = [False, False]
    t = 0.0
    for _ in range(1800):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        for i, a in enumerate((r1, r2)):
            if a.robot.carrying_food:
                seen_carry[i] = True
        if r1.deliveries_completed >= 1 and r2.deliveries_completed >= 1 and r1.state == "IDLE" and r2.state == "IDLE":
            break

    assert all(seen_carry), f"Expected carrying_food=True on both robots, got {seen_carry}"
    assert r1.deliveries_completed == 1 and r2.deliveries_completed == 1
    assert r1.state == "IDLE" and r2.state == "IDLE"
    assert fleet.total_collisions() == 0 and fleet.robot_robot_collision_count == 0
    return f"PASS (R1->VIP1 & R2->Patio P1 completed full Kitchen->Table->Return in {t:.1f}s, 0 cols)"


def test_7_low_battery_warning_and_auto_recharge():
    env = RestaurantEnvironment(0, 0, seed=20)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5)
    r1 = fleet.agents[0]
    r1.robot.reset(13.75, 7.85, 0.0)

    # 1. Trigger <= 20% test low battery
    msg = r1.trigger_test_low_battery(sim_time=0.0)
    assert "CẢNH BÁO PIN YẾU" in msg and r1.state == "GOING_TO_CHARGE"

    saw_alert, saw_charging = False, False
    t, max_a, max_dw = 0.0, 0.0, 0.0
    for _ in range(900):  # up to 45 s (drive to S1 + charge 18%->90% at 12%/s = 6 s)
        t += cfg.DT
        pv, pw = r1.robot.v, r1.robot.omega
        fleet.step(cfg.DT, t)
        max_a = max(max_a, abs(r1.robot.v - pv) / cfg.DT)
        max_dw = max(max_dw, abs(r1.robot.omega - pw) / cfg.DT)
        if fleet.active_alerts:
            saw_alert = True
        if r1.state == "CHARGING" and r1.robot.is_charging:
            saw_charging = True
        if saw_charging and r1.state == "IDLE" and r1.robot.battery_pct >= cfg.BATTERY_RESUME_LEVEL:
            break

    assert saw_alert and saw_charging
    assert max_a <= cfg.ROBOT_MAX_ACCEL + 1e-5 and max_dw <= cfg.ROBOT_MAX_DYAW_RATE + 1e-5, (
        f"Charging entry violated V_d! max|a|={max_a:.2f}, max|dw|={max_dw:.2f}"
    )
    assert r1.state == "IDLE" and r1.robot.battery_pct >= cfg.BATTERY_RESUME_LEVEL
    assert math.hypot(r1.robot.x - r1.home_dock_xy[0], r1.robot.y - r1.home_dock_xy[1]) <= cfg.DOCK_ARRIVAL_DIST
    assert fleet.total_collisions() == 0

    # 2. Verify <= 10% critical battery aborts active delivery immediately with Priority 5
    r2 = fleet.agents[1]
    r2.robot.reset(13.75, 7.85, 0.0)
    r2.state = "DELIVERING"; r2.robot.carrying_food = True
    r2.robot.battery_pct = 9.5
    c_msg = r2.check_and_trigger_auto_charge(sim_time=t)
    assert c_msg is not None and r2.state == "GOING_TO_CHARGE" and r2.get_priority() == cfg.PRIORITY_EMERGENCY_BATTERY

    # 3. Verify DELIVERING -> MANUAL -> [B] Pin 18% cleanly diverts to charger without getting stranded
    r3 = fleet.agents[2]
    r3.robot.reset(13.75, 7.85, 0.0)
    r3.state = "DELIVERING"; r3.robot.carrying_food = True
    r3.set_mode("MANUAL")
    m3 = r3.trigger_test_low_battery(sim_time=t)
    assert r3.state == "GOING_TO_CHARGE" and not r3.robot.carrying_food and "CẢNH BÁO" in m3
    return f"PASS (R1 18% alert -> S1 -> {r1.robot.battery_pct:.0f}% [max|a|={max_a:.2f}, max|dw|={max_dw:.2f}]; R2 <=10% P5 & R3 MANUAL->18% OK)"


def test_8_hot_planner_toggle_5_robots():
    env = RestaurantEnvironment(2, 1, seed=25, initial_robot_positions=[p[:2] for p in cfg.FLEET_START_POSES])
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5, algorithm="A*")
    fleet.dispatch_demo_5_robots(sim_time=0.0)

    t = 0.0
    for step in range(80):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        if step == 20:
            t0 = time.perf_counter()
            assert fleet.toggle_algorithm(t) == "Dijkstra"
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert dt_ms < 250.0, f"Dijkstra switch across 5 robots too slow: {dt_ms:.1f}ms"
        elif step == 50:
            assert fleet.toggle_algorithm(t) == "A*"
    assert all(a.navigator.algorithm == "A*" for a in fleet.agents)
    return "PASS (All 5 active robots toggled A* -> Dijkstra -> A* mid-flight without stall)"


def test_9_five_robot_simultaneous_busy_stress():
    env = RestaurantEnvironment(6, 2, seed=42, initial_robot_positions=[p[:2] for p in cfg.FLEET_START_POSES])
    for _ in range(6):
        env.spawn_random_customer(at_entrance=True, robot_positions=[p[:2] for p in cfg.FLEET_START_POSES])
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5, algorithm="A*")

    fleet.dispatch_demo_5_robots(sim_time=0.0)
    t = 0.0
    t0 = time.perf_counter()
    ticks = 0
    for _ in range(1600):  # up to 80 s simulated
        ticks += 1
        t += cfg.DT
        fleet.step(cfg.DT, t)
        if fleet.total_deliveries() >= 5:
            break
    compute_hz = ticks / max(time.perf_counter() - t0, 1e-6)
    explored = fleet.occ_grid.get_explored_ratio() * 100.0

    assert fleet.total_deliveries() >= 5, (
        f"Only {fleet.total_deliveries()}/5 delivered! states={[(a.name, a.state, round(a.robot.x,1), round(a.robot.y,1)) for a in fleet.agents]}"
    )
    assert fleet.robot_robot_collision_count == 0, f"Robot-robot collisions: {fleet.robot_robot_collision_count}"
    assert fleet.total_collisions() == 0, f"Fleet total collisions: {fleet.total_collisions()}"
    assert explored > 55.0, f"Collaborative LiDAR map explored only {explored:.1f}%"
    return (
        f"PASS (5/5 robots delivered VIP1+VIP2+P1+B5+B9 amid 12 customers + 2 staff in {t:.1f}s, "
        f"0 R-R & 0 static/ped cols, map={explored:.1f}%, compute={compute_hz:.0f} Hz)"
    )


def test_10_stage2_ui_render_fps_and_ergonomics():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from ui_pygame import Stage2PygameUI

    env = RestaurantEnvironment(6, 2, seed=42, initial_robot_positions=[p[:2] for p in cfg.FLEET_START_POSES])
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5, algorithm="A*")
    fleet.dispatch_demo_5_robots(sim_time=0.0)
    for k in range(30):
        fleet.step(cfg.DT, (k + 1) * cfg.DT)
    fleet.agents[2].trigger_test_low_battery(sim_time=1.5)
    fleet.step(cfg.DT, 1.55)

    ui = Stage2PygameUI(env)
    # Verify all buttons have zero pairwise overlap and stay inside side panel
    for i, b1 in enumerate(ui.buttons):
        assert b1.rect.left >= cfg.MAP_PIXEL_W and b1.rect.right <= cfg.WINDOW_WIDTH
        assert b1.rect.bottom <= ui._mini_map_rect.top
        for j in range(i + 1, len(ui.buttons)):
            assert not b1.rect.colliderect(ui.buttons[j].rect), f"Button overlap: {b1.key} vs {ui.buttons[j].key}"
    # Verify robot click hit-test works for all 5 robots
    for idx, a in enumerate(fleet.agents):
        assert fleet.hit_test_robot(a.robot.x, a.robot.y) == idx

    r0 = time.perf_counter()
    for _ in range(60):
        ui.render_fleet(fleet, fps=60.0)
    render_fps = 60.0 / max(time.perf_counter() - r0, 1e-6)
    ui.quit()

    assert render_fps >= 30.0
    return f"PASS ({len(ui.buttons)} UI buttons 0 overlap, 5/5 robots clickable, Stage 2 Pygame={render_fps:.1f} FPS)"


if __name__ == "__main__":
    tests = [
        ("1. Stage 2 AST Sensor Isolation Audit", test_1_stage2_sensor_isolation),
        ("2. 5-Robot Init (S1-S5) & LiDAR Peer Detection", test_2_fleet_init_and_lidar_peer_detection),
        ("3. Multi-Robot Priority Hierarchy", test_3_priority_hierarchy),
        ("4. Narrow-Aisle Head-On Conflict (VIP R1 vs Empty R2)", test_4_head_on_multirobot_priority_conflict),
        ("5. Mode MANUAL (WASD + Wall Guard) & Concurrent AUTO", test_5_manual_mode_and_concurrent_auto),
        ("6. Mode AUTO Full Round-Trip (Kitchen -> Table -> Return)", test_6_auto_roundtrip_kitchen_table_return),
        ("7. Low-Battery (<=20%) Alert, Auto-Recharge (>=90%) & Critical (<=10%)", test_7_low_battery_warning_and_auto_recharge),
        ("8. Hot A* <-> Dijkstra Switching (5 Active Robots)", test_8_hot_planner_toggle_5_robots),
        ("9. 5-Robot Simultaneous Busy Stress Test (VIP+Patio+Main+14 People)", test_9_five_robot_simultaneous_busy_stress),
        ("10. Stage 2 Pygame UI Render FPS & Ergonomics", test_10_stage2_ui_render_fps_and_ergonomics),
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
