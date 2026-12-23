"""
tests/test_stage3_qa.py — Automated Headless Verification Suite for Stage 3
(Menu, Pass Counter Chef Gate, VIP-First Queue & Dispatcher, Overdue Alert & Robot Apology).

Verifies:
  1. AST Sensor & UI Decoupling Audit (orders.py pure domain; planners/costmap/robot_agent isolated)
  2. Menu Cooking Timers & Strict Pass Counter Chef Gate (robots wait until Chef presses [C])
  3. VIP-First Order Queue & Dispatch Priority (VIP 1 & VIP 2 jump ahead of older regular/patio orders)
  4. Seated Customer Auto-Ordering Pipeline (exact ingestion, zero duplicate orders)
  5. Overdue SLA Alert (> 45 s, single-fire) & Automatic Robot Apology Speech Bubble on Late Delivery
  6. Fault-Tolerant Order Re-Queueing on Critical Battery (<= 10%) & MANUAL Mode Interruption
  7. End-to-End 5-Robot Full Kitchen-to-Table Multi-Zone Stress Test (VIP + Patio + Main + 10 People)
  8. Stage 3 Pygame UI (1350x680) Render FPS, Zero Button Overlap & On-Map Chef Button Hit-Test
"""

import ast
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from costmap import GlobalCostmap
from dispatcher import OrderDispatcher
from environment import RestaurantEnvironment
from fleet import FleetManager
from orders import OrderManager


def test_1_stage3_decoupling_and_isolation():
    # orders.py must never import pygame or environment
    ord_src = (ROOT / "orders.py").read_text(encoding="utf-8")
    tree = ast.parse(ord_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "pygame" not in alias.name and "environment" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "pygame" not in mod and "environment" not in mod

    # Planners / costmap / robot_agent still 100% sensor-isolated
    for fname in ("planners.py", "costmap.py", "robot_agent.py"):
        src = (ROOT / fname).read_text(encoding="utf-8")
        assert "Pedestrian" not in src
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "environment" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                assert "environment" not in (node.module or "")

    # dispatcher.py never touches env.pedestrians or passes ground-truth to planners
    disp_src = (ROOT / "dispatcher.py").read_text(encoding="utf-8")
    assert "env.pedestrians" not in disp_src and "pygame" not in disp_src
    return "PASS (orders.py pure domain; dispatcher/planners/costmap/robot_agent strictly isolated)"


def test_2_cooking_and_pass_counter_chef_gate():
    env = RestaurantEnvironment(0, 0, seed=1)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5)
    om = OrderManager()
    disp = OrderDispatcher(env, fleet, om, auto_chef=False)

    o_tea = disp.place_table_order(env.get_table_by_label("B1"), cfg.RESTAURANT_MENU[5], sim_time=0.0)   # M6: 2s, 35k
    o_cl = disp.place_table_order(env.get_table_by_label("B2"), cfg.RESTAURANT_MENU[0], sim_time=0.0)    # M1: 6s, 65k
    o_vip = disp.place_table_order(env.get_table_by_label("VIP 1"), cfg.RESTAURANT_MENU[6], sim_time=0.0) # M7: 12s, 480k
    assert o_tea.total_cost_vnd == 35000 and o_cl.total_cost_vnd == 65000 and o_vip.total_cost_vnd == 480000

    # Advance 3.0 s -> M6 finishes cooking (READY_ON_COUNTER); M1 & M7 still COOKING
    t = 0.0
    for _ in range(60):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
    assert o_tea.status == "READY_ON_COUNTER"
    assert o_cl.status == "COOKING" and o_vip.status == "COOKING"

    # Wait another 2.0 s WITHOUT Chef pressing [C] -> NO robot may be dispatched!
    for _ in range(40):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
    assert o_tea.status == "READY_ON_COUNTER"
    assert all(a.state == "IDLE" and a.active_order_id is None for a in fleet.agents), (
        "Robot dispatched BEFORE Chef pressed Pass Counter button!"
    )

    # Chef clicks [C] RA MON -> M6 moves to QUEUED_FOR_ROBOT -> robot immediately dispatched!
    cnt, _ = om.chef_release_ready_orders(sim_time=t)
    assert cnt == 1 and o_tea.status == "QUEUED_FOR_ROBOT"
    t += cfg.DT
    fleet.step(cfg.DT, t)
    disp.step(cfg.DT, t)
    assert o_tea.status == "ASSIGNED" and o_tea.assigned_robot_id is not None

    # Regression check: turning auto_chef OFF -> ON must release ALREADY-READY orders on Pass Counter!
    o_cl.cook_remaining_s = 0.05
    t += cfg.DT
    om.step_kitchen(cfg.DT, t, auto_chef=False)
    assert o_cl.status == "READY_ON_COUNTER"
    disp.auto_chef = True
    t += cfg.DT
    fleet.step(cfg.DT, t)
    disp.step(cfg.DT, t)
    assert o_cl.status in ("QUEUED_FOR_ROBOT", "ASSIGNED"), f"auto_chef OFF->ON stranded order: {o_cl.status}"
    return f"PASS (M6 held until Chef [C] -> R{o_tea.assigned_robot_id}; auto_chef OFF->ON released waiting M1)"


def test_3_vip_first_dispatch_priority():
    env = RestaurantEnvironment(0, 0, seed=2)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5)
    om = OrderManager()
    disp = OrderDispatcher(env, fleet, om, auto_chef=False)

    # Keep only 2 robots available (R1, R2); park R3-R5 in MANUAL
    for idx in (2, 3, 4):
        fleet.agents[idx].set_mode("MANUAL")

    # Place 3 regular/patio orders FIRST at t=0.0, then 2 VIP orders LATER at t=0.5!
    o_b1 = disp.place_table_order(env.get_table_by_label("B1"), cfg.RESTAURANT_MENU[5], sim_time=0.0)
    o_b5 = disp.place_table_order(env.get_table_by_label("B5"), cfg.RESTAURANT_MENU[5], sim_time=0.0)
    o_p1 = disp.place_table_order(env.get_table_by_label("P1"), cfg.RESTAURANT_MENU[5], sim_time=0.0)
    o_v2 = disp.place_table_order(env.get_table_by_label("VIP 2"), cfg.RESTAURANT_MENU[5], sim_time=0.5)
    o_v1 = disp.place_table_order(env.get_table_by_label("VIP 1"), cfg.RESTAURANT_MENU[5], sim_time=0.6)

    # Finish cooking all 5, then Chef releases all 5 at once!
    t = 0.0
    for _ in range(50):  # 2.5 s
        t += cfg.DT
        om.step_kitchen(cfg.DT, t, auto_chef=False)
    cnt, _ = om.chef_release_ready_orders(sim_time=t)
    assert cnt == 5

    # Verify queue ordering puts VIP 2 & VIP 1 strictly BEFORE B1, B5, P1
    q_labels = [o.table_label for o in om.get_queued_orders()]
    assert q_labels[:2] == ["VIP 2", "VIP 1"], f"Expected VIP first, got {q_labels}"

    # Single dispatch tick with 2 available robots MUST assign VIP 2 and VIP 1!
    disp.step(cfg.DT, t + cfg.DT)
    assert o_v2.status == "ASSIGNED" and o_v1.status == "ASSIGNED"
    assert o_b1.status == "QUEUED_FOR_ROBOT" and o_b5.status == "QUEUED_FOR_ROBOT" and o_p1.status == "QUEUED_FOR_ROBOT"
    return f"PASS (Queue order={q_labels}; 2 free robots dispatched strictly to VIP 2 & VIP 1 first)"


def test_4_seated_customer_auto_ordering_no_duplicates():
    env = RestaurantEnvironment(0, 0, seed=5)
    for _ in range(5):
        assert env.spawn_random_customer(at_entrance=True) is not None
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5)
    om = OrderManager()
    disp = OrderDispatcher(env, fleet, om, auto_chef=False)

    t = 0.0
    for _ in range(840):  # 42 s -> all 5 customers walk to chairs, sit & order
        t += cfg.DT
        env.step_pedestrians(cfg.DT, robot_circles=fleet.get_robot_circles())
        disp.step(cfg.DT, t)
        if len(om.orders) == 5:
            break

    assert len(om.orders) == 5, f"Expected 5 customer orders ingested, got {len(om.orders)}"
    # Step 20 more ticks and confirm zero duplicate ingestion
    for _ in range(20):
        t += cfg.DT
        disp.step(cfg.DT, t)
    assert len(om.orders) == 5
    return f"PASS (5/5 seated customers auto-created 5 exact menu orders in OrderManager, 0 duplicates)"


def test_5_overdue_sla_alert_and_robot_apology_bubble():
    env = RestaurantEnvironment(0, 0, seed=7)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=2)
    om = OrderManager()
    disp = OrderDispatcher(env, fleet, om, auto_chef=False)

    order = disp.place_table_order(env.get_table_by_label("B7"), cfg.RESTAURANT_MENU[0], sim_time=0.0)
    order.cook_remaining_s = 0.2

    # Advance 0.5 s until READY_ON_COUNTER, then age wait time > 45 s
    t = 0.0
    for _ in range(10):
        t += cfg.DT
        om.step_kitchen(cfg.DT, t, auto_chef=False)
    assert order.status == "READY_ON_COUNTER"

    # Regression: fast_forward_oldest_wait cycles distinct orders and marks is_overdue immediately with sim_time
    o_extra = disp.place_table_order(env.get_table_by_label("B1"), cfg.RESTAURANT_MENU[1], sim_time=t)
    aged1 = om.fast_forward_oldest_wait(cfg.ORDER_SLA_WARN_S + 2.0, sim_time=t)
    assert aged1 is order and order.is_overdue
    aged2 = om.fast_forward_oldest_wait(cfg.ORDER_SLA_WARN_S + 2.0, sim_time=t)
    assert aged2 is o_extra and o_extra.is_overdue
    del om.orders[o_extra.order_id]

    ev1 = om.step_kitchen(cfg.DT, t + cfg.DT, auto_chef=False)
    ev2 = om.step_kitchen(cfg.DT, t + 2 * cfg.DT, auto_chef=False)
    assert order.is_overdue and order.overdue_warned
    assert any("CẢNH BÁO ĐƠN TRỄ" in e for e in ev1), f"Missing SLA alert: {ev1}"
    assert not any("CẢNH BÁO ĐƠN TRỄ" in e for e in ev2), "SLA alert spammed on subsequent ticks!"

    # Chef releases overdue order -> robot delivers -> must send apology speech bubble!
    t += 2 * cfg.DT
    om.chef_release_ready_orders(sim_time=t)
    for _ in range(800):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
        if order.status == "COMPLETED":
            break

    assert order.status == "COMPLETED"
    assert order.apology_sent and "Xin lỗi" in order.apology_text
    assert len(om.speech_bubbles) == 1 and len(om.apology_log) == 1
    assert om.total_revenue_vnd == order.total_cost_vnd
    # Idempotency regression: calling complete_order twice must not double-count revenue or deliveries!
    om.complete_order(order, "R1", order.table_xy, t)
    assert om.completed_count == 1 and om.total_revenue_vnd == order.total_cost_vnd
    assert fleet.total_collisions() == 0
    return f"PASS (SLA >45s single-fire alert OK; delivered -> apology='{order.apology_text}', 0 cols)"


def test_6_fault_tolerant_requeue_on_critical_batt_and_manual():
    env = RestaurantEnvironment(0, 0, seed=9)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=3)
    om = OrderManager()
    disp = OrderDispatcher(env, fleet, om, auto_chef=True)

    order = disp.place_table_order(env.get_table_by_label("VIP 1"), cfg.RESTAURANT_MENU[6], sim_time=0.0)
    order.cook_remaining_s = 0.05

    t = 0.0
    # Step 2 ticks -> cooked, auto-released, and assigned to R1 (closest to Pickup!)
    for _ in range(3):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
    first_rid = order.assigned_robot_id
    assert order.status == "ASSIGNED" and first_rid is not None

    # Simulate critical battery <= 10% on first robot -> must abort to charger AND requeue -> 2nd robot picks up!
    first_agent = fleet.agents[first_rid - 1]
    first_agent.robot.battery_pct = 9.0
    for _ in range(3):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
    second_rid = order.assigned_robot_id
    assert first_agent.state in ("GOING_TO_CHARGE", "CHARGING")
    assert second_rid is not None and second_rid != first_rid, f"Order not reassigned after critical batt! rid={second_rid}"

    # Switch 2nd robot to MANUAL mid-delivery (carrying food!) -> must requeue & clear phantom tray!
    second_agent = fleet.agents[second_rid - 1]
    second_agent.state = "DELIVERING"
    second_agent.robot.carrying_food = True
    second_agent.set_mode("MANUAL", sim_time=t)
    for _ in range(2):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
    third_rid = order.assigned_robot_id
    assert not second_agent.robot.carrying_food, "Phantom dish remained after DELIVERING -> MANUAL abort!"
    assert third_rid is not None and third_rid not in (first_rid, second_rid), f"Order not reassigned after MANUAL! rid={third_rid}"

    # Standalone dispatcher.reset() regression: clears active_order_id on all agents!
    disp.reset()
    assert all(a.active_order_id is None for a in fleet.agents), "dispatcher.reset() left stale active_order_id!"
    return f"PASS (VIP 1 survived R{first_rid} crit-batt -> R{second_rid} MANUAL [0 phantom dish] -> R{third_rid}; reset clean)"


def test_7_end_to_end_5_robot_multizone_order_stress():
    env = RestaurantEnvironment(4, 2, seed=42, initial_robot_positions=[p[:2] for p in cfg.FLEET_START_POSES])
    for _ in range(4):
        env.spawn_random_customer(at_entrance=True, robot_positions=[p[:2] for p in cfg.FLEET_START_POSES])
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5, algorithm="A*")
    om = OrderManager()
    disp = OrderDispatcher(env, fleet, om, auto_chef=True)

    # Place 6 diverse orders (VIP 1, VIP 2, Patio P1, Patio P2, B5, B9)
    specs = [("B9", 0), ("B5", 1), ("P1", 5), ("P2", 3), ("VIP 2", 4), ("VIP 1", 6)]
    for lbl, m_idx in specs:
        o = disp.place_table_order(env.get_table_by_label(lbl), cfg.RESTAURANT_MENU[m_idx], sim_time=0.0)
        o.cook_remaining_s = 1.0  # fast cook for headless stress timing

    t = 0.0
    for _ in range(1800):  # up to 90 s simulated
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
        if om.completed_count >= 6:
            break

    assert om.completed_count >= 6, f"Only {om.completed_count}/6 orders completed!"
    assert om.total_revenue_vnd >= 500000
    assert fleet.robot_robot_collision_count == 0, f"R-R collisions: {fleet.robot_robot_collision_count}"
    assert fleet.total_collisions() == 0, f"Total collisions: {fleet.total_collisions()}"
    return (
        f"PASS ({om.completed_count} orders delivered [VIP+Patio+Main] amid 10 people in {t:.1f}s, "
        f"revenue={om.total_revenue_vnd:,}đ, 0 R-R & 0 static/ped cols)"
    )


def test_8_stage3_ui_fps_and_ergonomics():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from ui_pygame import Stage3PygameUI

    env = RestaurantEnvironment(6, 2, seed=42, initial_robot_positions=[p[:2] for p in cfg.FLEET_START_POSES])
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5, algorithm="A*")
    om = OrderManager()
    disp = OrderDispatcher(env, fleet, om, auto_chef=False)
    for lbl, idx in (("VIP 1", 6), ("VIP 2", 4), ("P1", 5), ("B7", 0), ("B5", 1)):
        o = disp.place_table_order(env.get_table_by_label(lbl), cfg.RESTAURANT_MENU[idx], sim_time=0.0)
        o.cook_remaining_s = 0.2
    for k in range(10):
        fleet.step(cfg.DT, (k + 1) * cfg.DT)
        disp.step(cfg.DT, (k + 1) * cfg.DT)
    om.fast_forward_oldest_wait(50.0)
    om.step_kitchen(cfg.DT, 0.55, auto_chef=False)

    ui = Stage3PygameUI(env)
    assert ui.screen.get_size() == (cfg.STAGE3_WINDOW_WIDTH, cfg.WINDOW_HEIGHT)

    # Verify all dashboard buttons have zero pairwise overlap & stay inside right panel
    for i, b1 in enumerate(ui.buttons):
        assert b1.rect.left >= cfg.MAP_PIXEL_W and b1.rect.right <= cfg.STAGE3_WINDOW_WIDTH
        for j in range(i + 1, len(ui.buttons)):
            assert not b1.rect.colliderect(ui.buttons[j].rect), f"Button overlap: {b1.key} vs {ui.buttons[j].key}"

    # Verify on-map Chef Button sits cleanly on QUAY RA MON & hit-tests
    assert ui.hit_test_chef_button(ui.chef_button_rect.center)
    assert ui.chef_button_rect.right < cfg.MAP_PIXEL_W

    # Verify key button labels avoid hotkey conflicts ([F] AutoBếp, clear [V] QĐ / [L] Tia / [M] Map)
    assert ui.show_selected_path is False, "Trajectories must be hidden by default until a robot is selected!"
    r0 = time.perf_counter()
    for _ in range(60):
        ui.render_stage3(fleet, om, disp.auto_chef, sim_time=0.55, fps=60.0)
    render_fps = 60.0 / max(time.perf_counter() - r0, 1e-6)
    btn_map = {b.key: b.label for b in ui.buttons}
    assert "toggle_mode" in btn_map and "add_customer" in btn_map and "export_report" in btn_map
    assert btn_map["toggle_path"] == "[V] QĐ"
    assert btn_map["toggle_lidar"] == "[L] Tia" and btn_map["toggle_map"] == "[M] Map"
    # Removed cluttered buttons per final UX cleanup
    for removed_k in ("chef_release", "toggle_autochef", "rem_customer", "test_low_batt", "toggle_kinematics", "add_solo"):
        assert removed_k not in btn_map, f"Removed button still present: {removed_k}"
    ui.quit()

    assert render_fps >= 30.0
    return f"PASS (1350x680, {len(ui.buttons)} buttons 0 overlap, paths hidden by default, Stage 3 Pygame={render_fps:.1f} FPS)"


def test_9_security_guard_queue_and_served_dishes():
    # Part A: Security Guard ("BAO VE") meters 10 rapid customers — zero doorway rush & holds for passing robot!
    env = RestaurantEnvironment(0, 0, seed=19)
    for _ in range(10):
        p = env.spawn_random_customer(at_entrance=True)
        assert p is not None and p.in_entrance_queue
    assert env.get_queued_customer_count() == 10

    # Hold gate closed when a robot is passing right in front of the entrance gate!
    env.step_pedestrians(cfg.DT, robot_circles=[(cfg.GUARD_GATE_EXIT_PT[0], cfg.GUARD_GATE_EXIT_PT[1], cfg.ROBOT_RADIUS)])
    assert env.guard_admitted_count == 0 and not env.guard_gate_open and env.guard_hold_reason == "Nhường Robot"

    # Once robot clears, Guard admits strictly 1 guest at a time and caps entry-zone & total active walkers!
    max_concurrent_entering = 0
    max_entry_zone = 0
    for _ in range(160):  # 8.0 s
        env.step_pedestrians(cfg.DT, robot_circles=[])
        active_ent = sum(1 for p in env.pedestrians if p.role == "CUSTOMER" and p.state == "ENTERING" and not p.in_entrance_queue)
        zone_ent = sum(
            1 for p in env.pedestrians
            if p.role == "CUSTOMER"
            and p.state == "ENTERING"
            and not p.in_entrance_queue
            and math.hypot(p.x - cfg.GUARD_GATE_EXIT_PT[0], p.y - cfg.GUARD_GATE_EXIT_PT[1]) <= cfg.GUARD_ENTRY_ZONE_RADIUS
        )
        max_concurrent_entering = max(max_concurrent_entering, active_ent)
        max_entry_zone = max(max_entry_zone, zone_ent)
    assert 1 <= env.guard_admitted_count <= 6, f"Guard failed to meter entries: admitted={env.guard_admitted_count}"
    assert max_entry_zone <= cfg.GUARD_MAX_ENTRY_ZONE_WALKERS, (
        f"Guard allowed front-hall flood: entry_zone={max_entry_zone} > {cfg.GUARD_MAX_ENTRY_ZONE_WALKERS}"
    )
    assert max_concurrent_entering <= cfg.GUARD_MAX_ACTIVE_ENTERING, (
        f"Guard allowed flood: active_entering={max_concurrent_entering} > {cfg.GUARD_MAX_ACTIVE_ENTERING}"
    )

    # Part B: Carried dish code on robot tray -> visibly plated on table after delivery!
    env2 = RestaurantEnvironment(0, 0, seed=20)
    gcm = GlobalCostmap(env2.width, env2.height, env2.static_aabbs)
    fleet = FleetManager(env2, gcm, num_robots=2)
    om = OrderManager()
    disp = OrderDispatcher(env2, fleet, om, auto_chef=True)
    order = disp.place_table_order(env2.get_table_by_label("B7"), cfg.RESTAURANT_MENU[6], sim_time=0.0)  # M7 VIP platter
    order.cook_remaining_s = 0.05
    saw_carried_m7 = False
    t = 0.0
    for _ in range(700):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
        if any(a.robot.carrying_food and a.carrying_dish_code == "M7" for a in fleet.agents):
            saw_carried_m7 = True
        if order.status == "COMPLETED":
            break
    assert saw_carried_m7, "Robot never carried dish code M7 during delivery!"
    assert order.status == "COMPLETED"
    assert "M7" in om.get_table_served_dishes("B7"), "Delivered dish M7 not plated on table B7!"
    assert all(a.carrying_dish_code is None for a in fleet.agents)
    return (
        f"PASS (Guard held for robot & metered 10 queued guests [entry_zone<={max_entry_zone}/{cfg.GUARD_MAX_ENTRY_ZONE_WALKERS}]; "
        f"M7 carried on robot -> plated on B7)"
    )


def test_10_customer_groups_shared_table_and_spawn_limits():
    env = RestaurantEnvironment(0, 0, seed=31)

    # 1. Spawn Group #1 (3 guests) -> all 3 MUST share 1 single table & stand in consecutive slots 0, 1, 2!
    g1, msg1 = env.spawn_customer_group(group_size=3, at_entrance=True, enforce_user_limit=True)
    assert len(g1) == 3, f"Expected 3 guests in Group 1: {msg1}"
    assert len({p.assigned_table for p in g1}) == 1, "Group 1 split across different tables!"
    assert len({p.assigned_seat_id for p in g1}) == 3, "Duplicate seats in Group 1!"
    assert [p.queue_slot_idx for p in g1] == [0, 1, 2], "Group 1 not queued consecutively!"

    # 2. Immediate spam click MUST be rejected by anti-spam cooldown (2.5 s)!
    g_spam, msg_spam = env.spawn_customer_group(group_size=3, at_entrance=True, enforce_user_limit=True)
    assert len(g_spam) == 0 and "Chờ" in msg_spam, f"Anti-spam cooldown failed: {msg_spam}"

    # 3. Advance cooldown -> fill queue up to USER_MAX_QUEUE_CUSTOMERS (12) & verify hard queue cap!
    env.user_spawn_cooldown_s = 0.0
    g2, _ = env.spawn_customer_group(group_size=3, at_entrance=True, enforce_user_limit=True)
    env.user_spawn_cooldown_s = 0.0
    g3, _ = env.spawn_customer_group(group_size=3, at_entrance=True, enforce_user_limit=True)
    env.user_spawn_cooldown_s = 0.0
    g4, _ = env.spawn_customer_group(group_size=3, at_entrance=True, enforce_user_limit=True)
    assert len(g2) == 3 and len(g3) == 3 and len(g4) == 3
    assert [p.queue_slot_idx for p in g2] == [3, 4, 5]
    assert env.get_queued_customer_count() == cfg.USER_MAX_QUEUE_CUSTOMERS == 12
    # 5th group MUST be refused (queue full 12/12)!
    env.user_spawn_cooldown_s = 0.0
    g5, msg5 = env.spawn_customer_group(group_size=2, at_entrance=True, enforce_user_limit=True)
    assert len(g5) == 0 and "kín" in msg5, f"Queue cap 12 not enforced: {msg5}"

    # 4. Security Guard admits Group #1 TOGETHER first (all 3 members of g1 before ANY member of g2)!
    admitted_order = []
    seen = set()
    for _ in range(180):  # 9.0 s
        env.step_pedestrians(cfg.DT, robot_circles=[])
        for p in env.pedestrians:
            if not p.in_entrance_queue and p.ped_id not in seen:
                seen.add(p.ped_id)
                admitted_order.append(p.group_id)
    assert len(admitted_order) >= 4, f"Too few admitted: {admitted_order}"
    assert admitted_order[:3] == [g1[0].group_id] * 3, f"Group 1 was not admitted together! order={admitted_order}"
    assert admitted_order[3] == g2[0].group_id, f"Group 2 did not follow Group 1! order={admitted_order}"

    # 5. All 3 members of Group 1 sit together at their shared table & place 1 consolidated 3-dish order!
    for _ in range(700):
        env.step_pedestrians(cfg.DT, robot_circles=[])
        if all(p.state == "SEATED" for p in g1):
            break
    assert all(p.state == "SEATED" for p in g1), "Group 1 failed to seat together!"
    g1_tbl = g1[0].assigned_table
    g1_orders = [o for o in env.pending_customer_orders if o.get("group_id") == g1[0].group_id]
    assert len(g1_orders) == 1 and len(g1_orders[0]["item_codes"]) == 3 and g1_orders[0]["table"] == g1_tbl
    return (
        f"PASS (Group #1 [3 guests -> {g1_tbl}] queued [0,1,2], admitted together [1,1,1->2], "
        f"seated & placed 1x 3-dish group order; cooldown + 12-cap enforced)"
    )


def test_11_solo_customer_autosim_and_corridor_antijam():
    # Part A: Solo random customer API (lighter 0.9s cooldown, 1-dish order, respects 12-guest queue cap!)
    env = RestaurantEnvironment(0, 0, seed=41)
    p1, msg1 = env.spawn_solo_customer(at_entrance=True, enforce_user_limit=True)
    assert p1 is not None and p1.group_size == 1 and "Khách lẻ" in msg1
    assert abs(env.user_spawn_cooldown_s - cfg.CUSTOMER_SOLO_SPAWN_COOLDOWN_S) < 1e-6
    p_spam, msg_spam = env.spawn_solo_customer(at_entrance=True, enforce_user_limit=True)
    assert p_spam is None and "Chờ" in msg_spam

    # Part B: Auto-Simulation mode ([U] AutoSim) spawns mixed groups + solo, enables Auto-Chef & delivers w/ 0 cols!
    env2 = RestaurantEnvironment(0, 2, seed=43, initial_robot_positions=[p[:2] for p in cfg.FLEET_START_POSES])
    gcm = GlobalCostmap(env2.width, env2.height, env2.static_aabbs)
    fleet = FleetManager(env2, gcm, num_robots=5, algorithm="A*")
    om = OrderManager()
    disp = OrderDispatcher(env2, fleet, om, auto_chef=False, auto_sim=False, auto_sim_seed=43)
    auto_msg = disp.set_auto_sim(True, sim_time=0.0)
    assert disp.auto_sim and disp.auto_chef and "BẬT" in auto_msg
    t = 0.0
    max_q_seen = 0
    for _ in range(900):  # 45.0 s autonomous operation
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
        max_q_seen = max(max_q_seen, env2.get_queued_customer_count())
    assert env2.get_active_customer_count() >= 4, "AutoSim failed to welcome customers!"
    assert max_q_seen <= cfg.USER_MAX_QUEUE_CUSTOMERS, f"AutoSim exceeded queue cap: {max_q_seen}"
    assert len(om.orders) >= 1, "AutoSim seated customers never generated any orders!"
    assert fleet.robot_robot_collision_count == 0 and fleet.total_collisions() == 0

    # Part C: Shared-Corridor Anti-Jam (3 robots + 4-guest group head-on in x=13.75 aisle -> 0 cols, 0 long deadlock!)
    env3 = RestaurantEnvironment(0, 0, seed=55, initial_robot_positions=[(13.75, 11.35), (13.75, 10.15), (13.75, 4.95)])
    fleet3 = FleetManager(env3, gcm, num_robots=3, algorithm="A*")
    fleet3.agents[0].robot.reset(13.75, 11.35, -math.pi / 2.0)
    fleet3.agents[1].robot.reset(13.75, 10.15, -math.pi / 2.0)
    fleet3.agents[2].robot.reset(13.75, 4.95, math.pi / 2.0)
    fleet3.agents[0].send_to_point(env3.get_table_by_label("B9").service_point, 0.0)
    fleet3.agents[1].send_to_point(env3.get_table_by_label("VIP 2").service_point, 0.0)
    fleet3.agents[2].send_to_point(cfg.KITCHEN_PICKUP_POINT, 0.0)
    grp, _ = env3.spawn_customer_group(4, at_entrance=False, robot_positions=fleet3.get_robot_positions(), enforce_user_limit=False)
    vip1_seats = env3.get_table_by_label("VIP 1").seats[:4]
    for idx_g, p in enumerate(grp):
        p.x, p.y = 13.75, 6.20 + idx_g * 0.65
        p.assigned_table = "VIP 1"
        p.seat_center = vip1_seats[idx_g].seat_center
        p.seat_approach = vip1_seats[idx_g].approach_point
        p.waypoints = env3._human_router.route((p.x, p.y), p.seat_approach)
        p.target = p.waypoints.pop(0) if p.waypoints else p.seat_approach
    t3 = 0.0
    max_stall = 0.0
    cur_st = [0.0, 0.0, 0.0]
    for _ in range(1100):  # up to 55 s
        t3 += cfg.DT
        fleet3.step(cfg.DT, t3)
        for i, a in enumerate(fleet3.agents):
            if a.is_moving_mission() and abs(a.robot.v) < 0.08:
                cur_st[i] += cfg.DT
                max_stall = max(max_stall, cur_st[i])
            else:
                cur_st[i] = 0.0
        if all(a.navigator.goal is None for a in fleet3.agents):
            break
    assert all(a.navigator.goal is None for a in fleet3.agents), "Shared corridor robots failed to clear jam!"
    assert fleet3.robot_robot_collision_count == 0 and fleet3.total_collisions() == 0
    assert max_stall < 4.5, f"Long corridor deadlock detected: max_stall={max_stall:.1f}s"
    return (
        f"PASS (Solo 0.9s cooldown OK; AutoSim welcomed {env2.get_active_customer_count()} guests & {len(om.orders)} orders "
        f"[0 cols]; 3-robot+4-guest shared aisle cleared in {t3:.1f}s, max_stall={max_stall:.1f}s, 0 cols)"
    )


if __name__ == "__main__":
    tests = [
        ("1. Stage 3 AST Decoupling & Sensor Isolation Audit", test_1_stage3_decoupling_and_isolation),
        ("2. Menu Cooking & Pass Counter Chef Gate Enforcement", test_2_cooking_and_pass_counter_chef_gate),
        ("3. VIP-First Order Queue & Dispatch Priority", test_3_vip_first_dispatch_priority),
        ("4. Seated Customer Auto-Ordering (0 Duplicates)", test_4_seated_customer_auto_ordering_no_duplicates),
        ("5. Overdue SLA Alert (>45s) & Robot Apology Speech Bubble", test_5_overdue_sla_alert_and_robot_apology_bubble),
        ("6. Fault-Tolerant Re-Queue (Critical Batt <=10% & MANUAL)", test_6_fault_tolerant_requeue_on_critical_batt_and_manual),
        ("7. End-to-End 5-Robot Multi-Zone Order Stress Test", test_7_end_to_end_5_robot_multizone_order_stress),
        ("8. Stage 3 Pygame UI (1350x680) Render FPS & Ergonomics", test_8_stage3_ui_fps_and_ergonomics),
        ("9. Security Guard Entrance Queue, Carried Dishes & Plated Table Dishes", test_9_security_guard_queue_and_served_dishes),
        ("10. Customer Groups (Shared Table, Serpentine Queue, Group Entry & Limits)", test_10_customer_groups_shared_table_and_spawn_limits),
        ("11. Solo Random, Auto-Simulation Mode & Shared-Corridor Anti-Jam", test_11_solo_customer_autosim_and_corridor_antijam),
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
