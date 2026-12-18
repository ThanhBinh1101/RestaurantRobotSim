"""
demo_optimized_preview.py — Temporary Interactive Preview Demo for Plan A Optimizations
(Packages 1 + 2 + 3: Anti-Deadlock Swept-Lane V2V, Corridor-Centered Smoothed A*/Dijkstra,
4-6x Faster DWA/LiDAR, Smart Kitchen Staging & Opportunistic Peak-Hour Charging).

Run from workspace root:
    .\\.venv\\Scripts\\python.exe RestaurantRobotSim\\demo_optimized_preview.py

Quick Stress-Test Hotkeys inside this Preview Demo:
  [F1] : 5-Robot Simultaneous Charging Rush into S1-S5 (verify 0 deadlock!)
  [F2] : Patio Archway 2v2 Side-by-Side Passing (verify swept-lane V2V!)
  [F3] : Peak-Hour Rush (3 Cohesive Groups in 3-Lane Queue + 8 Multi-Zone Orders + Auto-Chef)
  [F4] : Parked Manual Blocker in Bar Highway (verify fast reroute!)
  [F5] : Shared Corridor Anti-Jam Stress (3 Robots + 4-Guest Group Head-On in B7-B8 Aisle!)
  [F6] : Autonomous Restaurant Day Mode (Auto-Sim ON: Mixed Groups + Solo + Auto-Chef!)
  [1-5]: Click/select robot to toggle its smooth corridor-centered trajectory
  [U]  : Toggle Auto-Sim | [+] / [P]: Random Group | [O]: Random Solo Guest
  [G]  : Hot-switch A* <-> Dijkstra | [V] Toggle path | [F] Auto-Chef | [C] Chef Release
"""

from typing import Optional
import math
import sys
import pygame

import config as cfg
from costmap import GlobalCostmap
from dispatcher import OrderDispatcher
from environment import RestaurantEnvironment
from fleet import FleetManager
from orders import OrderManager, format_vnd
from ui_pygame import Stage3PygameUI


def _read_manual_keyboard() -> tuple:
    keys = pygame.key.get_pressed()
    fwd = keys[pygame.K_w] or keys[pygame.K_UP]
    rev = keys[pygame.K_s] or keys[pygame.K_DOWN]
    left = keys[pygame.K_a] or keys[pygame.K_LEFT]
    right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
    v_cmd = (cfg.MANUAL_V_SPEED if fwd else 0.0) if not (fwd and rev) else 0.0
    if rev and not fwd:
        v_cmd = cfg.MANUAL_V_REVERSE
    w_cmd = (cfg.MANUAL_W_SPEED if left else 0.0) - (cfg.MANUAL_W_SPEED if right else 0.0)
    return v_cmd, w_cmd


def run_demo_preview() -> None:
    initial_positions = [p[:2] for p in cfg.FLEET_START_POSES]
    env = RestaurantEnvironment(
        num_initial_customers=0,
        num_initial_walkers=2,
        seed=cfg.DEFAULT_ENV_SEED,
        initial_robot_positions=initial_positions,
    )
    global_costmap = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, global_costmap, num_robots=cfg.FLEET_TARGET_ROBOTS, algorithm="A*")
    order_manager = OrderManager()
    dispatcher = OrderDispatcher(env, fleet, order_manager, auto_chef=True)
    ui: Optional[Stage3PygameUI] = None

    try:
        ui = Stage3PygameUI(env)
        pygame.display.set_caption(
            "DEMO CHỐNG KẸT + AUTOSIM — [F1]Sạc | [F2]Patio | [F3]CaoĐiểm | [F4]ChắnBar | [F5]ChungLối | [F6]AutoSim"
        )
        sim_time = 0.0
        accumulator = 0.0
        toast_expire_time = 0.0
        running = True

        def show_toast(msg: str) -> None:
            nonlocal toast_expire_time
            assert ui is not None
            ui.toast_message = msg
            toast_expire_time = sim_time + 5.5

        def load_peak_rush(group_sizes: tuple = (3, 3, 2)) -> None:
            nonlocal sim_time, accumulator
            assert ui is not None
            sim_time = 0.0
            accumulator = 0.0
            ui.paused = False
            fleet.reset()
            dispatcher.reset()
            dispatcher.auto_chef = True
            env.reset_people(num_customers=0, num_walkers=2, robot_positions=fleet.get_robot_positions())
            total_spawned = 0
            for sz in group_sizes:
                grp, _ = env.spawn_customer_group(
                    group_size=sz,
                    at_entrance=True,
                    robot_positions=fleet.get_robot_positions(),
                    enforce_user_limit=False,
                )
                total_spawned += len(grp)
            for lbl, mi, ck in (
                ("VIP 1", 6, 1.0), ("VIP 2", 4, 1.2), ("P1", 5, 0.8),
                ("P2", 3, 1.5), ("B5", 1, 1.0), ("B9", 0, 1.4),
                ("B7", 2, 2.0), ("P3", 5, 2.2),
            ):
                o = dispatcher.place_table_order(env.get_table_by_label(lbl), cfg.RESTAURANT_MENU[mi], sim_time=0.0)
                o.cook_remaining_s = ck
            ui.invalidate_map_cache()
            show_toast(
                f"DEMO [F3]: {len(group_sizes)} nhóm ({total_spawned} khách xếp hàng 3 làn) + 8 đơn | [F1] Sạc | [F2] Patio | [F4] Bar"
            )

        def load_charging_rush() -> None:
            nonlocal sim_time, accumulator
            assert ui is not None
            sim_time = 0.0
            accumulator = 0.0
            ui.paused = False
            fleet.reset()
            dispatcher.reset()
            starts = [
                (13.7, 7.8, 0.0), (15.0, 11.4, 0.0), (17.7, 9.5, math.pi / 2.0),
                (10.0, 9.7, 0.0), (13.7, 4.7, math.pi / 2.0),
            ]
            for i, a in enumerate(fleet.agents):
                a.robot.reset(*starts[i])
                a.robot.battery_pct = 14.0 + i
                a.send_to_charge(0.0, reason="Test sạc đồng loạt")
            ui.show_selected_path = True
            ui.invalidate_map_cache()
            show_toast("DEMO [F1]: 5 Robot cùng về trạm sạc S1–S5 (kiểm tra 0 deadlock!)")

        def load_patio_2v2() -> None:
            nonlocal sim_time, accumulator
            assert ui is not None
            sim_time = 0.0
            accumulator = 0.0
            ui.paused = False
            fleet.reset()
            dispatcher.reset()
            env.reset_people(num_customers=0, num_walkers=0)
            fleet.agents[0].robot.reset(19.2, 7.5, 0.0)
            fleet.agents[1].robot.reset(18.0, 7.5, 0.0)
            fleet.agents[2].robot.reset(22.4, 7.6, math.pi)
            fleet.agents[3].robot.reset(22.4, 5.4, math.pi / 2.0)
            fleet.agents[0].robot.carrying_food = True
            fleet.agents[0].carrying_dish_code = "M7"
            fleet.agents[0].state = "DELIVERING"
            fleet.agents[0].target_table_label = "P1"
            fleet.agents[0].navigator.set_goal(fleet.agents[0].robot.position, env.get_table_by_label("P1").service_point, 0.0)
            fleet.agents[1].send_to_point(env.get_table_by_label("P3").service_point, 0.0)
            fleet.agents[2].send_to_point(cfg.KITCHEN_WAIT_SLOTS[0], 0.0)
            fleet.agents[3].send_to_point(cfg.KITCHEN_WAIT_SLOTS[1], 0.0)
            fleet.select_robot(0)
            ui.show_selected_path = True
            ui.invalidate_map_cache()
            show_toast("DEMO [F2]: Cổng Patio 2v2 đối đầu (kiểm tra đi song song 2 làn!)")

        def load_manual_blocker() -> None:
            nonlocal sim_time, accumulator
            assert ui is not None
            sim_time = 0.0
            accumulator = 0.0
            ui.paused = False
            fleet.reset()
            dispatcher.reset()
            env.reset_people(num_customers=0, num_walkers=0)
            fleet.agents[0].set_mode("MANUAL", 0.0)
            fleet.agents[0].robot.reset(13.60, 11.45, 0.0)
            fleet.agents[1].robot.reset(17.75, 14.15, -math.pi / 2.0)
            fleet.agents[1].send_to_point(env.get_table_by_label("VIP 1").service_point, 0.0)
            fleet.select_robot(1)
            ui.show_selected_path = True
            ui.invalidate_map_cache()
            show_toast("DEMO [F4]: R1 (MANUAL) đỗ chắn giữa hành lang Bar — R2 tự replan đi vòng tới VIP 1!")

        def load_shared_corridor_jam_test() -> None:
            nonlocal sim_time, accumulator
            assert ui is not None
            sim_time = 0.0
            accumulator = 0.0
            ui.paused = False
            fleet.reset()
            dispatcher.reset()
            dispatcher.auto_sim = False
            env.reset_people(num_customers=0, num_walkers=2, robot_positions=fleet.get_robot_positions())
            # 3 robots on the exact same vertical aisle (x=13.75) + 4-person group walking head-on!
            fleet.agents[0].robot.reset(13.75, 11.35, -math.pi / 2.0)
            fleet.agents[1].robot.reset(13.75, 10.15, -math.pi / 2.0)
            fleet.agents[2].robot.reset(13.75, 4.95, math.pi / 2.0)
            fleet.agents[0].send_to_point(env.get_table_by_label("B9").service_point, 0.0)
            fleet.agents[1].send_to_point(env.get_table_by_label("VIP 2").service_point, 0.0)
            fleet.agents[2].send_to_point(cfg.KITCHEN_PICKUP_POINT, 0.0)
            grp, _ = env.spawn_customer_group(4, at_entrance=False, robot_positions=fleet.get_robot_positions(), enforce_user_limit=False)
            vip1_seats = env.get_table_by_label("VIP 1").seats[:4]
            for idx_g, p in enumerate(grp):
                p.x, p.y = 13.75, 6.20 + idx_g * 0.65
                p.assigned_table = "VIP 1"
                p.seat_center = vip1_seats[idx_g].seat_center
                p.seat_approach = vip1_seats[idx_g].approach_point
                p.waypoints = env._human_router.route((p.x, p.y), p.seat_approach)
                p.target = p.waypoints.pop(0) if p.waypoints else p.seat_approach
            fleet.select_robot(1)
            ui.show_selected_path = True
            ui.invalidate_map_cache()
            show_toast("DEMO [F5]: 3 Robot + Nhóm 4 khách đối đầu hành lang B7–B8 (kiểm tra chống kẹt & phân luồng!)")

        def load_autosim_mode() -> None:
            nonlocal sim_time, accumulator
            assert ui is not None
            sim_time = 0.0
            accumulator = 0.0
            ui.paused = False
            fleet.reset()
            dispatcher.reset()
            env.reset_people(num_customers=0, num_walkers=2, robot_positions=fleet.get_robot_positions())
            env.spawn_customer_group(group_size=3, at_entrance=True, robot_positions=fleet.get_robot_positions(), enforce_user_limit=False)
            env.spawn_solo_customer(at_entrance=True, robot_positions=fleet.get_robot_positions(), enforce_user_limit=False)
            msg = dispatcher.set_auto_sim(True, sim_time=0.0)
            ui.show_selected_path = False
            ui.invalidate_map_cache()
            show_toast(f"DEMO [F6]: {msg}")

        def select_robot_with_path(idx: int) -> None:
            assert ui is not None
            if idx == fleet.selected_idx and ui.show_selected_path:
                ui.show_selected_path = False
                show_toast(f"Ẩn quỹ đạo {fleet.selected_agent.name}")
            else:
                ag = fleet.select_robot(idx)
                ui.show_selected_path = True
                show_toast(f"Chọn {ag.name} ({ag.mode} | Pin {ag.robot.battery_pct:.0f}%) — Hiện quỹ đạo mượt")

        load_peak_rush(group_sizes=(3, 3, 2))

        while running:
            frame_dt = min(ui.clock.tick(cfg.TARGET_FPS) / 1000.0, cfg.MAX_FRAME_DT)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_F1:
                        load_charging_rush()
                    elif event.key == pygame.K_F2:
                        load_patio_2v2()
                    elif event.key == pygame.K_F3:
                        load_peak_rush(group_sizes=(4, 3, 3))
                    elif event.key == pygame.K_F4:
                        load_manual_blocker()
                    elif event.key == pygame.K_F5:
                        load_shared_corridor_jam_test()
                    elif event.key == pygame.K_F6:
                        load_autosim_mode()
                    elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                        select_robot_with_path(event.key - pygame.K_1)
                    elif event.key == pygame.K_v:
                        ui.show_selected_path = not ui.show_selected_path
                    elif event.key == pygame.K_g:
                        alg = fleet.toggle_algorithm(sim_time=sim_time)
                        show_toast(f"Đổi thuật toán 5 robot -> {alg}")
                    elif event.key == pygame.K_TAB:
                        ag = fleet.selected_agent
                        new_m = ag.toggle_mode(sim_time=sim_time)
                        show_toast(f"{ag.name} -> Mode {new_m}")
                    elif event.key == pygame.K_c:
                        _, msg = order_manager.chef_release_ready_orders(sim_time=sim_time)
                        show_toast(msg)
                    elif event.key == pygame.K_f:
                        dispatcher.auto_chef = not dispatcher.auto_chef
                        if dispatcher.auto_chef:
                            order_manager.chef_release_ready_orders(sim_time=sim_time)
                        show_toast(f"Auto-Bếp: {'BẬT' if dispatcher.auto_chef else 'TẮT'}")
                    elif event.key == pygame.K_u:
                        show_toast(dispatcher.set_auto_sim(not dispatcher.auto_sim, sim_time=sim_time))
                    elif event.key in (pygame.K_p, pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        _, msg = env.spawn_customer_group(
                            at_entrance=True,
                            robot_positions=fleet.get_robot_positions(),
                            enforce_user_limit=True,
                        )
                        show_toast(msg)
                    elif event.key == pygame.K_o:
                        _, msg = env.spawn_solo_customer(
                            at_entrance=True,
                            robot_positions=fleet.get_robot_positions(),
                            enforce_user_limit=True,
                        )
                        show_toast(msg)
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        env.remove_customer()
                    elif event.key == pygame.K_b:
                        show_toast(fleet.selected_agent.trigger_test_low_battery(sim_time=sim_time))
                    elif event.key == pygame.K_t:
                        aged = order_manager.fast_forward_oldest_wait(sim_time=sim_time)
                        if aged:
                            show_toast(f"Test SLA: Đơn #{aged.order_id} ({aged.table_label}) quá hạn >45s!")
                    elif event.key == pygame.K_l:
                        ui.show_lidar = not ui.show_lidar
                    elif event.key == pygame.K_m:
                        ui.toggle_map_overlay()
                    elif event.key == pygame.K_SPACE:
                        ui.paused = not ui.paused
                    elif event.key == pygame.K_r:
                        load_peak_rush(group_sizes=(3, 3, 2))
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if ui.hit_test_chef_button(event.pos):
                        _, msg = order_manager.chef_release_ready_orders(sim_time=sim_time)
                        show_toast(msg)
                        continue
                    btn_key = ui.hit_test_button(event.pos)
                    if btn_key is not None:
                        if btn_key.startswith("select_r"):
                            select_robot_with_path(int(btn_key[-1]))
                        elif btn_key == "toggle_planner":
                            alg = fleet.toggle_algorithm(sim_time=sim_time)
                            show_toast(f"Đổi thuật toán 5 robot -> {alg}")
                        elif btn_key == "toggle_mode":
                            ag = fleet.selected_agent
                            show_toast(f"{ag.name} -> Mode {ag.toggle_mode(sim_time=sim_time)}")
                        elif btn_key == "chef_release":
                            _, msg = order_manager.chef_release_ready_orders(sim_time=sim_time)
                            show_toast(msg)
                        elif btn_key == "toggle_autochef":
                            dispatcher.auto_chef = not dispatcher.auto_chef
                            if dispatcher.auto_chef:
                                order_manager.chef_release_ready_orders(sim_time=sim_time)
                            show_toast(f"Auto-Bếp: {'BẬT' if dispatcher.auto_chef else 'TẮT'}")
                        elif btn_key == "toggle_autosim":
                            show_toast(dispatcher.set_auto_sim(not dispatcher.auto_sim, sim_time=sim_time))
                        elif btn_key == "add_customer":
                            _, msg = env.spawn_customer_group(
                                at_entrance=True,
                                robot_positions=fleet.get_robot_positions(),
                                enforce_user_limit=True,
                            )
                            show_toast(msg)
                        elif btn_key == "add_solo":
                            _, msg = env.spawn_solo_customer(
                                at_entrance=True,
                                robot_positions=fleet.get_robot_positions(),
                                enforce_user_limit=True,
                            )
                            show_toast(msg)
                        elif btn_key == "rem_customer":
                            env.remove_customer()
                        elif btn_key == "test_low_batt":
                            show_toast(fleet.selected_agent.trigger_test_low_battery(sim_time=sim_time))
                        elif btn_key == "go_charge":
                            _, msg = fleet.selected_agent.send_to_charge(sim_time=sim_time)
                            show_toast(msg)
                        elif btn_key == "toggle_path":
                            ui.show_selected_path = not ui.show_selected_path
                        elif btn_key == "toggle_lidar":
                            ui.show_lidar = not ui.show_lidar
                        elif btn_key == "toggle_map":
                            ui.toggle_map_overlay()
                        elif btn_key == "reset":
                            load_peak_rush(group_sizes=(3, 3, 2))
                        elif btn_key.startswith("menu_"):
                            ui.selected_menu_idx = int(btn_key.split("_")[1])
                            it = ui.selected_menu_item
                            show_toast(f"Chọn món [{it.code}] {it.name} ({format_vnd(it.price_vnd)})")
                        elif btn_key == "test_overdue":
                            aged = order_manager.fast_forward_oldest_wait(sim_time=sim_time)
                            if aged:
                                show_toast(f"Test SLA: Đơn #{aged.order_id} ({aged.table_label}) quá hạn >45s!")
                    else:
                        world_pt = ui.screen_to_world(*event.pos)
                        if world_pt is not None:
                            hit_r = fleet.hit_test_robot(*world_pt)
                            if hit_r is not None:
                                select_robot_with_path(hit_r)
                            else:
                                tbl = env.find_table_at_point(*world_pt)
                                if tbl is not None:
                                    it = ui.selected_menu_item
                                    order = dispatcher.place_table_order(tbl, it, sim_time=sim_time)
                                    show_toast(f"Đơn #{order.order_id}: {tbl.label} gọi {it.name} ({format_vnd(it.price_vnd)})")
                                elif fleet.selected_agent.mode == "AUTO":
                                    _, msg = fleet.selected_agent.send_to_point(world_pt, sim_time=sim_time)
                                    show_toast(msg)

            if not ui.paused:
                manual_cmd = _read_manual_keyboard() if fleet.selected_agent.mode == "MANUAL" else (0.0, 0.0)
                accumulator += frame_dt
                while accumulator >= cfg.DT:
                    accumulator -= cfg.DT
                    sim_time += cfg.DT
                    ev_fleet = fleet.step(cfg.DT, sim_time, manual_cmd=manual_cmd)
                    ev_disp = dispatcher.step(cfg.DT, sim_time)
                    ev_msg = ev_disp if ev_disp else ev_fleet
                    if ev_msg:
                        show_toast(ev_msg)
                    elif ui.toast_message and sim_time >= toast_expire_time:
                        ui.toast_message = ""

            ui.render_stage3(
                fleet, order_manager, dispatcher.auto_chef, sim_time, fps=ui.clock.get_fps(), auto_sim=dispatcher.auto_sim
            )
    except KeyboardInterrupt:
        pass
    finally:
        if ui is not None:
            ui.quit()


if __name__ == "__main__":
    run_demo_preview()
    sys.exit(0)
