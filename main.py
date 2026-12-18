"""
main.py — Stage 3 Entry Point: Complete Hoi An 5-Robot Restaurant & Order Management System.

Integrates:
  - 26m x 20m Hoi An Ancient Town 2.5D floorplan (17 Tables / 102 Seats, 5 Charging Docks S1-S5,
    Kitchen + clickable Pass Counter Chef Button, Bar with solid stools, Reception, 2x20 VIP, Patio P1-P3)
  - 5 Concurrent Serving Robots (R1-R5), LiDAR-only perception, Collaborative Log-Odds Mapping,
    Priority/Anti-Deadlock rules, Battery/Charging Auto-Return (<=20% warn -> >=90%), Manual/Auto Mode
  - Stage 3 Order & Kitchen Management:
      * 7-dish Hoi An Menu with cook times & VND pricing (`M1-M7`)
      * Table click ordering + Seated customer auto-ordering
      * Separate Kitchen Pass Counter Chef Button (`[C] RA MÓN`) gating robot dispatch
      * VIP-First Order Queue & Fault-Tolerant Dispatcher (`orders.py`, `dispatcher.py`)
      * Live Waiting-Order Dashboard (Table, Dishes, Cost, Wait Timer, Status)
      * Overdue SLA Alert (> 45 s) & automatic Robot Apology Speech Bubble upon late delivery
"""

from typing import Optional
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
    """Read WASD / Arrow keys into desired (v_cmd, omega_cmd) within physical bounds."""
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


def run_stage3() -> None:
    initial_positions = [p[:2] for p in cfg.FLEET_START_POSES]
    env = RestaurantEnvironment(
        num_initial_customers=0,
        num_initial_walkers=cfg.STAGE1_INITIAL_WALKERS,
        seed=cfg.DEFAULT_ENV_SEED,
        initial_robot_positions=initial_positions,
    )
    # Seed 2 realistic dining parties (e.g. 3 + 2 guests) queued neatly behind BAO VE at startup!
    env.spawn_customer_group(group_size=3, at_entrance=True, robot_positions=initial_positions, enforce_user_limit=False)
    env.spawn_customer_group(group_size=2, at_entrance=True, robot_positions=initial_positions, enforce_user_limit=False)
    global_costmap = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, global_costmap, num_robots=cfg.FLEET_TARGET_ROBOTS, algorithm="A*")
    order_manager = OrderManager()
    dispatcher = OrderDispatcher(env, fleet, order_manager, auto_chef=False)
    ui: Optional[Stage3PygameUI] = None

    try:
        ui = Stage3PygameUI(env)
        sim_time = 0.0
        accumulator = 0.0
        toast_expire_time = 0.0
        running = True

        def show_toast(msg: str) -> None:
            nonlocal toast_expire_time
            assert ui is not None
            ui.toast_message = msg
            toast_expire_time = sim_time + cfg.TOAST_DURATION_S

        def switch_planner() -> None:
            alg = fleet.toggle_algorithm(sim_time=sim_time)
            show_toast(f"Đổi thuật toán 5 robot -> {alg}")

        def trigger_chef_release() -> None:
            _, msg = order_manager.chef_release_ready_orders(sim_time=sim_time)
            show_toast(msg)

        def toggle_auto_chef() -> None:
            dispatcher.auto_chef = not dispatcher.auto_chef
            if dispatcher.auto_chef:
                released, _ = order_manager.chef_release_ready_orders(sim_time=sim_time)
                extra = f" (đã đẩy {released} đơn sẵn sàng!)" if released > 0 else ""
                show_toast(f"Auto-Bếp tự gọi robot: BẬT{extra}")
            else:
                show_toast("Auto-Bếp tự gọi robot: TẮT (Đầu bếp bấm [C])")

        def toggle_auto_sim() -> None:
            show_toast(dispatcher.set_auto_sim(not dispatcher.auto_sim, sim_time=sim_time))

        def trigger_test_overdue() -> None:
            aged = order_manager.fast_forward_oldest_wait(sim_time=sim_time)
            if aged is not None:
                show_toast(f"Test SLA: Đơn #{aged.order_id} ({aged.table_label}) đã chờ >{int(cfg.ORDER_SLA_WARN_S)}s!")
            else:
                show_toast("Chưa có đơn đang đợi để test quá hạn!")

        def select_robot_with_path(idx: int) -> None:
            assert ui is not None
            if idx == fleet.selected_idx and ui.show_selected_path:
                ui.show_selected_path = False
                ag = fleet.selected_agent
                show_toast(f"Ẩn quỹ đạo {ag.name} (click {ag.name} hoặc [V] để hiện lại)")
            else:
                ag = fleet.select_robot(idx)
                ui.show_selected_path = True
                show_toast(f"Chọn {ag.name} ({ag.mode} | Pin {ag.robot.battery_pct:.0f}%) — Hiện quỹ đạo {ag.name}")

        def toggle_selected_path() -> None:
            assert ui is not None
            ui.show_selected_path = not ui.show_selected_path
            ag = fleet.selected_agent
            show_toast(f"{'Hiện' if ui.show_selected_path else 'Ẩn'} quỹ đạo của {ag.name}")

        def spawn_customer() -> None:
            _, msg = env.spawn_customer_group(
                at_entrance=True,
                robot_positions=fleet.get_robot_positions(),
                enforce_user_limit=True,
            )
            show_toast(msg)

        def spawn_solo_customer() -> None:
            _, msg = env.spawn_solo_customer(
                at_entrance=True,
                robot_positions=fleet.get_robot_positions(),
                enforce_user_limit=True,
            )
            show_toast(msg)

        def remove_customer() -> None:
            if env.remove_customer():
                seated, walking, _ = env.get_customer_counts()
                show_toast(f"Bớt 1 khách (còn {seated + walking} khách)")
            else:
                show_toast("Không còn khách nào")

        def seed_initial_demo_orders() -> None:
            """Seed starter kitchen orders from config so the Chef button & VIP queue shine immediately."""
            labels = []
            for tbl_lbl, menu_idx, cook_s in cfg.STAGE3_STARTER_ORDERS:
                o = dispatcher.place_table_order(
                    env.get_table_by_label(tbl_lbl),
                    cfg.RESTAURANT_MENU[menu_idx],
                    sim_time=0.0,
                )
                o.cook_remaining_s = float(cook_s)
                labels.append(tbl_lbl)
            show_toast(f"Bếp đang nấu {len(labels)} đơn khởi động ({', '.join(labels)}) — Chín bấm [C] trên Quầy!")

        def reset_demo() -> None:
            nonlocal sim_time, accumulator, toast_expire_time
            assert ui is not None
            sim_time = 0.0
            accumulator = 0.0
            toast_expire_time = 0.0
            ui.paused = False
            ui.show_selected_path = False
            fleet.reset()
            env.reset_people(num_customers=0, num_walkers=cfg.STAGE1_INITIAL_WALKERS, robot_positions=fleet.get_robot_positions())
            env.spawn_customer_group(group_size=3, at_entrance=True, robot_positions=fleet.get_robot_positions(), enforce_user_limit=False)
            env.spawn_customer_group(group_size=2, at_entrance=True, robot_positions=fleet.get_robot_positions(), enforce_user_limit=False)
            dispatcher.reset()
            ui.invalidate_map_cache()
            seed_initial_demo_orders()

        seed_initial_demo_orders()

        while running:
            frame_dt = min(ui.clock.tick(cfg.TARGET_FPS) / 1000.0, cfg.MAX_FRAME_DT)

            # 1. Event Handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                        select_robot_with_path(event.key - pygame.K_1)
                    elif event.key in (pygame.K_KP1, pygame.K_KP2, pygame.K_KP3, pygame.K_KP4, pygame.K_KP5):
                        select_robot_with_path(event.key - pygame.K_KP1)
                    elif event.key == pygame.K_v:
                        toggle_selected_path()
                    elif event.key == pygame.K_TAB:
                        ag = fleet.selected_agent
                        new_m = ag.toggle_mode(sim_time=sim_time)
                        show_toast(f"{ag.name} -> Mode {new_m}" + (" (WASD / Mũi tên)" if new_m == "MANUAL" else ""))
                    elif event.key == pygame.K_c:
                        trigger_chef_release()
                    elif event.key == pygame.K_f:
                        toggle_auto_chef()
                    elif event.key == pygame.K_u:
                        toggle_auto_sim()
                    elif event.key == pygame.K_g:
                        switch_planner()
                    elif event.key in (pygame.K_p, pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        spawn_customer()
                    elif event.key == pygame.K_o:
                        spawn_solo_customer()
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        remove_customer()
                    elif event.key == pygame.K_b:
                        show_toast(fleet.selected_agent.trigger_test_low_battery(sim_time=sim_time))
                    elif event.key == pygame.K_t:
                        trigger_test_overdue()
                    elif event.key == pygame.K_l:
                        ui.show_lidar = not ui.show_lidar
                    elif event.key == pygame.K_m:
                        ui.toggle_map_overlay()
                    elif event.key == pygame.K_SPACE:
                        ui.paused = not ui.paused
                    elif event.key == pygame.K_r:
                        reset_demo()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    # 1a. Check on-map Pass Counter Chef Button FIRST!
                    if ui.hit_test_chef_button(event.pos):
                        trigger_chef_release()
                        continue

                    # 1b. Check right-dashboard UI buttons
                    btn_key = ui.hit_test_button(event.pos)
                    if btn_key is not None:
                        if btn_key.startswith("select_r"):
                            select_robot_with_path(int(btn_key[-1]))
                        elif btn_key == "toggle_planner":
                            switch_planner()
                        elif btn_key == "toggle_mode":
                            ag = fleet.selected_agent
                            new_m = ag.toggle_mode(sim_time=sim_time)
                            show_toast(f"{ag.name} -> Mode {new_m}" + (" (WASD / Mũi tên)" if new_m == "MANUAL" else ""))
                        elif btn_key == "chef_release":
                            trigger_chef_release()
                        elif btn_key == "toggle_autochef":
                            toggle_auto_chef()
                        elif btn_key == "toggle_autosim":
                            toggle_auto_sim()
                        elif btn_key == "add_customer":
                            spawn_customer()
                        elif btn_key == "add_solo":
                            spawn_solo_customer()
                        elif btn_key == "rem_customer":
                            remove_customer()
                        elif btn_key == "test_low_batt":
                            show_toast(fleet.selected_agent.trigger_test_low_battery(sim_time=sim_time))
                        elif btn_key == "go_charge":
                            _, msg = fleet.selected_agent.send_to_charge(sim_time=sim_time)
                            show_toast(msg)
                        elif btn_key == "toggle_path":
                            toggle_selected_path()
                        elif btn_key == "toggle_lidar":
                            ui.show_lidar = not ui.show_lidar
                        elif btn_key == "toggle_map":
                            ui.toggle_map_overlay()
                        elif btn_key == "reset":
                            reset_demo()
                        elif btn_key.startswith("menu_"):
                            ui.selected_menu_idx = int(btn_key.split("_")[1])
                            it = ui.selected_menu_item
                            show_toast(f"Chọn món [{it.code}] {it.name} ({it.cook_time_s:.0f}s | {format_vnd(it.price_vnd)})")
                        elif btn_key == "test_overdue":
                            trigger_test_overdue()
                    else:
                        # 1c. Map click: Robot selection -> Table order placement -> Direct point nav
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
                                    vip_tag = " [VIP ƯU TIÊN]" if tbl.is_vip else ""
                                    show_toast(
                                        f"Đơn #{order.order_id}: Bàn {tbl.label}{vip_tag} gọi {it.name} "
                                        f"({format_vnd(it.price_vnd)}, nấu {it.cook_time_s:.0f}s)"
                                    )
                                else:
                                    ag = fleet.selected_agent
                                    if ag.mode == "MANUAL":
                                        show_toast(f"{ag.name} đang ở MANUAL — nhấn [Tab] về AUTO để click đích")
                                    else:
                                        _, msg = ag.send_to_point(world_pt, sim_time=sim_time)
                                        show_toast(msg)

            # 2. Fixed-Timestep Simulation Update (DT = 0.05 s)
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

            # 3. Render Stage 3 Complete Restaurant Frame
            ui.render_stage3(
                fleet, order_manager, dispatcher.auto_chef, sim_time, fps=ui.clock.get_fps(), auto_sim=dispatcher.auto_sim
            )
    except KeyboardInterrupt:
        pass
    finally:
        if ui is not None:
            ui.quit()


if __name__ == "__main__":
    run_stage3()
    sys.exit(0)
