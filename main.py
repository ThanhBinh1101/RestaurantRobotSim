"""
main.py — Final Production Entry Point:
Hoi An Ancient Town Multi-Robot Restaurant Serving Simulation.

Features:
  - Pre-Simulation R1-R5 Configurator Modal (choose Differential 2-Wheel or Omni 3-Wheel per robot)
  - Pre-Service Initial Full-Map Scan (Robot 1 Wheel-Encoder Odometry + 360-deg LiDAR):
      * Starts with a blank (0.0%) Occupancy Grid and [QUÉT BẢN ĐỒ (R1 ODOMETRY) [S]] button
      * R1 autonomously traverses all 19 zones (S1-S5, Bar, VIP 1, B1-B6, VIP 2, Reception, B7-B12, Patio P1-P3)
      * Live Odometry trail & error telemetry, 1x/2x/3x/5x scan speed, [B] Pure Black-and-White Map View
      * Click [CHẠY MÔ PHỎNG PHỤC VỤ [Enter]] upon completion to open full 5-robot service keeping the built map!
  - 26m x 20m Hoi An 2.5D Floorplan (17 Tables / 102 Seats, 2x 20-Seat VIP Rooms, 5 Charging Docks S1-S5,
    8 Hierarchical Kitchen Chefs, Clickable On-Map Pass Counter Button, 5 Load-Balanced Exit Doors)
  - 5 Concurrent Serving Robots (R1-R5), Strictly Isolated LiDAR-Only Perception & Collaborative Log-Odds Map
  - Switchable Global Planner (A* / Dijkstra) + Lookahead + LiDAR-Only DWA (Diff & Holonomic Omni) + Re-plan
  - Clean AUTO <-> MANUAL Mode Switching with Wall/Pedestrian Safety & Immediate Auto Resume
  - Click Any Table -> Floating On-Table Menu Popup (M1-M7) for Instant Order Placement
  - Unified [+ Thêm Khách] Spawner (Solo / Regular Groups 2-4 / Realistic VIP Banquet Parties 15-20!)
  - Live Order Queue Dashboard, Overdue SLA Alerts (>45s), Robot Apology Bubbles, Zoom/Pan, Fullscreen [F11]
  - BTL Report Exporter ([E] Xuất BTL): Exports CSV Telemetry & Matplotlib Performance Charts
"""

from typing import Optional
import sys
import numpy as np
import pygame

import config as cfg
from benchmark_report import export_live_session_report
from costmap import GlobalCostmap
from dispatcher import OrderDispatcher
from environment import RestaurantEnvironment
from fleet import FleetManager
from odometry_mapper import InitialMapScanner
from orders import OrderManager, format_vnd
from ui_pygame import Stage3PygameUI


def _read_manual_keyboard(is_omni: bool = False) -> tuple:
    """Read keyboard into desired command within physical bounds (DIFF: v,w | OMNI: vx_r,vy_r,w)."""
    keys = pygame.key.get_pressed()
    fwd = keys[pygame.K_w] or keys[pygame.K_UP]
    rev = keys[pygame.K_s] or keys[pygame.K_DOWN]
    if is_omni:
        vx_cmd = (cfg.MANUAL_V_SPEED if fwd else 0.0) - (cfg.MANUAL_V_SPEED if rev else 0.0)
        vy_cmd = (cfg.MANUAL_V_SPEED if keys[pygame.K_a] else 0.0) - (cfg.MANUAL_V_SPEED if keys[pygame.K_d] else 0.0)
        rot_l = keys[pygame.K_q] or keys[pygame.K_LEFT]
        rot_r = keys[pygame.K_e] or keys[pygame.K_RIGHT]
        w_cmd = (cfg.MANUAL_W_SPEED if rot_l else 0.0) - (cfg.MANUAL_W_SPEED if rot_r else 0.0)
        return vx_cmd, vy_cmd, w_cmd
    left = keys[pygame.K_a] or keys[pygame.K_LEFT]
    right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
    v_cmd = (cfg.MANUAL_V_SPEED if fwd else 0.0) if not (fwd and rev) else 0.0
    if rev and not fwd:
        v_cmd = cfg.MANUAL_V_REVERSE
    w_cmd = (cfg.MANUAL_W_SPEED if left else 0.0) - (cfg.MANUAL_W_SPEED if right else 0.0)
    return v_cmd, w_cmd


def run_simulation() -> None:
    initial_positions = [p[:2] for p in cfg.FLEET_START_POSES]
    # Restaurant starts empty (0 guests / 0 staff) before initial R1 Odometry map scan completes!
    env = RestaurantEnvironment(
        num_initial_customers=0,
        num_initial_walkers=0,
        seed=cfg.DEFAULT_ENV_SEED,
        initial_robot_positions=initial_positions,
        package_a_antijam=True,
    )
    global_costmap = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, global_costmap, num_robots=cfg.FLEET_TARGET_ROBOTS, algorithm="A*")
    fleet.occ_grid.reset()

    scanner = InitialMapScanner(fleet.agents[0], fleet.occ_grid)
    scanner.reset_to_wait()

    order_manager = OrderManager()
    dispatcher = OrderDispatcher(env, fleet, order_manager, auto_chef=True, auto_sim=True)
    ui: Optional[Stage3PygameUI] = None

    try:
        ui = Stage3PygameUI(env)
        pygame.display.set_caption(
            "Nhà Hàng Phố Cổ Hội An — 5 Robot (Vi sai / Omni) | Odometry Map + A*/Dijkstra + DWA"
        )
        ui.show_lidar = True
        ui.show_lidar_map_overlay = True
        ui.invalidate_map_cache()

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
            show_toast(f"Đổi thuật toán 5 robot -> {alg} + DWA")

        def toggle_mode() -> None:
            _, msg = fleet.toggle_selected_mode(sim_time=sim_time)
            show_toast(msg)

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
                show_toast("Auto-Bếp tự gọi robot: TẮT (Click Quầy Ra Món hoặc bấm [C])")

        def toggle_auto_sim() -> None:
            new_state = not dispatcher.auto_sim
            msg = dispatcher.set_auto_sim(new_state, sim_time=sim_time)
            if not new_state:
                dispatcher.auto_chef = False
            show_toast(msg)

        def select_robot_with_path(idx: int) -> None:
            assert ui is not None
            if idx == fleet.selected_idx and ui.show_selected_path:
                ui.show_selected_path = False
                ag = fleet.selected_agent
                show_toast(f"Ẩn quỹ đạo {ag.name} (click {ag.name} hoặc [V] để hiện lại)")
            else:
                ag = fleet.select_robot(idx)
                ui.show_selected_path = True
                kind = "Omni 3B" if ag.robot_type == cfg.ROBOT_TYPE_OMNI else "Vi sai"
                show_toast(f"Chọn {ag.name} ({kind} | {ag.mode} | Pin {ag.robot.battery_pct:.0f}%)")

        def toggle_selected_path() -> None:
            assert ui is not None
            ui.show_selected_path = not ui.show_selected_path
            ag = fleet.selected_agent
            show_toast(f"{'Hiện' if ui.show_selected_path else 'Ẩn'} quỹ đạo của {ag.name}")

        def spawn_mixed_customer() -> None:
            _, msg = env.spawn_mixed_arrival(
                at_entrance=True,
                robot_positions=fleet.get_robot_positions(),
                enforce_user_limit=True,
            )
            show_toast(msg)

        def export_btl_report() -> None:
            nonlocal accumulator
            try:
                csv_p, chart_p = export_live_session_report(fleet, order_manager, sim_time=sim_time)
                accumulator = 0.0
                show_toast(f"Đã xuất báo cáo BTL: {csv_p.name} & {chart_p.name} -> data/reports/")
            except OSError as exc:
                show_toast(f"Lỗi xuất BTL (hãy đóng file CSV/PNG đang mở): {exc}")

        def start_initial_scan() -> None:
            assert ui is not None
            fleet.select_robot(0)
            ui.show_lidar = True
            ui.show_lidar_map_overlay = True
            ui.close_table_menu()
            msg = scanner.start_scan(sim_time=sim_time)
            ui.invalidate_map_cache()
            show_toast(msg)

        def open_restaurant_service() -> None:
            """Transition cleanly from initial map scan into live 5-robot AutoSim service keeping the built map!"""
            nonlocal accumulator
            assert ui is not None
            msg = scanner.complete_and_open_service()
            ui.show_lidar_map_overlay = False
            ui.invalidate_map_cache()
            # Seed staff + starter dining groups + 3 starter kitchen dishes!
            env.reset_people(
                num_customers=0,
                num_walkers=cfg.STAGE1_INITIAL_WALKERS,
                robot_positions=fleet.get_robot_positions(),
            )
            env.spawn_customer_group(group_size=3, at_entrance=True, robot_positions=fleet.get_robot_positions(), enforce_user_limit=False)
            env.spawn_customer_group(group_size=2, at_entrance=True, robot_positions=fleet.get_robot_positions(), enforce_user_limit=False)
            dispatcher.reset()
            dispatcher.auto_sim = True
            dispatcher.auto_chef = True
            for tbl_lbl, menu_idx, cook_s in cfg.STAGE3_STARTER_ORDERS:
                o = dispatcher.place_table_order(
                    env.get_table_by_label(tbl_lbl),
                    cfg.RESTAURANT_MENU[menu_idx],
                    sim_time=sim_time,
                )
                o.cook_remaining_s = float(cook_s)
            accumulator = 0.0
            show_toast(msg)

        def reset_demo() -> None:
            """Reset map back to 0% & park R1 ready for a fresh Odometry scan (preserving R1-R5 types)."""
            nonlocal sim_time, accumulator, toast_expire_time
            assert ui is not None
            saved_types = [a.robot_type for a in fleet.agents]
            sim_time = 0.0
            accumulator = 0.0
            toast_expire_time = 0.0
            ui.paused = False
            ui.show_selected_path = False
            ui.close_table_menu()
            fleet.reset()
            for a, rt in zip(fleet.agents, saved_types):
                a.set_robot_type(rt)
            fleet.robot_type = cfg.ROBOT_TYPE_OMNI if all(t == cfg.ROBOT_TYPE_OMNI for t in saved_types) else cfg.ROBOT_TYPE_DIFF
            env.reset_people(num_customers=0, num_walkers=0, robot_positions=fleet.get_robot_positions())
            dispatcher.reset()
            scanner.reset_to_wait()
            ui.show_lidar = True
            ui.show_lidar_map_overlay = True
            ui.invalidate_map_cache()
            show_toast("Đã đặt lại bản đồ về 0% — Bấm [QUÉT BẢN ĐỒ (R1 ODOMETRY)] hoặc phím [S] để quét lại!")

        ui.open_setup_modal()

        while running:
            frame_dt = min(ui.clock.tick(cfg.TARGET_FPS) / 1000.0, cfg.MAX_FRAME_DT)

            # 1. Event Handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    ui.handle_resize(event.w, event.h)
                elif ui.setup_modal_open:
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            running = False
                        elif event.key == pygame.K_F11:
                            ui.toggle_fullscreen()
                        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                            ui.close_setup_modal()
                            scanner.reset_to_wait()
                            ui.invalidate_map_cache()
                            omni_n = sum(1 for a in fleet.agents if a.robot_type == cfg.ROBOT_TYPE_OMNI)
                            show_toast(
                                f"Đội hình: {omni_n} Omni 3B + {len(fleet.agents) - omni_n} Vi sai — "
                                "Bấm [QUÉT BẢN ĐỒ (R1 ODOMETRY)] hoặc [S]!"
                            )
                        elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                            idx_t = event.key - pygame.K_1
                            ag_t = fleet.agents[idx_t]
                            nxt_t = cfg.ROBOT_TYPE_OMNI if ag_t.robot_type == cfg.ROBOT_TYPE_DIFF else cfg.ROBOT_TYPE_DIFF
                            ag_t.set_robot_type(nxt_t)
                            fleet.robot_type = (
                                cfg.ROBOT_TYPE_OMNI
                                if all(a.robot_type == cfg.ROBOT_TYPE_OMNI for a in fleet.agents)
                                else cfg.ROBOT_TYPE_DIFF
                            )
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        res_m = ui.handle_setup_modal_click(event.pos, fleet, sim_time=sim_time)
                        if res_m == "start":
                            scanner.reset_to_wait()
                            ui.invalidate_map_cache()
                            omni_n = sum(1 for a in fleet.agents if a.robot_type == cfg.ROBOT_TYPE_OMNI)
                            show_toast(
                                f"Đội hình: {omni_n} Omni 3B + {len(fleet.agents) - omni_n} Vi sai — "
                                "Bấm [QUÉT BẢN ĐỒ (R1 ODOMETRY)] hoặc [S]!"
                            )
                        elif res_m:
                            show_toast(res_m)
                    continue
                elif event.type == pygame.MOUSEWHEEL:
                    factor = 1.15 if event.y > 0 else (1.0 / 1.15)
                    z = ui.adjust_map_zoom(factor, pygame.mouse.get_pos())
                    show_toast(f"Thu phóng bản đồ: {z:.2f}x (Kéo chuột phải để dịch | [Z] về 100%)")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (2, 3):
                    ui.start_pan(event.pos)
                elif event.type == pygame.MOUSEBUTTONUP and event.button in (2, 3):
                    ui.end_pan()
                elif event.type == pygame.MOUSEMOTION:
                    ui.update_pan(event.pos)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if ui.active_menu_table is not None:
                            ui.close_table_menu()
                        else:
                            running = False
                    elif event.key == pygame.K_F11:
                        fs = ui.toggle_fullscreen()
                        show_toast("Toàn màn hình ([F11] để thoát)" if fs else "Cửa sổ linh hoạt (kéo viền để chỉnh cỡ)")
                    elif event.key == pygame.K_z:
                        ui.reset_map_zoom()
                        show_toast("Đặt lại thu phóng bản đồ: 100% (1.00x)")
                    elif event.key == pygame.K_RIGHTBRACKET:
                        z = ui.adjust_map_zoom(1.15, pygame.mouse.get_pos())
                        show_toast(f"Phóng to bản đồ: {z:.2f}x ([Z] đặt lại 100%)")
                    elif event.key == pygame.K_LEFTBRACKET:
                        z = ui.adjust_map_zoom(1.0 / 1.15, pygame.mouse.get_pos())
                        show_toast(f"Thu nhỏ bản đồ: {z:.2f}x ([Z] đặt lại 100%)")
                    elif event.key == pygame.K_r:
                        reset_demo()
                    elif scanner.is_pre_service:
                        if event.key == pygame.K_s and scanner.phase in (InitialMapScanner.WAIT_FOR_SCAN, InitialMapScanner.SCAN_COMPLETE):
                            start_initial_scan()
                        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and scanner.phase == InitialMapScanner.SCAN_COMPLETE:
                            open_restaurant_service()
                        elif event.key == pygame.K_b and scanner.phase in (InitialMapScanner.SCANNING, InitialMapScanner.SCAN_COMPLETE):
                            scanner.pure_map_view = not scanner.pure_map_view
                            show_toast(
                                "Chế độ xem Bản đồ LiDAR thuần (Đen/Trắng)"
                                if scanner.pure_map_view
                                else "Chế độ xem Phủ bản đồ lên Nhà hàng"
                            )
                        elif event.key == pygame.K_SPACE:
                            if scanner.phase == InitialMapScanner.SCAN_COMPLETE:
                                open_restaurant_service()
                            else:
                                ui.paused = not ui.paused
                        elif event.key == pygame.K_g:
                            switch_planner()
                        elif event.key == pygame.K_l:
                            ui.show_lidar = not ui.show_lidar
                        elif event.key == pygame.K_m:
                            ui.toggle_map_overlay()
                    else:
                        # Normal SERVICE phase hotkeys
                        if event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                            select_robot_with_path(event.key - pygame.K_1)
                        elif event.key in (pygame.K_KP1, pygame.K_KP2, pygame.K_KP3, pygame.K_KP4, pygame.K_KP5):
                            select_robot_with_path(event.key - pygame.K_KP1)
                        elif event.key == pygame.K_v:
                            toggle_selected_path()
                        elif event.key == pygame.K_TAB:
                            toggle_mode()
                        elif event.key == pygame.K_c:
                            trigger_chef_release()
                        elif event.key == pygame.K_f:
                            toggle_auto_chef()
                        elif event.key == pygame.K_u:
                            toggle_auto_sim()
                        elif event.key == pygame.K_g:
                            switch_planner()
                        elif event.key == pygame.K_e and fleet.selected_agent.mode != "MANUAL":
                            export_btl_report()
                        elif event.key in (pygame.K_p, pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                            spawn_mixed_customer()
                        elif event.key == pygame.K_t:
                            aged = order_manager.fast_forward_oldest_wait(sim_time=sim_time)
                            if aged is not None:
                                show_toast(f"Test SLA: Đơn #{aged.order_id} ({aged.table_label}) chờ >{int(cfg.ORDER_SLA_WARN_S)}s!")
                        elif event.key == pygame.K_l:
                            ui.show_lidar = not ui.show_lidar
                        elif event.key == pygame.K_m:
                            ui.toggle_map_overlay()
                        elif event.key == pygame.K_SPACE:
                            ui.paused = not ui.paused
                        elif event.key in (pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d, pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
                            if fleet.selected_agent.mode == "AUTO":
                                show_toast(f"{fleet.selected_agent.name} đang ở AUTO — Bấm [Tab] hoặc nút AUTO để lái tay (MANUAL)!")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    # 1a. Pre-service Initial Mapping Overlay Buttons FIRST!
                    if scanner.is_pre_service:
                        m_btn = ui.hit_test_mapping_button(event.pos)
                        if m_btn in ("start_scan", "rescan_map"):
                            start_initial_scan()
                            continue
                        if m_btn in ("skip_scan", "start_service"):
                            open_restaurant_service()
                            continue
                        if m_btn == "cycle_speed":
                            sp = scanner.cycle_speed()
                            show_toast(f"Tốc độ quét bản đồ R1: {sp}x")
                            continue
                        if m_btn == "toggle_pure_map":
                            scanner.pure_map_view = not scanner.pure_map_view
                            show_toast(
                                "Đang xem Bản đồ LiDAR thuần (Đen/Trắng)"
                                if scanner.pure_map_view
                                else "Đang xem Nhà hàng + Phủ Map"
                            )
                            continue

                    # 1b. Check Floating On-Table Menu Popup (SERVICE phase)
                    prev_menu_lbl = ui.active_menu_table.label if ui.active_menu_table is not None else None
                    if not scanner.is_pre_service and ui.active_menu_table is not None:
                        act, tbl_m, item_m = ui.handle_table_menu_click(event.pos)
                        if act == "order" and tbl_m is not None and item_m is not None:
                            order = dispatcher.place_table_order(tbl_m, item_m, sim_time=sim_time)
                            vip_tag = " [VIP ƯU TIÊN]" if tbl_m.is_vip else ""
                            show_toast(
                                f"Đơn #{order.order_id}: {tbl_m.label}{vip_tag} gọi {item_m.name} "
                                f"({format_vnd(item_m.price_vnd)}, nấu {item_m.cook_time_s:.0f}s)"
                            )
                            continue
                        if act in ("close", "inside"):
                            continue

                    # 1c. Check On-Map Pass Counter Chef Button (SERVICE phase)
                    if not scanner.is_pre_service and ui.hit_test_chef_button(event.pos):
                        trigger_chef_release()
                        continue

                    # 1d. Check Right-Dashboard UI Buttons
                    btn_key = ui.hit_test_button(event.pos)
                    if btn_key is not None:
                        if btn_key == "reset":
                            reset_demo()
                        elif btn_key == "toggle_planner":
                            switch_planner()
                        elif btn_key == "toggle_lidar":
                            ui.show_lidar = not ui.show_lidar
                        elif btn_key == "toggle_map":
                            ui.toggle_map_overlay()
                        elif scanner.is_pre_service:
                            show_toast("Vui lòng bấm [QUÉT BẢN ĐỒ (R1 ODOMETRY)] hoặc [Bỏ qua >>] để mở quán!")
                        elif btn_key.startswith("select_r"):
                            select_robot_with_path(int(btn_key[-1]))
                        elif btn_key == "toggle_mode":
                            toggle_mode()
                        elif btn_key == "toggle_autosim":
                            toggle_auto_sim()
                        elif btn_key == "add_customer":
                            spawn_mixed_customer()
                        elif btn_key == "go_charge":
                            _, msg = fleet.selected_agent.send_to_charge(sim_time=sim_time)
                            show_toast(msg)
                        elif btn_key == "toggle_path":
                            toggle_selected_path()
                        elif btn_key == "export_report":
                            export_btl_report()
                    elif not scanner.is_pre_service:
                        # 1e. Map Click: Robot selection -> Open Table Menu Popup -> Direct Point Nav
                        world_pt = ui.screen_to_world(*event.pos)
                        if world_pt is not None:
                            hit_r = fleet.hit_test_robot(*world_pt)
                            if hit_r is not None:
                                select_robot_with_path(hit_r)
                            else:
                                tbl = env.find_table_at_point(*world_pt)
                                if tbl is not None:
                                    if tbl.label != prev_menu_lbl:
                                        ui.open_table_menu(tbl)
                                        show_toast(f"Mở Menu bàn {tbl.label} — Click món muốn gọi!")
                                elif prev_menu_lbl is None:
                                    ag = fleet.selected_agent
                                    if ag.mode == "MANUAL":
                                        show_toast(f"{ag.name} đang ở MANUAL — bấm [Tab] về AUTO để click đích")
                                    else:
                                        _, msg = ag.send_to_point(world_pt, sim_time=sim_time)
                                        show_toast(msg)

            # 2. Fixed-Timestep Simulation / Mapping Update (DT = 0.05 s)
            if not ui.paused and not ui.setup_modal_open:
                if scanner.phase == InitialMapScanner.SCANNING:
                    peers = np.array(fleet.get_robot_circles(exclude_idx=0), dtype=np.float64)
                    accumulator += frame_dt * float(scanner.speed_mult)
                    max_sub = scanner.speed_mult * 4
                    sub = 0
                    while accumulator >= cfg.DT and sub < max_sub and scanner.phase == InitialMapScanner.SCANNING:
                        accumulator -= cfg.DT
                        sim_time += cfg.DT
                        sub += 1
                        done_msg = scanner.step_scan_tick(cfg.DT, sim_time, env.static_aabbs, peer_circles=peers)
                        if done_msg:
                            show_toast(done_msg)
                            break
                    if ui.toast_message and sim_time >= toast_expire_time and scanner.phase == InitialMapScanner.SCANNING:
                        ui.toast_message = ""
                elif scanner.phase == InitialMapScanner.SERVICE:
                    sel_is_omni = (fleet.selected_agent.robot_type == cfg.ROBOT_TYPE_OMNI)
                    manual_cmd = (
                        _read_manual_keyboard(is_omni=sel_is_omni)
                        if fleet.selected_agent.mode == "MANUAL"
                        else ((0.0, 0.0, 0.0) if sel_is_omni else (0.0, 0.0))
                    )
                    accumulator += frame_dt
                    while accumulator >= cfg.DT:
                        accumulator -= cfg.DT
                        sim_time += cfg.DT
                        ev_fleet = fleet.step(
                            cfg.DT,
                            sim_time,
                            manual_cmd=manual_cmd,
                            pending_orders=len(order_manager.get_queued_orders()),
                        )
                        ev_disp = dispatcher.step(cfg.DT, sim_time)
                        ev_msg = ev_disp if ev_disp else ev_fleet
                        if ev_msg:
                            show_toast(ev_msg)
                        elif ui.toast_message and sim_time >= toast_expire_time:
                            ui.toast_message = ""

            # 3. Render Complete Hoi An Restaurant Frame
            ui.render_stage3(
                fleet,
                order_manager,
                dispatcher.auto_chef,
                sim_time,
                fps=ui.clock.get_fps(),
                auto_sim=(dispatcher.auto_sim if not scanner.is_pre_service else False),
                scanner=scanner,
            )
    except KeyboardInterrupt:
        pass
    finally:
        if ui is not None:
            ui.quit()


# Backward-compatible aliases
run_stage3 = run_simulation
run_odometry_mapping_demo = run_simulation


if __name__ == "__main__":
    run_simulation()
    sys.exit(0)
