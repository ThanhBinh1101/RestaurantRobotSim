"""
main.py — Chạy mô phỏng robot phục vụ nhà hàng.

Đáp ứng yêu cầu đồ án:
  1. Nhà hàng có các bàn cố định (có ghế xung quanh), đánh số B1-B12, P1-P3, VIP 1-2.
  2. Người di chuyển liên tục (khách ra/vào, nhân viên đi tuần) là chướng ngại vật động.
  3. Nhiều robot, thêm/bớt khi đang chạy (1..5).
  4. Điểm tập kết robot: khu tập kết cạnh nhà bếp (trạm sạc S1..S5).
  5. Chế độ lái tay: chọn robot + Tab, lái bằng WASD / mũi tên.
  6. Chế độ tự động: Bếp -> Bàn -> quay về Bếp.
  7. Quy hoạch đường đi A* hoặc Dijkstra kết hợp DWA.
  8. Né vật cản bằng LiDAR (bản đồ cục bộ + theo dõi vật cản động).
  9. Bàn ăn có nút gọi robot (khách tự bấm, hoặc bấm chuột vào bàn).
 10. Lưu các bàn chưa phục vụ (SQLite) và lập kế hoạch phân công robot.

Chạy:  python main.py
"""

from typing import Optional
import sys
import pygame

import config as cfg
from costmap import GlobalCostmap
from dispatcher import OrderDispatcher
from environment import RestaurantEnvironment
from fleet import FleetManager
from orders import OrderBook, OrderStore
from ui_pygame import RestaurantUI

ROBOT_KEYS = {getattr(pygame, f"K_{i}"): i - 1 for i in range(1, cfg.FLEET_MAX_ROBOTS + 1)}
ROBOT_KEYS.update({getattr(pygame, f"K_KP{i}"): i - 1 for i in range(1, cfg.FLEET_MAX_ROBOTS + 1)})


def read_manual_keyboard(kind: str) -> tuple:
    """Trả về (tiến, sang trái, ω) theo hệ robot.
    Omni:   W/S tiến-lùi, A/D đi ngang, Q/E hoặc ←/→ xoay.
    Vi sai: W/S tiến-lùi, A/D hoặc ←/→ quay (không đi ngang được)."""
    keys = pygame.key.get_pressed()
    fwd = keys[pygame.K_w] or keys[pygame.K_UP]
    rev = keys[pygame.K_s] or keys[pygame.K_DOWN]
    a_key, d_key = keys[pygame.K_a], keys[pygame.K_d]
    rot_l = keys[pygame.K_LEFT] or keys[pygame.K_q]
    rot_r = keys[pygame.K_RIGHT] or keys[pygame.K_e]
    v = 0.0
    if fwd and not rev:
        v = cfg.MANUAL_V_SPEED
    elif rev and not fwd:
        v = cfg.MANUAL_V_REVERSE if kind == "DIFF" else -cfg.MANUAL_STRAFE_SPEED
    if kind == "DIFF":
        rot_l = rot_l or a_key
        rot_r = rot_r or d_key
        side = 0.0
    else:
        side = (cfg.MANUAL_STRAFE_SPEED if a_key else 0.0) - (cfg.MANUAL_STRAFE_SPEED if d_key else 0.0)
    w = (cfg.MANUAL_W_SPEED if rot_l else 0.0) - (cfg.MANUAL_W_SPEED if rot_r else 0.0)
    return v, side, w


def run() -> None:
    bays = [cfg.ROBOT_BAYS[i] for i in range(cfg.FLEET_INITIAL_ROBOTS)]
    env = RestaurantEnvironment(initial_robot_positions=bays)
    costmap = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, costmap, num_robots=cfg.FLEET_INITIAL_ROBOTS, algorithm="A*")
    book = OrderBook(OrderStore(cfg.ORDER_DB_PATH))
    dispatcher = OrderDispatcher(env, fleet, book)

    ui: Optional[RestaurantUI] = None
    try:
        ui = RestaurantUI(env)
        sim_time = 0.0
        accumulator = 0.0
        toast_until = 0.0

        def toast(msg: str) -> None:
            nonlocal toast_until
            ui.toast = msg
            toast_until = sim_time + cfg.TOAST_DURATION_S

        if cfg.ORDER_RESTORE_PENDING:
            restored = book.restore_pending(env.tables, now_s=0.0)
            if restored:
                toast(f"Nạp lại {len(restored)} bàn chưa được phục vụ từ lần chạy trước: {', '.join(restored)}")

        # ----- Các hành động (dùng chung cho phím tắt và nút bấm) -----
        def select(i: int) -> None:
            if 0 <= i < len(fleet.agents):
                a = fleet.select_robot(i)
                toast(f"Chọn {a.name} ({'tự động' if a.mode == 'AUTO' else 'lái tay'}, pin {a.robot.battery_pct:.0f}%)")

        def toggle_mode() -> None:
            a = fleet.selected_agent
            m = a.toggle_mode(sim_time)
            toast(f"{a.name}: {'LÁI TAY — dùng WASD / mũi tên' if m == 'MANUAL' else 'TỰ ĐỘNG'}")

        def toggle_algo() -> None:
            toast(f"Cả đội dùng {fleet.toggle_algorithm(sim_time)} + DWA")

        def add_robot() -> None:
            toast(fleet.add_robot()[1])

        def remove_robot() -> None:
            note = dispatcher.release_robot(fleet.selected_agent, sim_time)
            _, msg = fleet.remove_robot()
            toast(msg + (f" — {note}" if note else ""))

        def toggle_kind() -> None:
            kind = fleet.toggle_robot_kind()
            toast(f"Loại robot: {cfg.ROBOT_KIND_TEXT[kind]}")

        def send_home() -> None:
            dispatcher.release_robot(fleet.selected_agent, sim_time)
            toast(fleet.selected_agent.send_home(sim_time)[1])

        def toggle_customers() -> None:
            env.auto_customers = not env.auto_customers
            toast("Khách tự vào quán: " + ("BẬT" if env.auto_customers else "TẮT"))

        def reset() -> None:
            nonlocal sim_time, accumulator
            sim_time = 0.0
            accumulator = 0.0
            ui.paused = False
            dispatcher.reset()
            fleet.reset()
            toast("Đã đặt lại mô phỏng")

        LAYER_KEYS = {pygame.K_l: "lidar", pygame.K_p: "path", pygame.K_e: "explored", pygame.K_d: "dwa", pygame.K_m: "occ", pygame.K_o: "loc"}
        LAYER_NAMES = {"lidar": "Tia LiDAR", "path": "Đường đi", "explored": "Ô đã duyệt", "dwa": "Quỹ đạo DWA", "occ": "Bản đồ LiDAR", "loc": "Định vị MCL"}

        def toggle_layer(name: str) -> None:
            on = ui.toggle_layer(name)
            toast(f"{LAYER_NAMES[name]}: {'hiện' if on else 'ẩn'}")

        running = True
        while running:
            frame_dt = min(ui.clock.tick(cfg.TARGET_FPS) / 1000.0, cfg.MAX_FRAME_DT)
            manual_mode = fleet.selected_agent.mode == "MANUAL"

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    k = ev.key
                    if k == pygame.K_ESCAPE:
                        if ui.show_help:
                            ui.show_help = False
                        elif ui.fullscreen:
                            ui.toggle_fullscreen()
                        else:
                            running = False
                    elif k == pygame.K_F11:
                        ui.toggle_fullscreen()
                    elif k in ROBOT_KEYS:
                        select(ROBOT_KEYS[k])
                    elif k == pygame.K_TAB:
                        toggle_mode()
                    elif k == pygame.K_g:
                        toggle_algo()
                    elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        add_robot()
                    elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        remove_robot()
                    elif k == pygame.K_k:
                        send_home()
                    elif k == pygame.K_c:
                        toggle_customers()
                    elif k == pygame.K_b:
                        toast(fleet.selected_agent.trigger_test_low_battery(sim_time))
                    elif k == pygame.K_t:
                        toggle_kind()
                    elif k in LAYER_KEYS and not (manual_mode and k in (pygame.K_d, pygame.K_e)):
                        toggle_layer(LAYER_KEYS[k])
                    elif k == pygame.K_h:
                        ui.show_help = not ui.show_help
                    elif k == pygame.K_SPACE:
                        ui.paused = not ui.paused
                    elif k == pygame.K_r:
                        reset()
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    btn = ui.hit_test_button(ev.pos)
                    if btn is not None:
                        if btn.startswith("select_"):
                            select(int(btn.split("_")[1]))
                        elif btn.startswith("layer_"):
                            toggle_layer(btn[len("layer_"):])
                        else:
                            {
                                "algo": toggle_algo, "kind": toggle_kind, "mode": toggle_mode, "home": send_home,
                                "add_robot": add_robot, "rem_robot": remove_robot,
                                "customers": toggle_customers,
                                "pause": lambda: setattr(ui, "paused", not ui.paused),
                                "fullscreen": ui.toggle_fullscreen,
                            }.get(btn, lambda: None)()
                        continue
                    world = ui.screen_to_world(*ev.pos)
                    if world is None:
                        continue
                    hit = fleet.hit_test_robot(*world)
                    if hit is not None:
                        select(hit)
                        continue
                    tbl = env.find_table_at_point(*world)
                    if tbl is not None:
                        call, is_new = dispatcher.call_table(tbl, sim_time, source="CLICK")
                        toast(f"Bàn {tbl.label} gọi robot (#{call.call_id})" if is_new
                              else f"Bàn {tbl.label} đã gọi rồi — đang {call.status.lower().replace('_', ' ')}")
                        continue
                    a = fleet.selected_agent
                    if a.mode == "MANUAL":
                        toast(f"{a.name} đang lái tay — nhấn Tab để về tự động")
                    else:
                        toast(a.send_to_point(world, sim_time)[1])

            if not ui.paused:
                manual_cmd = read_manual_keyboard(fleet.robot_kind) if fleet.selected_agent.mode == "MANUAL" else (0.0, 0.0, 0.0)
                accumulator += frame_dt
                while accumulator >= cfg.DT:
                    accumulator -= cfg.DT
                    sim_time += cfg.DT
                    m1 = fleet.step(cfg.DT, sim_time, manual_cmd=manual_cmd)
                    m2 = dispatcher.step(cfg.DT, sim_time)
                    if m2 or m1:
                        toast(m2 or m1)
                if ui.toast and sim_time >= toast_until:
                    ui.toast = ""

            ui.render(fleet, dispatcher, sim_time, ui.clock.get_fps())
    except KeyboardInterrupt:
        pass
    finally:
        book.store.close()
        if ui is not None:
            ui.quit()


if __name__ == "__main__":
    run()
    sys.exit(0)
