"""
tests/test_requirements.py — Kiểm thử theo từng yêu cầu của đồ án (không cần cửa sổ).

  R1  Bàn cố định, có ghế, đánh số
  R3  Nhiều robot: thêm/bớt khi đang chạy (1..8)
  R4+R6  Tự động: Bếp -> Bàn -> về ô đỗ ở khu tập kết cạnh bếp
  R5  Lái tay: chọn robot, chuyển MANUAL, lái được; không đâm tường; robot khác vẫn tự động
  R7  Đổi A* <-> Dijkstra cho cả đội khi đang chạy
  R9  Bàn gọi robot: không tạo lượt gọi trùng khi bàn đang chờ
  R10 Lưu trữ SQLite + nạp lại bàn chưa phục vụ; lập lịch VIP trước rồi FIFO; trả bàn về hàng chờ khi robot bỏ dở
  Loại robot: omni 3 bánh (mặc định) <-> vi sai 2 bánh, đổi khi đang chạy
  Định vị: odometry có nhiễu + MCL giữ sai số nhỏ, odometry đơn thuần thì trôi
  Pin yếu -> tự về ô đỗ sạc
  Giao diện vẽ được với mọi lớp hiển thị
  Chạy tổng hợp: 4 robot + khách tự vào trong 150 s, không va chạm

Chạy:  python tests/test_requirements.py          (robot omni 3 bánh — mặc định)
       python tests/test_requirements.py DIFF     (robot vi sai 2 bánh)
"""

import math
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # In tiếng Việt kể cả khi chuyển hướng ra file trên Windows
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import config as cfg

_kind = (sys.argv[1].upper() if len(sys.argv) > 1 else os.environ.get("ROBOT_KIND", cfg.ROBOT_KIND))
cfg.ROBOT_KIND = "DIFF" if _kind == "DIFF" else "OMNI"

from costmap import GlobalCostmap
from dispatcher import OrderDispatcher
from environment import RestaurantEnvironment
from fleet import FleetManager
from orders import ASSIGNED, DELIVERING, DONE, WAITING, OrderBook, OrderStore


def make_world(n_robots=2, staff=0, customers=False, db=None):
    env = RestaurantEnvironment(num_staff=staff, auto_customers=customers, seed=3,
                                initial_robot_positions=list(cfg.ROBOT_BAYS[:n_robots]))
    cm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, cm, num_robots=n_robots)
    book = OrderBook(OrderStore(db))
    return env, fleet, book, OrderDispatcher(env, fleet, book)


def run(fleet, disp, t, seconds, manual_cmd=(0.0, 0.0, 0.0), until=None):
    for _ in range(int(seconds / cfg.DT)):
        t += cfg.DT
        fleet.step(cfg.DT, t, manual_cmd=manual_cmd)
        disp.step(cfg.DT, t)
        if until is not None and until():
            break
    return t


def in_rect(xy, rect):
    x, y, w, h = rect
    return x <= xy[0] <= x + w and y <= xy[1] <= y + h


# ----------------------------------------------------------------------
def test_r1_tables():
    env = RestaurantEnvironment(num_staff=0, auto_customers=False)
    labels = [t.label for t in env.tables]
    assert len(labels) == 17 and len(set(labels)) == 17
    assert all(len(t.chairs) >= 2 and len(t.seats) == t.capacity for t in env.tables)
    for t in env.tables:
        assert env.find_table_at_point(*t.center) is t
    return f"PASS (17 bàn đánh số {labels[0]}..{labels[-1]}, {sum(t.capacity for t in env.tables)} ghế, bấm trúng bàn được)"


def test_r3_add_remove_robots():
    env, fleet, book, disp = make_world(n_robots=1)
    for _ in range(cfg.FLEET_MAX_ROBOTS + 2):
        fleet.add_robot()
    assert len(fleet.agents) == cfg.FLEET_MAX_ROBOTS
    assert sorted(a.bay_idx for a in fleet.agents) == list(range(cfg.FLEET_MAX_ROBOTS))
    agent, msg = fleet.add_robot()
    assert agent is None
    t = run(fleet, disp, 0.0, 2.0)
    for _ in range(cfg.FLEET_MAX_ROBOTS + 2):
        fleet.remove_robot()
    assert len(fleet.agents) == cfg.FLEET_MIN_ROBOTS
    a, _ = fleet.add_robot()
    assert a is not None and len(fleet.agents) == 2
    run(fleet, disp, t, 1.0)
    return f"PASS (thêm tới {cfg.FLEET_MAX_ROBOTS}, bớt về {cfg.FLEET_MIN_ROBOTS}, thêm lại được)"


def test_r4_r6_auto_roundtrip_kitchen():
    env, fleet, book, disp = make_world(n_robots=1)
    tbl = env.get_table_by_label("B9")
    call, is_new = disp.call_table(tbl, 0.0)
    assert is_new
    states = []
    agent = fleet.agents[0]

    def track():
        if not states or states[-1] != agent.state:
            states.append(agent.state)
        return call.status == DONE and agent.state == "IDLE"

    t = run(fleet, disp, 0.0, 120.0, until=track)
    for s in ("TO_PICKUP", "LOADING", "DELIVERING", "SERVING", "RETURNING", "IDLE"):
        assert s in states, f"Thiếu trạng thái {s}: {states}"
    assert call.status == DONE and call.robot_name == agent.name
    assert agent.is_at_home() and in_rect(agent.robot.position, cfg.ZONE_ROBOT_BAY)
    assert agent.robot.is_charging, "Robot ở ô đỗ phải đang sạc"
    assert fleet.total_collisions() == 0
    return f"PASS ({' -> '.join(states)} trong {t:.1f}s, về ô {agent.home_label} cạnh bếp)"


def test_r5_manual_mode():
    env, fleet, book, disp = make_world(n_robots=2)
    disp.call_table(env.get_table_by_label("B8"), 0.0)
    fleet.select_robot(1)
    manual = fleet.selected_agent
    manual.set_mode("MANUAL")
    x0, y0 = manual.robot.position
    # Robot 2 đứng ở hàng trên, quay mặt về phía nam -> tiến 2 s
    t = run(fleet, disp, 0.0, 2.0, manual_cmd=(cfg.MANUAL_V_SPEED, 0.0, 0.0))
    moved = math.hypot(manual.robot.x - x0, manual.robot.y - y0)
    assert moved > 0.8, f"Robot lái tay không di chuyển ({moved:.2f} m)"
    extra = ""
    if manual.robot.KIND == "OMNI":
        # Omni: đi ngang sang trái 1 s mà hướng mũi không đổi
        f0 = manual.robot.front_angle
        x1, y1 = manual.robot.position
        t = run(fleet, disp, t, 1.0, manual_cmd=(0.0, cfg.MANUAL_STRAFE_SPEED, 0.0))
        side = math.hypot(manual.robot.x - x1, manual.robot.y - y1)
        assert side > 0.3, f"Omni không đi ngang được ({side:.2f} m)"
        assert abs(manual.robot.front_angle - f0) < 1e-6, "Đi ngang mà robot lại quay"
        extra = f", đi ngang {side:.2f} m không quay"
    # Lái thẳng vào tường phía nam khu tập kết 10 s: không được xuyên tường
    t = run(fleet, disp, t, 10.0, manual_cmd=(cfg.MANUAL_V_SPEED, 0.0, 0.0))
    col, _ = env.check_robot_collision(manual.robot.x, manual.robot.y, manual.robot.radius, include_pedestrians=False)
    assert not col, "Robot lái tay xuyên vào tường"
    other = fleet.agents[0]
    assert other.mode == "AUTO" and other.state != "IDLE", "Robot còn lại phải tự động nhận việc"
    assert manual.active_call_id is None
    return f"PASS (lái tay đi {moved:.2f} m{extra}, chặn ở tường; {other.name} vẫn tự động: {other.state})"


def test_r7_toggle_algorithm():
    env, fleet, book, disp = make_world(n_robots=2)
    disp.call_table(env.get_table_by_label("P1"), 0.0)
    # Đổi thuật toán khi robot đang trên đường mang món tới bàn
    t = run(fleet, disp, 0.0, 30.0, until=lambda: any(a.state == "DELIVERING" for a in fleet.agents))
    t = run(fleet, disp, t, 1.0)
    assert fleet.toggle_algorithm(t) == "Dijkstra"
    assert all(a.navigator.algorithm == "Dijkstra" for a in fleet.agents)
    busy = [a for a in fleet.agents if a.navigator.current_plan is not None and a.navigator.goal is not None]
    assert busy and all(a.navigator.current_plan.algorithm.upper().startswith("DIJ") for a in busy)
    assert fleet.toggle_algorithm(t) == "A*"
    return "PASS (cả đội đổi A* <-> Dijkstra, đường đang đi được lập lại bằng thuật toán mới)"


def test_r9_table_call_dedup():
    env, fleet, book, disp = make_world(n_robots=1)
    tbl = env.get_table_by_label("B1")
    c1, new1 = disp.call_table(tbl, 0.0)
    c2, new2 = disp.call_table(tbl, 1.0)
    assert new1 and not new2 and c1 is c2 and len(book.calls) == 1
    # Khách tự bấm nút tại bàn
    env._pending_calls.append("B2")
    disp.step(cfg.DT, 1.0)
    assert book.active_call_for_table("B2") is not None
    return "PASS (bấm bàn tạo lượt gọi; bấm lại không tạo trùng; nút gọi của khách được ghi nhận)"


def test_r10_storage_and_schedule():
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, "orders.db")
        env, fleet, book, disp = make_world(n_robots=1, db=db)
        # Lập lịch: VIP trước, sau đó ai gọi trước phục vụ trước
        disp.call_table(env.get_table_by_label("B3"), 0.0)
        disp.call_table(env.get_table_by_label("B5"), 1.0)
        disp.call_table(env.get_table_by_label("VIP 2"), 2.0)
        order = [c.table_label for c in book.queue_order(3.0)]
        assert order == ["VIP 2", "B3", "B5"], order
        t = run(fleet, disp, 3.0, 0.2)
        a = fleet.agents[0]
        assert a.target_table_label == "VIP 2"
        vip_call = book.calls[a.active_call_id]
        assert vip_call.status == ASSIGNED and vip_call.eta_s is not None and vip_call.eta_s > 0
        plan = disp.plan_preview(t)
        assert [c.table_label for c, _ in plan] == ["B3", "B5"]
        # Robot chuyển lái tay giữa chừng -> bàn quay lại hàng chờ
        a.set_mode("MANUAL", t)
        t = run(fleet, disp, t, 0.2)
        assert vip_call.status == WAITING and vip_call.robot_name is None
        a.set_mode("AUTO", t)
        t = run(fleet, disp, t, 0.2)
        assert vip_call.status in (ASSIGNED, DELIVERING)
        # Lưu xuống đĩa, mở lại như một lần chạy mới -> nạp lại 3 bàn chưa phục vụ
        book.store.close()
        time.sleep(1.1)                              # phiên mới có mã thời gian khác
        book2 = OrderBook(OrderStore(db))
        restored = book2.restore_pending(env.tables)
        assert sorted(restored) == ["B3", "B5", "VIP 2"], restored
        assert all(c.source == "KHOI_PHUC" for c in book2.active_calls())
        rows = book2.store.history_count()
        book2.store.close()
    return f"PASS (VIP 2 -> B3 -> B5; ETA {vip_call.eta_s:.0f}s; trả về hàng chờ khi lái tay; nạp lại 3 bàn từ SQLite, {rows} bản ghi)"


def test_remove_robot_requeues():
    env, fleet, book, disp = make_world(n_robots=2)
    call, _ = disp.call_table(env.get_table_by_label("B10"), 0.0)
    t = run(fleet, disp, 0.0, 0.5)
    holder = next(a for a in fleet.agents if a.active_call_id == call.call_id)
    idx = fleet.agents.index(holder)
    disp.release_robot(holder, t)
    fleet.remove_robot(idx)
    assert call.status == WAITING
    t = run(fleet, disp, t, 0.5)
    assert call.status == ASSIGNED and call.robot_name != holder.name
    return f"PASS (bớt {holder.name} đang phục vụ -> bàn B10 giao lại cho {call.robot_name})"


def test_low_battery_returns_to_bay():
    env, fleet, book, disp = make_world(n_robots=1)
    a = fleet.agents[0]
    a.send_to_point((13.7, 7.8), 0.0)
    t = run(fleet, disp, 0.0, 30.0, until=lambda: a.state == "IDLE")
    assert not a.is_at_home()
    msg = a.trigger_test_low_battery(t)
    assert a.state == "GOING_TO_CHARGE", msg
    t = run(fleet, disp, t, 60.0, until=lambda: a.state == "IDLE" and a.is_at_home())
    assert a.is_at_home() and a.robot.battery_pct >= cfg.BATTERY_RESUME_LEVEL
    return f"PASS (pin 18% -> tự về ô {a.home_label}, sạc lên {a.robot.battery_pct:.0f}%)"


def test_ui_render_all_layers():
    import pygame
    from ui_pygame import RestaurantUI
    env, fleet, book, disp = make_world(n_robots=3, staff=2, customers=True)
    disp.call_table(env.get_table_by_label("B7"), 0.0)
    t = run(fleet, disp, 0.0, 5.0)
    ui = RestaurantUI(env)
    for k in ui.layers:
        ui.layers[k] = True
    ui.show_help = True
    t0 = time.perf_counter()
    for _ in range(30):
        ui.render(fleet, disp, t, 60.0)
    fps = 30 / (time.perf_counter() - t0)
    keys = {b.key for b in ui.buttons}
    for k in ("algo", "kind", "mode", "home", "add_robot", "rem_robot", "customers", "pause", "layer_lidar", "layer_loc", "select_0"):
        assert k in keys, f"Thiếu nút {k}"
    assert ui.screen_to_world(0, cfg.MAP_PIXEL_H - 1) is not None
    assert ui.screen_to_world(cfg.MAP_PIXEL_W + 5, 10) is None
    ui.quit()
    assert fps >= 20.0, f"Vẽ quá chậm: {fps:.1f} FPS"
    return f"PASS (vẽ đủ mọi lớp + trợ giúp, {len(keys)} nút, {fps:.0f} FPS khi bật mọi lớp)"


def test_robot_kind_toggle():
    env, fleet, book, disp = make_world(n_robots=2)
    start_kind = fleet.robot_kind
    disp.call_table(env.get_table_by_label("B6"), 0.0)
    agent = fleet.agents[0]
    t = run(fleet, disp, 0.0, 60.0, until=lambda: agent.state == "DELIVERING")
    assert agent.state == "DELIVERING", agent.state
    xy0, f0 = agent.robot.position, agent.robot.front_angle
    kind = fleet.toggle_robot_kind()
    assert kind != start_kind and all(a.robot.KIND == kind and a.navigator.robot_kind == kind for a in fleet.agents)
    assert math.hypot(agent.robot.x - xy0[0], agent.robot.y - xy0[1]) < 1e-9
    assert abs(math.remainder(agent.robot.front_angle - f0, 2 * math.pi)) < 1e-9
    t = run(fleet, disp, t, 90.0, until=lambda: agent.state in ("RETURNING", "IDLE"))
    assert agent.deliveries_completed == 1, f"Đổi loại robot giữa chừng thì không giao xong ({agent.state})"
    assert fleet.total_collisions() == 0
    names = " -> ".join(cfg.ROBOT_KIND_TEXT[k] for k in (start_kind, kind))
    return f"PASS ({names} khi đang mang món, vẫn giao xong B6 lúc {t:.1f}s, 0 va chạm)"


def test_localization_mcl():
    env, fleet, book, disp = make_world(n_robots=3, staff=2, customers=True)
    for lbl in ("VIP 1", "P2", "B3"):
        disp.call_table(env.get_table_by_label(lbl), 0.0)
    errs, odoms, t = [], [], 0.0
    for _ in range(int(80.0 / cfg.DT)):
        t += cfg.DT
        fleet.step(cfg.DT, t)
        disp.step(cfg.DT, t)
        for a in fleet.agents:
            errs.append(a.localizer.err_est)
            odoms.append(a.localizer.err_odom)
    mean_e = sum(errs) / len(errs)
    max_e = max(errs)
    max_o = max(odoms)
    assert mean_e < 0.06, f"MCL sai trung bình {mean_e * 100:.1f} cm"
    assert max_e < 0.25, f"MCL sai lớn nhất {max_e * 100:.1f} cm"
    assert max_o > 4 * max_e, "Odometry đơn thuần phải trôi nhiều hơn MCL"
    assert fleet.total_collisions() == 0
    return (f"PASS (80s, 3 robot: MCL sai TB {mean_e * 100:.1f} cm / max {max_e * 100:.1f} cm; "
            f"chỉ odometry trôi tới {max_o * 100:.0f} cm)")


def test_end_to_end_busy_restaurant():
    env, fleet, book, disp = make_world(n_robots=4, staff=cfg.PEOPLE_STAFF_COUNT, customers=True)
    t = run(fleet, disp, 0.0, 150.0)
    done = len(book.done_calls())
    early = [c for c in book.calls.values() if c.created_s < 80.0]
    assert early and all(c.status == DONE for c in early), [(c.table_label, c.status) for c in early]
    assert all(c.wait_s(t) < 70.0 for c in book.calls.values() if c.status == WAITING), "Có bàn chờ quá lâu chưa có robot"
    assert fleet.total_collisions() == 0 and fleet.robot_robot_collision_count == 0
    return (f"PASS (150s: {len(book.calls)} lượt gọi, phục vụ {done}, chờ TB {book.avg_wait_done_s():.0f}s, "
            f"0 va chạm, {fleet.total_replans()} lần lập lại đường)")


if __name__ == "__main__":
    tests = [
        ("R1  Bàn cố định, có ghế, đánh số", test_r1_tables),
        ("R3  Thêm / bớt robot", test_r3_add_remove_robots),
        ("R4+R6 Tự động Bếp -> Bàn -> về ô đỗ cạnh bếp", test_r4_r6_auto_roundtrip_kitchen),
        ("R5  Lái tay", test_r5_manual_mode),
        ("R7  Đổi A* <-> Dijkstra", test_r7_toggle_algorithm),
        ("R9  Bàn gọi robot", test_r9_table_call_dedup),
        ("R10 Lưu trữ SQLite + lập lịch", test_r10_storage_and_schedule),
        ("R10 Bớt robot đang phục vụ -> giao lại", test_remove_robot_requeues),
        ("Đổi loại robot omni <-> vi sai", test_robot_kind_toggle),
        ("Định vị odometry + MCL", test_localization_mcl),
        ("Pin yếu -> về ô đỗ sạc", test_low_battery_returns_to_bay),
        ("Giao diện vẽ mọi lớp", test_ui_render_all_layers),
        ("Tổng hợp: nhà hàng đông khách 150 s", test_end_to_end_busy_restaurant),
    ]
    print(f"Loại robot: {cfg.ROBOT_KIND_TEXT[cfg.ROBOT_KIND]}\n")
    failed = 0
    for name, fn in tests:
        try:
            print(f"[OK]   {name}: {fn()}", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
    print(f"\nSUMMARY: {len(tests) - failed}/{len(tests)} PASSED")
    sys.exit(1 if failed else 0)
