"""
benchmark_planners.py — So sánh A* và Dijkstra trên bản đồ nhà hàng.

Các tuyến đo: quầy ra món -> từng bàn, từng trạm sạc -> quầy ra món, và bàn -> bàn (nhiều cặp).
Mỗi tuyến chạy cả hai thuật toán trên CÙNG costmap, lặp REPEAT lần và lấy thời gian nhỏ nhất.

Kết quả:
  results/benchmark_planners.csv   — một dòng / tuyến / thuật toán
  results/benchmark_planners.png   — số ô duyệt & thời gian theo độ dài đường đi

Chạy:  python tools/benchmark_planners.py
"""

import csv
import math
import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg  # noqa: E402
from costmap import GlobalCostmap  # noqa: E402
from environment import RestaurantEnvironment  # noqa: E402
from planners import AStarPlanner, DijkstraPlanner  # noqa: E402

REPEAT = 3
OUT_DIR = ROOT / "results"

# Bảng màu: xanh dương (A*) / cam (Dijkstra), chữ & lưới trung tính
COL_ASTAR = "#257de0"
COL_DIJK = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def path_length(path):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))


def build_routes(env):
    pickup = ("Quầy ra món", env.kitchen_pickup)
    tables = [(t.label, t.service_point) for t in env.tables]
    routes = [(pickup[0], lbl, pickup[1], pt) for lbl, pt in tables]
    routes += [(f"S{i}", pickup[0], bay, pickup[1]) for i, bay in enumerate(cfg.ROBOT_BAYS, start=1)]
    # Bàn -> bàn: mỗi bàn tới bàn cách nó 5 vị trí trong danh sách (đủ đa dạng, không trùng lặp)
    n = len(tables)
    routes += [(tables[i][0], tables[(i + 5) % n][0], tables[i][1], tables[(i + 5) % n][1]) for i in range(n)]
    return routes


def run():
    env = RestaurantEnvironment(num_staff=0, num_customers=0, auto_customers=False, seed=1)
    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    planners = {"A*": AStarPlanner(gcm), "Dijkstra": DijkstraPlanner(gcm)}
    rows = []
    for src, dst, a, b in build_routes(env):
        for name, pl in planners.items():
            best = None
            for _ in range(REPEAT):
                res = pl.plan(a, b)
                if best is None or res.planning_time_ms < best.planning_time_ms:
                    best = res
            rows.append({
                "tu": src, "den": dst, "thuat_toan": name, "thanh_cong": int(best.success),
                "do_dai_m": round(path_length(best.path), 3), "o_duyet": best.nodes_expanded,
                "thoi_gian_ms": round(best.planning_time_ms, 3),
            })
    return rows, gcm


def summarize(rows):
    by = {"A*": [r for r in rows if r["thuat_toan"] == "A*"], "Dijkstra": [r for r in rows if r["thuat_toan"] == "Dijkstra"]}
    a, d = by["A*"], by["Dijkstra"]
    same_len = sum(1 for x, y in zip(a, d) if abs(x["do_dai_m"] - y["do_dai_m"]) < 0.05)
    # Lưới 8 hướng có nhiều đường cùng chi phí; hai thuật toán có thể chọn đường khác nhau rồi làm mượt
    # khác nhau -> độ dài sau làm mượt chênh rất ít.
    max_diff = max(abs(x["do_dai_m"] - y["do_dai_m"]) / max(y["do_dai_m"], 1e-6) for x, y in zip(a, d))
    mean = lambda rs, k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
    ratio_nodes = mean(d, "o_duyet") / mean(a, "o_duyet")
    ratio_time = mean(d, "thoi_gian_ms") / mean(a, "thoi_gian_ms")
    lines = [
        f"Số tuyến: {len(a)} (thành công A* {sum(r['thanh_cong'] for r in a)}, Dijkstra {sum(r['thanh_cong'] for r in d)})",
        f"Cùng độ dài đường đi (±5 cm): {same_len}/{len(a)} — chênh lớn nhất {max_diff * 100:.1f}%",
        f"Ô duyệt TB:   A* {mean(a, 'o_duyet'):8.0f}   Dijkstra {mean(d, 'o_duyet'):8.0f}   (Dijkstra gấp {ratio_nodes:.1f} lần)",
        f"Thời gian TB: A* {mean(a, 'thoi_gian_ms'):8.2f} ms Dijkstra {mean(d, 'thoi_gian_ms'):8.2f} ms (Dijkstra gấp {ratio_time:.1f} lần)",
    ]
    return lines, ratio_nodes, ratio_time


def plot(rows, ratio_nodes, ratio_time, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": TEXT,
                         "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=130)
    panels = (("o_duyet", "Số ô duyệt", f"Dijkstra duyệt nhiều gấp {ratio_nodes:.1f} lần A*"),
              ("thoi_gian_ms", "Thời gian lập kế hoạch (ms)", f"Dijkstra chậm gấp {ratio_time:.1f} lần A*"))
    for ax, (key, ylabel, title) in zip(axes, panels):
        for name, col in (("Dijkstra", COL_DIJK), ("A*", COL_ASTAR)):
            rs = [r for r in rows if r["thuat_toan"] == name and r["thanh_cong"]]
            ax.scatter([r["do_dai_m"] for r in rs], [r[key] for r in rs], s=34, color=col,
                       edgecolors="white", linewidths=1.2, label=name, zorder=3)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT)
        ax.set_xlabel("Độ dài đường đi (m)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#cccccc")
        ax.legend(frameon=False, loc="upper left")
    fig.suptitle("A* và Dijkstra trên cùng costmap nhà hàng — 39 tuyến, đường đi gần như bằng nhau", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    rows, _ = run()
    out_csv = OUT_DIR / "benchmark_planners.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines, rn, rt = summarize(rows)
    out_png = OUT_DIR / "benchmark_planners.png"
    plot(rows, rn, rt, out_png)
    print("\n".join(lines))
    print(f"\nĐã ghi: {os.path.relpath(out_csv, ROOT)}, {os.path.relpath(out_png, ROOT)}")


if __name__ == "__main__":
    main()
