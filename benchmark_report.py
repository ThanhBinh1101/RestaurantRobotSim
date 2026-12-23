"""
benchmark_report.py — Stage 4 BTL Performance Benchmark & Publication-Ready Chart Generator.

Provides two capabilities for the Mobile Robot BTL Report:
  1. `run_btl_benchmark(output_dir)`:
     Executes controlled, identically seeded 5-robot restaurant simulations comparing:
       - A* + DWA (Vi sai 2 bánh)
       - Dijkstra + DWA (Vi sai 2 bánh)
       - A* + DWA (Omni 3 bánh)
       - Dijkstra + DWA (Omni 3 bánh)
     Records exact BTL metrics (completion time, total distance, global planner nodes expanded
     & planning time, velocity smoothness RMS Δv & RMS Δω, LiDAR near-misses, truth collisions,
     re-planning count, battery usage) and exports:
       - `btl_benchmark_summary.csv`
       - `btl_missions_detail.csv`
       - `chart_1_astar_vs_dijkstra.png`  (Primary BTL comparison: A* + DWA vs Dijkstra + DWA)
       - `chart_2_diff_vs_omni.png`       (Kinematics comparison: Vi sai 2 bánh vs Omni 3 bánh)
  2. `export_live_session_report(fleet, order_manager, sim_time, output_dir)`:
     Instantly exports the current interactive session's mission logs (`live_session_missions.csv`)
     and a clean 4-panel session summary chart (`live_session_summary.png`) when clicking `[E] Xuất BTL`.

Run standalone from workspace root:
    .\\.venv\\Scripts\\python.exe RestaurantRobotSim\\benchmark_report.py
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import csv
import math
import sys

# Ensure standalone CLI execution finds sibling modules cleanly
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
from costmap import GlobalCostmap
from dispatcher import OrderDispatcher
from environment import RestaurantEnvironment
from fleet import FleetManager
from orders import OrderManager, format_vnd


DEFAULT_REPORT_DIR = _ROOT / "data" / "reports"

# Controlled multi-zone benchmark order suite (10 orders spanning VIP 1, VIP 2, Patio P1-P3 & Main Dining)
BENCHMARK_ORDER_SUITE: Tuple[Tuple[str, int, float], ...] = (
    ("VIP 1", 6, 1.0),
    ("VIP 2", 4, 1.2),
    ("P1", 5, 0.8),
    ("P2", 3, 1.4),
    ("P3", 2, 1.6),
    ("B5", 1, 1.0),
    ("B7", 0, 1.2),
    ("B9", 0, 1.5),
    ("B3", 3, 1.8),
    ("B11", 4, 2.0),
)


@dataclass
class ScenarioMetrics:
    label: str
    algorithm: str
    robot_type: str
    orders_completed: int
    total_orders: int
    completion_time_s: float
    total_distance_m: float
    avg_nodes_expanded: float
    avg_plan_time_ms: float
    rms_dv: float
    rms_dw: float
    near_miss_count: int
    collision_count: int
    robot_robot_collisions: int
    replan_count: int
    avg_battery_used_pct: float
    ontime_rate_pct: float
    missions: List[Dict[str, object]]


def _configure_matplotlib_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": "#FAF7F2",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#C7B8A1",
        "axes.grid": True,
        "grid.color": "#E4DACB",
        "grid.linestyle": "--",
        "grid.alpha": 0.75,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })


def run_single_benchmark_scenario(
    algorithm: str,
    robot_type: str,
    seed: int = 42,
    max_sim_time_s: float = 150.0,
) -> ScenarioMetrics:
    """Run one deterministic 5-robot restaurant benchmark scenario to completion."""
    init_poses = [p[:2] for p in cfg.FLEET_START_POSES]
    env = RestaurantEnvironment(
        num_initial_customers=0,
        num_initial_walkers=2,
        seed=seed,
        initial_robot_positions=init_poses,
        package_a_antijam=True,
    )
    # Seed 2 realistic dining parties (3 + 4 guests) as live dynamic pedestrians
    for sz in (3, 4):
        env.spawn_customer_group(group_size=sz, at_entrance=True, robot_positions=init_poses, enforce_user_limit=False)

    gcm = GlobalCostmap(env.width, env.height, env.static_aabbs)
    fleet = FleetManager(env, gcm, num_robots=5, algorithm=algorithm, robot_type=robot_type)
    om = OrderManager()
    disp = OrderDispatcher(env, fleet, om, auto_chef=True, auto_sim=False)

    # Enqueue identical controlled 10-order multi-zone suite
    target_order_ids = set()
    for lbl, m_idx, ck in BENCHMARK_ORDER_SUITE:
        o = disp.place_table_order(env.get_table_by_label(lbl), cfg.RESTAURANT_MENU[m_idx], sim_time=0.0)
        o.cook_remaining_s = float(ck)
        target_order_ids.add(o.order_id)

    t = 0.0
    max_steps = int(round(max_sim_time_s / cfg.DT))
    suite_done_t = max_sim_time_s
    for _ in range(max_steps):
        t += cfg.DT
        fleet.step(cfg.DT, t, pending_orders=len(om.get_queued_orders()))
        disp.step(cfg.DT, t)
        if all(om.orders[oid].status == "COMPLETED" for oid in target_order_ids):
            suite_done_t = t
            break

    # Collect per-mission records across all 5 robots
    all_missions: List[Dict[str, object]] = []
    nodes_list: List[int] = []
    plan_ms_list: List[float] = []
    for a in fleet.agents:
        for m in a.logger.completed_missions:
            nodes_list.append(m.nodes_expanded)
            plan_ms_list.append(m.planning_time_ms)
            all_missions.append({
                "scenario": f"{algorithm} ({robot_type})",
                "robot": a.name,
                "robot_type": a.robot_type,
                "algorithm": m.algorithm,
                "duration_s": round(m.duration_s, 3),
                "distance_m": round(m.distance_m, 3),
                "nodes_expanded": m.nodes_expanded,
                "planning_time_ms": round(m.planning_time_ms, 3),
                "replan_count": m.replan_count,
                "near_miss_count": m.near_miss_count,
                "collision_count": m.collision_count,
                "rms_dv": round(m.rms_dv, 4),
                "rms_dw": round(m.rms_dw, 4),
            })

    total_dist = sum(a.logger.total_distance_m for a in fleet.agents)
    avg_rms_dv = float(np.mean([a.logger.overall_rms_dv for a in fleet.agents]))
    avg_rms_dw = float(np.mean([a.logger.overall_rms_dw for a in fleet.agents]))
    total_nm = sum(a.logger.near_miss_count for a in fleet.agents)
    avg_batt_used = float(np.mean([a.robot.total_battery_consumed_pct for a in fleet.agents]))
    suite_done = sum(1 for oid in target_order_ids if om.orders[oid].status == "COMPLETED")
    suite_ontime = sum(
        1 for oid in target_order_ids
        if om.orders[oid].status == "COMPLETED" and not om.orders[oid].apology_sent
    )
    ontime_pct = 100.0 * suite_ontime / max(1, suite_done)

    kind_vn = "Vi sai 2B" if robot_type == cfg.ROBOT_TYPE_DIFF else "Omni 3B"
    return ScenarioMetrics(
        label=f"{algorithm} + DWA\n({kind_vn})",
        algorithm=algorithm,
        robot_type=robot_type,
        orders_completed=suite_done,
        total_orders=len(target_order_ids),
        completion_time_s=suite_done_t,
        total_distance_m=total_dist,
        avg_nodes_expanded=float(np.mean(nodes_list)) if nodes_list else 0.0,
        avg_plan_time_ms=float(np.mean(plan_ms_list)) if plan_ms_list else 0.0,
        rms_dv=avg_rms_dv,
        rms_dw=avg_rms_dw,
        near_miss_count=total_nm,
        collision_count=fleet.total_collisions(),
        robot_robot_collisions=fleet.robot_robot_collision_count,
        replan_count=fleet.total_replans(),
        avg_battery_used_pct=avg_batt_used,
        ontime_rate_pct=ontime_pct,
        missions=all_missions,
    )


def _annotate_bars(ax, bars, fmt: str = "{:.1f}", y_pad: float = 0.02) -> None:
    ylim = ax.get_ylim()
    span = max(ylim[1] - ylim[0], 1e-6)
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() * 0.5,
            h + span * y_pad,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#2A2420",
        )


def _plot_astar_vs_dijkstra(diff_astar: ScenarioMetrics, diff_dijk: ScenarioMetrics, out_path: Path) -> None:
    """Generate 4-panel publication-ready BTL chart: A* + DWA vs Dijkstra + DWA."""
    _configure_matplotlib_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=160)
    fig.suptitle(
        "SO SÁNH HIỆU NĂNG QUY HOẠCH QUỸ ĐẠO: A* + DWA  vs  DIJKSTRA + DWA\n"
        "(Hệ thống 5 Robot phục vụ Nhà hàng Phố cổ Hội An — 10 đơn đa khu vực + LiDAR-only)",
        fontsize=12.5,
        fontweight="bold",
        color="#5A2816",
        y=0.98,
    )

    labels = ["A* + DWA", "Dijkstra + DWA"]
    colors = ["#0B66A8", "#D96B16"]

    # Panel 1: Global Planner Efficiency (Avg Nodes Expanded & Planning Time)
    ax1 = axes[0, 0]
    x = np.arange(2)
    b1 = ax1.bar(x, [diff_astar.avg_nodes_expanded, diff_dijk.avg_nodes_expanded], width=0.46, color=colors, edgecolor="#2A2420")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Số nút duyệt TB / lần lập kế hoạch")
    ratio = diff_dijk.avg_nodes_expanded / max(diff_astar.avg_nodes_expanded, 1.0)
    ax1.set_title(f"1. Hiệu quả tìm đường toàn cục (A* ít nút hơn {ratio:.2f}×)")
    ax1.set_ylim(0, max(diff_astar.avg_nodes_expanded, diff_dijk.avg_nodes_expanded) * 1.24 + 10)
    _annotate_bars(ax1, b1, fmt="{:.0f} nút")
    ax1_r = ax1.twinx()
    ax1_r.plot(x, [diff_astar.avg_plan_time_ms, diff_dijk.avg_plan_time_ms], color="#8C1D24", marker="o", linewidth=2.2, label="Thời gian lập KH (ms)")
    ax1_r.set_ylabel("Thời gian tính toán TB (ms)", color="#8C1D24")
    ax1_r.tick_params(axis="y", labelcolor="#8C1D24")
    ax1_r.set_ylim(0, max(diff_astar.avg_plan_time_ms, diff_dijk.avg_plan_time_ms) * 1.45 + 0.5)
    ax1_r.grid(False)
    for xi, ms in zip(x, [diff_astar.avg_plan_time_ms, diff_dijk.avg_plan_time_ms]):
        ax1_r.annotate(
            f"{ms:.2f} ms",
            (xi, ms),
            textcoords="offset points",
            xytext=(0, -17),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#8C1D24",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFDF8", "edgecolor": "#8C1D24", "alpha": 0.92},
        )

    # Panel 2: Completion Time & Total Fleet Distance
    ax2 = axes[0, 1]
    w = 0.34
    b2a = ax2.bar(x - w / 2, [diff_astar.completion_time_s, diff_dijk.completion_time_s], width=w, color="#167644", edgecolor="#2A2420", label="Thời gian hoàn thành 10 đơn (s)")
    b2b = ax2.bar(x + w / 2, [diff_astar.total_distance_m, diff_dijk.total_distance_m], width=w, color="#C88A24", edgecolor="#2A2420", label="Tổng quãng đường 5 robot (m)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Giá trị (giây / mét)")
    ax2.set_title("2. Thời gian hoàn thành & Tổng quãng đường di chuyển")
    ax2.set_ylim(0, max(diff_astar.completion_time_s, diff_dijk.completion_time_s, diff_astar.total_distance_m, diff_dijk.total_distance_m) * 1.26)
    _annotate_bars(ax2, b2a, fmt="{:.1f}s")
    _annotate_bars(ax2, b2b, fmt="{:.1f}m")
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.92)

    # Panel 3: Velocity Smoothness (RMS Δv & RMS Δω — lower is smoother!)
    ax3 = axes[1, 0]
    b3a = ax3.bar(x - w / 2, [diff_astar.rms_dv, diff_dijk.rms_dv], width=w, color="#2C7BB6", edgecolor="#2A2420", label="RMS Δv (m/s²)")
    b3b = ax3.bar(x + w / 2, [diff_astar.rms_dw, diff_dijk.rms_dw], width=w, color="#7A4FA0", edgecolor="#2A2420", label="RMS Δω (rad/s²)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.set_ylabel("Độ biến thiên gia tốc (càng nhỏ càng mượt)")
    ax3.set_title("3. Độ mượt vận tốc (Velocity Smoothness)")
    ax3.set_ylim(0, max(diff_astar.rms_dv, diff_dijk.rms_dv, diff_astar.rms_dw, diff_dijk.rms_dw) * 1.30 + 0.1)
    _annotate_bars(ax3, b3a, fmt="{:.2f}")
    _annotate_bars(ax3, b3b, fmt="{:.2f}")
    ax3.legend(loc="upper right", fontsize=8, framealpha=0.92)

    # Panel 4: Safety & Robustness (Near-Misses, Re-plans & Truth Collisions)
    ax4 = axes[1, 1]
    w3 = 0.24
    b4a = ax4.bar(x - w3, [diff_astar.near_miss_count, diff_dijk.near_miss_count], width=w3, color="#E09B18", edgecolor="#2A2420", label="Suýt va chạm LiDAR")
    b4b = ax4.bar(x, [diff_astar.replan_count, diff_dijk.replan_count], width=w3, color="#208D9B", edgecolor="#2A2420", label="Số lần Re-planning")
    b4c = ax4.bar(x + w3, [diff_astar.collision_count, diff_dijk.collision_count], width=w3, color="#C92A32", edgecolor="#2A2420", label="Va chạm thực (Truth)")
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels)
    ax4.set_ylabel("Số lần ghi nhận")
    ax4.set_title("4. An toàn né vật cản động & Tái lập kế hoạch")
    ymax4 = max(diff_astar.near_miss_count, diff_dijk.near_miss_count, diff_astar.replan_count, diff_dijk.replan_count, 3)
    ax4.set_ylim(0, ymax4 * 1.35 + 1.0)
    _annotate_bars(ax4, b4a, fmt="{:.0f}")
    _annotate_bars(ax4, b4b, fmt="{:.0f}")
    _annotate_bars(ax4, b4c, fmt="{:.0f}")
    ax4.legend(loc="upper right", fontsize=8, framealpha=0.92)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_diff_vs_omni(results: List[ScenarioMetrics], out_path: Path) -> None:
    """Generate 4-panel chart comparing Differential 2-Wheel vs Omni 3-Wheel across A* & Dijkstra."""
    _configure_matplotlib_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), dpi=160)
    fig.suptitle(
        "SO SÁNH ĐỘNG HỌC ROBOT: VI SAI 2 BÁNH (DIFF)  vs  OMNI 3 BÁNH ĐA HƯỚNG (OMNI)\n"
        "(Trên cả 2 thuật toán A* + DWA và Dijkstra + DWA — 10 đơn hàng đa khu vực)",
        fontsize=12.5,
        fontweight="bold",
        color="#134C5C",
        y=0.98,
    )

    x = np.arange(len(results))
    xlabels = [r.label for r in results]
    bar_colors = ["#1F64B4", "#D96B16", "#1698A8", "#18A674"]

    # 1. Completion Time
    ax1 = axes[0, 0]
    b1 = ax1.bar(x, [r.completion_time_s for r in results], width=0.52, color=bar_colors, edgecolor="#2A2420")
    ax1.set_xticks(x); ax1.set_xticklabels(xlabels, fontsize=8.5)
    ax1.set_ylabel("Thời gian (s)")
    ax1.set_title("1. Thời gian hoàn thành 10 đơn hàng (càng thấp càng nhanh)")
    ax1.set_ylim(0, max(r.completion_time_s for r in results) * 1.24)
    _annotate_bars(ax1, b1, fmt="{:.1f}s")

    # 2. Total Fleet Distance
    ax2 = axes[0, 1]
    b2 = ax2.bar(x, [r.total_distance_m for r in results], width=0.52, color=bar_colors, edgecolor="#2A2420")
    ax2.set_xticks(x); ax2.set_xticklabels(xlabels, fontsize=8.5)
    ax2.set_ylabel("Tổng quãng đường (m)")
    ax2.set_title("2. Tổng quãng đường di chuyển cả đội 5 Robot")
    ax2.set_ylim(0, max(r.total_distance_m for r in results) * 1.24)
    _annotate_bars(ax2, b2, fmt="{:.1f}m")

    # 3. Velocity Smoothness (RMS Δv)
    ax3 = axes[1, 0]
    b3 = ax3.bar(x, [r.rms_dv for r in results], width=0.52, color=bar_colors, edgecolor="#2A2420")
    ax3.set_xticks(x); ax3.set_xticklabels(xlabels, fontsize=8.5)
    ax3.set_ylabel("RMS Δv (m/s²)")
    ax3.set_title("3. Độ mượt vận tốc tịnh tiến (RMS Δv)")
    ax3.set_ylim(0, max(r.rms_dv for r in results) * 1.28 + 0.05)
    _annotate_bars(ax3, b3, fmt="{:.2f}")

    # 4. Gross Battery Consumed & Truth Collisions
    ax4 = axes[1, 1]
    b4 = ax4.bar(x, [r.avg_battery_used_pct for r in results], width=0.52, color=bar_colors, edgecolor="#2A2420")
    ax4.set_xticks(x); ax4.set_xticklabels(xlabels, fontsize=8.5)
    ax4.set_ylabel("Tổng pin tiêu thụ TB (%)")
    tot_cols = sum(r.collision_count for r in results)
    ax4.set_title(f"4. Năng lượng tiêu thụ thực TB & An toàn (Tổng VC: {tot_cols})")
    ax4.set_ylim(0, max(r.avg_battery_used_pct for r in results) * 1.32 + 2.0)
    for bar, r in zip(b4, results):
        h = bar.get_height()
        ax4.text(
            bar.get_x() + bar.get_width() * 0.5,
            h + 0.8,
            f"{h:.1f}%\n({r.collision_count} VC)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#2A2420",
        )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_btl_benchmark(output_dir: Path = DEFAULT_REPORT_DIR, seed: int = 42) -> Dict[str, object]:
    """Run all 4 controlled scenarios, export CSV datasets & generate both BTL charts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("A*", cfg.ROBOT_TYPE_DIFF),
        ("Dijkstra", cfg.ROBOT_TYPE_DIFF),
        ("A*", cfg.ROBOT_TYPE_OMNI),
        ("Dijkstra", cfg.ROBOT_TYPE_OMNI),
    ]
    results: List[ScenarioMetrics] = [
        run_single_benchmark_scenario(alg, rtype, seed=seed) for alg, rtype in configs
    ]

    # 1. Export Summary CSV
    summary_csv = output_dir / "btl_benchmark_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "algorithm", "robot_type", "orders_completed", "total_orders",
            "completion_time_s", "total_distance_m", "avg_nodes_expanded",
            "avg_plan_time_ms", "rms_dv", "rms_dw", "near_miss_count",
            "collision_count", "robot_robot_collisions", "replan_count",
            "avg_battery_used_pct", "ontime_rate_pct",
        ])
        for r in results:
            w.writerow([
                r.algorithm, r.robot_type, r.orders_completed, r.total_orders,
                f"{r.completion_time_s:.2f}", f"{r.total_distance_m:.2f}",
                f"{r.avg_nodes_expanded:.1f}", f"{r.avg_plan_time_ms:.3f}",
                f"{r.rms_dv:.4f}", f"{r.rms_dw:.4f}", r.near_miss_count,
                r.collision_count, r.robot_robot_collisions, r.replan_count,
                f"{r.avg_battery_used_pct:.2f}", f"{r.ontime_rate_pct:.1f}",
            ])

    # 2. Export Detailed Mission CSV
    detail_csv = output_dir / "btl_missions_detail.csv"
    with detail_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        cols = [
            "scenario", "robot", "robot_type", "algorithm", "duration_s",
            "distance_m", "nodes_expanded", "planning_time_ms",
            "replan_count", "near_miss_count", "collision_count", "rms_dv", "rms_dw",
        ]
        w.writerow(cols)
        for r in results:
            for row in r.missions:
                w.writerow([row[c] for c in cols])

    # 3. Generate High-DPI Publication Charts
    chart_alg = output_dir / "chart_1_astar_vs_dijkstra.png"
    chart_kin = output_dir / "chart_2_diff_vs_omni.png"
    _plot_astar_vs_dijkstra(results[0], results[1], chart_alg)
    _plot_diff_vs_omni(results, chart_kin)

    return {
        "results": results,
        "summary_csv": summary_csv,
        "detail_csv": detail_csv,
        "chart_astar_vs_dijkstra": chart_alg,
        "chart_diff_vs_omni": chart_kin,
    }


def export_live_session_report(
    fleet: FleetManager,
    order_manager: OrderManager,
    sim_time: float,
    output_dir: Path = DEFAULT_REPORT_DIR,
) -> Tuple[Path, Path]:
    """Fast (<0.4s) export of current live interactive session CSV + 4-panel telemetry chart."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "live_session_missions.csv"
    chart_path = output_dir / "live_session_summary.png"

    # 1. Write live session per-mission + per-robot CSV
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "robot", "robot_type", "algorithm", "duration_s", "distance_m",
            "nodes_expanded", "planning_time_ms", "replan_count",
            "near_miss_count", "collision_count", "rms_dv", "rms_dw",
        ])
        for a in fleet.agents:
            for m in a.logger.completed_missions:
                w.writerow([
                    a.name, a.robot_type, m.algorithm, f"{m.duration_s:.3f}", f"{m.distance_m:.3f}",
                    m.nodes_expanded, f"{m.planning_time_ms:.3f}", m.replan_count,
                    m.near_miss_count, m.collision_count, f"{m.rms_dv:.4f}", f"{m.rms_dw:.4f}",
                ])

    # 2. Generate quick 4-panel per-robot live session telemetry chart
    _configure_matplotlib_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=135)
    ontime_pct = (
        100.0 * (order_manager.completed_count - order_manager.late_completed_count) / order_manager.completed_count
        if order_manager.completed_count > 0
        else 100.0
    )
    fig.suptitle(
        f"BÁO CÁO PHIÊN MÔ PHỎNG TRỰC TIẾP (t = {sim_time:.1f}s | {fleet.algorithm} + DWA)\n"
        f"Đơn xong: {order_manager.completed_count} | Đúng giờ: {ontime_pct:.0f}% | Doanh thu: {format_vnd(order_manager.total_revenue_vnd)}",
        fontsize=11.5,
        fontweight="bold",
        color="#5A2816",
        y=0.98,
    )
    names = [f"{a.name}\n({a.robot_type})" for a in fleet.agents]
    cols = [tuple(c / 255.0 for c in a.color_rgb) for a in fleet.agents]
    x = np.arange(len(fleet.agents))

    # Panel 1: Distance per robot
    ax1 = axes[0, 0]
    dists = [a.logger.total_distance_m for a in fleet.agents]
    b1 = ax1.bar(x, dists, width=0.52, color=cols, edgecolor="#2A2420")
    ax1.set_xticks(x); ax1.set_xticklabels(names)
    ax1.set_ylabel("Quãng đường (m)")
    ax1.set_title("Quãng đường di chuyển từng Robot")
    ax1.set_ylim(0, max(dists + [1.0]) * 1.28)
    _annotate_bars(ax1, b1, fmt="{:.1f}m")

    # Panel 2: Deliveries & Battery remaining
    ax2 = axes[0, 1]
    batts = [a.robot.battery_pct for a in fleet.agents]
    b2 = ax2.bar(x, batts, width=0.52, color=cols, edgecolor="#2A2420")
    ax2.set_xticks(x); ax2.set_xticklabels(names)
    ax2.set_ylabel("Pin hiện tại (%)")
    ax2.set_title("Mức pin còn lại & Số lượt giao hàng")
    ax2.set_ylim(0, 118)
    for bar, a in zip(b2, fleet.agents):
        ax2.text(
            bar.get_x() + bar.get_width() * 0.5,
            bar.get_height() + 2.5,
            f"{a.robot.battery_pct:.0f}%\n({a.deliveries_completed} lượt)",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold",
        )

    # Panel 3: Smoothness RMS Δv
    ax3 = axes[1, 0]
    rmsv = [a.logger.overall_rms_dv for a in fleet.agents]
    b3 = ax3.bar(x, rmsv, width=0.52, color=cols, edgecolor="#2A2420")
    ax3.set_xticks(x); ax3.set_xticklabels(names)
    ax3.set_ylabel("RMS Δv (m/s²)")
    ax3.set_title("Độ mượt vận tốc (RMS Δv — thấp hơn là mượt hơn)")
    ax3.set_ylim(0, max(rmsv + [0.5]) * 1.32)
    _annotate_bars(ax3, b3, fmt="{:.2f}")

    # Panel 4: Safety (Near-miss, Replans, Collisions)
    ax4 = axes[1, 1]
    w3 = 0.25
    nms = [a.logger.near_miss_count for a in fleet.agents]
    rps = [a.navigator.replan_count for a in fleet.agents]
    cls = [a.logger.collision_count for a in fleet.agents]
    ax4.bar(x - w3, nms, width=w3, color="#E09B18", edgecolor="#2A2420", label="Suýt VC LiDAR")
    ax4.bar(x, rps, width=w3, color="#208D9B", edgecolor="#2A2420", label="Re-plan")
    ax4.bar(x + w3, cls, width=w3, color="#C92A32", edgecolor="#2A2420", label="Va chạm thực")
    ax4.set_xticks(x); ax4.set_xticklabels(names)
    ax4.set_ylabel("Số lần")
    ax4.set_title("Chỉ số an toàn & Tái lập kế hoạch")
    ax4.set_ylim(0, max(nms + rps + cls + [2]) * 1.35 + 1.0)
    ax4.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    fig.savefig(chart_path, dpi=135)
    plt.close(fig)
    return csv_path, chart_path


if __name__ == "__main__":
    print("Đang chạy benchmark chuẩn BTL (4 kịch bản: A*/Dijkstra × Vi sai/Omni)...")
    out = run_btl_benchmark()
    print("\n=== TỔNG HỢP KẾT QUẢ BENCHMARK BTL (10 ĐƠN ĐA KHU VỰC) ===")
    for r in out["results"]:
        print(
            f"  - {r.algorithm:8s} | {r.robot_type:4s} | Done={r.orders_completed}/{r.total_orders} "
            f"| Time={r.completion_time_s:5.1f}s | Dist={r.total_distance_m:6.1f}m "
            f"| Nodes={r.avg_nodes_expanded:6.1f} ({r.avg_plan_time_ms:4.2f}ms) "
            f"| RMS_dv={r.rms_dv:.3f} | NearMiss={r.near_miss_count:2d} | Replans={r.replan_count:2d} | Cols={r.collision_count}"
        )
    print(f"\nCSV Summary : {out['summary_csv']}")
    print(f"CSV Detail  : {out['detail_csv']}")
    print(f"Chart 1     : {out['chart_astar_vs_dijkstra']}")
    print(f"Chart 2     : {out['chart_diff_vs_omni']}")
