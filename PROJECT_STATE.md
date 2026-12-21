# PROJECT_STATE.md — Mô phỏng robot phục vụ nhà hàng

Tài liệu trạng thái dự án: kiến trúc, quy ước, đối chiếu yêu cầu đồ án và tiến độ.

## 1. Trạng thái hiện tại
- **Đã xong:** tinh gọn theo đúng yêu cầu của thầy (bỏ đầu bếp/món ăn/bảo vệ/hàng chờ/5 cửa ra),
  thêm khu tập kết robot cạnh bếp, thêm/bớt robot khi chạy, lưu trữ SQLite + lập lịch, giao diện mới.
- **Kiểm thử:** `tests/test_navigation.py` (13 bài, lõi điều hướng) + `tests/test_requirements.py` (11 bài, theo yêu cầu).
- **Tiếp theo (đề xuất):** chạy benchmark A*+DWA vs Dijkstra+DWA, xuất CSV + biểu đồ matplotlib cho báo cáo, viết `README.md`.
- **Môi trường:** Python 3.10, `numpy`, `pygame` (thêm `matplotlib` cho phần báo cáo). Chạy: `python main.py`.

## 2. Đối chiếu yêu cầu đồ án

| # | Yêu cầu | Cách đáp ứng | Kiểm thử |
|---|---|---|---|
| 1 | Bàn cố định, có ghế, đánh số | 17 bàn B1–B12, P1–P3, VIP 1–2 (102 ghế) trong `config.build_restaurant_tables()` | R1, nav-3 |
| 2 | Người di chuyển liên tục | `environment.py`: khách vào → ngồi → ra; nhân viên đi tuần | nav-5, nav-13 |
| 3 | Nhiều robot | 1..8 robot, nút/phím `+` `−` (`FleetManager.add_robot/remove_robot`) | R3 |
| 4 | Điểm tập kết: nhà bếp | 5 trạm sạc S1–S5 sát tường bếp, cạnh quầy ra món; robot chờ và sạc tại đây | R4+R6 |
| 5 | Manual: chọn robot, lái tay | Bấm robot / phím 1–8, `Tab`, `WASD`/mũi tên; chặn đâm tường | R5 |
| 6 | Auto: bếp → bàn → bếp | Máy trạng thái trong `robot_agent.py` | R4+R6 |
| 7 | A*, Dijkstra + DWA | `planners.py`; phím `G` đổi thuật toán cho cả đội | nav-3, R7 |
| 8 | Né vật cản bằng LiDAR, bản đồ cục bộ | `lidar.py`, `costmap.LocalCostmap` (theo dõi cụm vật cản động), bản đồ chiếm dụng log-odds | nav-4, 7, 8, 9 |
| 9 | Bàn gọi robot (gọi món) | Khách ngồi xuống tự bấm gọi; hoặc bấm chuột vào bàn | R9 |
| 10 | Lưu bàn chưa phục vụ + lập kế hoạch | `orders.py` (SQLite `data/orders.db`, nạp lại khi khởi động), `dispatcher.py` (VIP trước → FIFO, chọn robot chi phí nhỏ nhất, ETA, kế hoạch dự kiến) | R10 |

## 3. Kiến trúc module

| Module | Vai trò |
|---|---|
| `config.py` | Mọi tham số: robot, LiDAR, planner, mặt bằng, khu tập kết, người, lưu trữ, giao diện |
| `kinematics.py` | Động học vi sai 2 bánh, giới hạn gia tốc, mô hình pin |
| `lidar.py` | LiDAR 2D 360° (120 tia, 6.5 m, nhiễu Gauss) |
| `costmap.py` | Costmap toàn cục (phình 0.50 m), costmap cục bộ từ LiDAR, bản đồ chiếm dụng log-odds |
| `planners.py` | A* / Dijkstra trên lưới 0.20 m, làm mượt LOS, lookahead 1.2 m, DWA, lập lại đường khi kẹt |
| `robot_agent.py` | Một robot: chế độ AUTO/MANUAL, máy trạng thái phục vụ, pin, ô đỗ riêng |
| `fleet.py` | Đội robot: LiDAR từng robot, bản đồ chung, luật nhường đường, thêm/bớt robot |
| `environment.py` | Vật cản tĩnh, bàn ghế, người di chuyển (người nhường robot, không đi xuyên robot) |
| `orders.py` | Sổ lượt gọi + lưu trữ SQLite |
| `dispatcher.py` | Lập lịch phục vụ, đồng bộ tiến độ, ước lượng ETA, trả bàn về hàng chờ khi robot bỏ dở |
| `ui_pygame.py` | Giao diện: bản đồ + lớp hiển thị (LiDAR, đường đi, ô đã duyệt, DWA, bản đồ LiDAR) + bảng điều khiển |
| `main.py` | Vòng lặp mô phỏng (bước cố định 0.05 s), phím tắt, chuột |

**Quy tắc cách ly cảm biến:** `planners.py` và `costmap.py` không import `environment.py`, không đọc vị trí người.
Robot chỉ biết vật cản động qua điểm LiDAR (kiểm tra tự động ở nav-2).

## 4. Mô hình toán (giữ nguyên)
- Động học: $v = \frac{v_L+v_R}{2}$, $\omega = \frac{v_R-v_L}{L}$, $L = 0.44$ m; Euler $x_{k+1} = x_k + v\cos\theta_k\Delta t$ …, $\Delta t = 0.05$ s.
- Giới hạn: $v \in [-0.25, 1.25]$ m/s, $|\omega| \le 2.2$ rad/s, $a_{max} = 2.0$ m/s², $\dot\omega_{max} = 5.5$ rad/s².
- Bản đồ chiếm dụng: $l(m_i) = \log\frac{P}{1-P}$, ô trống $-0.35$, ô có vật $+0.85$, kẹp $[-4, 6]$, ô 0.25 m.
- A*: $f = g + h$ (Euclid), Dijkstra: $h = 0$; lưới 8 hướng 0.20 m, chống cắt góc.
- DWA: cửa sổ động 1 bước, dự đoán 1.5 s, $G = 0.60\,\text{heading} + 0.22\,\text{clearance} + 0.18\,\text{velocity}$.
- Lập lại đường khi tiến < 0.15 m trong 2 s hoặc DWA bị chặn > 2 s.

## 5. Mặt bằng (26 m × 20 m)
- Nhà bếp (trên phải) + quầy ra món `(16.30, 15.05)`, điểm nhận món `(17.75, 14.15)`.
- **Khu tập kết robot** `x ∈ [19.0, 23.1], y ∈ [10.8, 15.2]`: 5 trạm sạc S1–S5 (hàng trên y = 14.35, hàng dưới y = 11.65); bên phải là WC.
- VIP 1 (trên trái), VIP 2 (dưới trái), quầy bar (giữa trên), khu ăn chính B1–B12, sân vườn P1–P3, sảnh + cửa vào (dưới).
