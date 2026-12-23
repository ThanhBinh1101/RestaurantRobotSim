<div align="center">

# 🏮 Nhà Hàng Phố Cổ Hội An — Hệ Thống Mô Phỏng Đa Robot Phục Vụ

**Mô phỏng hệ thống 5 Robot tự hành phục vụ nhà hàng bằng Python & Pygame**  
*Động học Vi sai 2 bánh & Omni 3 bánh 120° · Cảm biến LiDAR 2D cách ly tuyệt đối · Bản đồ Log-Odds · A\* / Dijkstra + Lookahead + DWA*

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Pygame](https://img.shields.io/badge/Pygame-2.6%2B-00A86B?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vectorized-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-BTL%20Charts-11557C)
![QA](https://img.shields.io/badge/QA%20Tests-39%2F39%20PASS-2EA043)

</div>

---

## 1. Giới thiệu tổng quan

Dự án xây dựng môi trường mô phỏng thời gian thực cho **Nhà hàng Phố cổ Hội An (`26.0 m × 20.0 m`)** với **5 robot phục vụ (`R1–R5`)** hoạt động đồng thời, bám sát chặt chẽ mô hình động học, hệ quy chiếu tọa độ, cảm biến LiDAR và thuật toán điều hướng của học phần **Mobile Robot (HCMUTE)**.

### ✨ Tính năng chính

- **Không gian nhà hàng Phố cổ Hội An 2.5D (`17 bàn / 102 ghế`)**:
  - **12 bàn Khu ăn chính (`B1–B12`)**, **3 bàn Sân vườn Hoa giấy (`P1–P3`)** có ô lụa truyền thống, và **2 Phòng VIP sức chứa 20 khách/phòng (`VIP 1`, `VIP 2`)**.
  - **Khu Nhà bếp & 8 Nhân sự phân cấp**: `1 Bếp Trưởng`, `2 Bếp Phó`, `4 Bếp chuyên món`, `1 Phụ bếp` với hiệu ứng bếp lửa/lò nướng/hấp trực quan cùng nút **`[C] QUẦY RA MÓN`** ngay trên bàn trưng bày.
  - **Khu 5 Trạm sạc (`S1–S5`)**: Tự theo dõi năng lượng, cảnh báo pin yếu, sạc luân phiên chống tụt pin giữa đường và ưu tiên khẩn cấp (`P5`) về trạm trống gần nhất.
  - **Bảo vệ điều tiết & 5 Lối ra riêng biệt**: Hàng đợi 3 làn chữ chi phía sau `BẢO VỆ`, đón tự động hỗn hợp khách lẻ, nhóm `2–4` người (bàn thường) và **đoàn tiệc VIP `15–20` khách** vào phòng VIP theo từng đợt; `5` lối ra (`LỐI RA 1–3`, `RA VIP 1–2`) triệt tiêu kẹt cửa.
- **Đội hình 5 Robot linh hoạt (Vi sai 2 bánh & Omni 3 bánh 120°)**:
  - **Màn hình cấu hình trước khi chạy**: Chọn độc lập từng robot `R1–R5` là **Vi sai 2 bánh** (thân tròn) hay **Omni 3 bánh đa hướng** (thân tam giác bo góc viền xanh cyan, 3 càng & 3 bánh con lăn lộ rõ, mũi tên trượt ngang, biểu tượng tam giác trên bản đồ mini LiDAR), cùng 3 mẫu đội hình nhanh (`5 Diff`, `Hỗn hợp`, `5 Omni`) và lựa chọn `A*` / `Dijkstra`.
  - **Tự động mô phỏng ngay khi mở**: Vừa vào nhà hàng hệ thống tự đón khách, nấu món, điều phối 5 robot phục vụ liên tục (có thể tắt/bật bất kỳ lúc nào qua nút `[U] Sim`).
- **Tương tác trực quan & Chế độ `AUTO <-> MANUAL`**:
  - **Menu gọi món nổi ngay cạnh bàn**: Click vào bất kỳ bàn nào để mở danh sách **7 món đặc sản Hội An (`M1–M7`)** kèm hình món ăn, thời gian nấu và đơn giá.
  - **Chuyển đổi `AUTO <-> MANUAL` mượt mà**: Phanh & xoay tại chỗ an toàn khi chạm tường trong đúng cửa sổ động $V_d$, hiện vòng hào quang `MAN` + thanh phím lái, và tự động quay về Bếp/Trạm sạc khi trả về `AUTO`.
  - **Phóng to/Thu nhỏ & Toàn màn hình**: Cuộn chuột zoom bản đồ `1.0×–2.5×`, kéo chuột phải để dịch chuyển, nhấn `F11` toàn màn hình.
- **Cảm biến LiDAR cách ly tuyệt đối & Bộ xuất Báo cáo BTL**:
  - `planners.py`, `costmap.py`, `robot_agent.py` **chỉ sử dụng mảng điểm va chạm nhiễu LiDAR** (tuyệt đối không đọc tọa độ ground-truth của người đi bộ — kiểm định tự động bằng AST).
  - Xuất dữ liệu CSV & biểu đồ `matplotlib` độ phân giải cao so sánh **A\* + DWA vs Dijkstra + DWA** và **Vi sai 2 bánh vs Omni 3 bánh** trực tiếp bằng nút **`[E] Xuất BTL`** hoặc chạy `benchmark_report.py`.

---

## 2. Hình ảnh giao diện thực tế

| Khung cấu hình từng Robot `R1–R5` khi khởi động | Giao diện chính (Menu nổi cạnh bàn `B7` & Đoàn VIP `18/20`) |
| :---: | :---: |
| ![Startup R1-R5 Modal](docs/images/ui_startup_modal.png) | ![Main UI with Table Menu Popup & VIP 18/20](docs/images/ui_main_menu_vip.png) |

| Chế độ điều khiển tay `MANUAL` (Robot Omni `R1·O·M` + LiDAR) |
| :---: |
| ![Manual Mode HUD](docs/images/ui_manual_mode.png) |

---

## 3. Cơ sở Toán học & Thuật toán Điều hướng

1. **Hệ tọa độ chuẩn**: Hệ tọa độ Đề-các thuận chiều tay phải $R_0 = (O_0, \mathbf{x}_0, \mathbf{y}_0)$ tính theo mét (m), góc hướng $\theta \in [-\pi, \pi)$.
2. **Động học Robot Vi sai 2 bánh (`kinematics.py`)**:
   - Thông số: khoảng cách bánh $L = 0.44\text{ m}$, bán kính bao $R = 0.35\text{ m}$, $v \in [-0.25, 1.25]\text{ m/s}$, $|\omega| \le 2.20\text{ rad/s}$, $a_{\max} = 2.00\text{ m/s}^2$, $\dot{\omega}_{\max} = 5.50\text{ rad/s}^2$, $\Delta t = 0.05\text{ s}$.
   $$v = \frac{v_L + v_R}{2}, \quad \omega = \frac{v_R - v_L}{L}, \qquad x_{k+1} = x_k + v\cos\theta_k\,\Delta t, \quad y_{k+1} = y_k + v\sin\theta_k\,\Delta t, \quad \theta_{k+1} = \operatorname{wrap}(\theta_k + \omega\,\Delta t)$$
3. **Động học Robot Omni 3 bánh đối xứng $120^\circ$ (`kinematics.py`, theo *Kinematics of Omni Robot*, Eq. 1–6)**:
   - Bán kính đặt bánh $d = 0.24\text{ m} < 0.35\text{ m}$, 3 bánh đặt tại $30^\circ, 150^\circ, 270^\circ$, ma trận Jacobian $J(\theta)$ khả nghịch toàn cục ($\det J = \frac{3\sqrt{3}}{2d} = 10.8253$, $\|J J^{-1} - I\|_\infty < 10^{-15}$):
   $$\begin{bmatrix} v_{xR} \\ v_{yR} \\ \omega \end{bmatrix} = \begin{bmatrix} -\frac{\sqrt{3}}{3} & 0 & \frac{\sqrt{3}}{3} \\ \frac{1}{3} & -\frac{2}{3} & \frac{1}{3} \\ \frac{1}{d} & \frac{1}{d} & \frac{1}{d} \end{bmatrix} \begin{bmatrix} v_1 \\ v_2 \\ v_3 \end{bmatrix}, \qquad \begin{bmatrix} \dot{x} \\ \dot{y} \\ \dot{\theta} \end{bmatrix} = R_{0R}(\theta) \begin{bmatrix} v_{xR} \\ v_{yR} \\ \omega \end{bmatrix}$$
4. **Lập bản đồ lưới chiếm dụng LiDAR thời gian thực (`costmap.py`, Chương 3.1 / BTH4)**:
   - Cảm biến LiDAR 2D $360^\circ$ (`120` tia, tầm quét `0.08–6.5 m`, nhiễu Gaussian $\sigma = 0.02\text{ m}$), cập nhật bản đồ chung 5 robot bằng **Bresenham + Bayesian Log-Odds**:
   $$l(m_i) = \log\frac{P(m_i)}{1 - P(m_i)}, \qquad l_t(m_i) = \operatorname{clip}\bigl(l_{t-1}(m_i) + l_{\text{sensor}},\ [-4.0,\ +6.0]\bigr)$$
5. **Tích hợp Global – Local Planner (`planners.py`)**:
   - **Toàn cục**: Lưới C-space 8 hướng (`0.20 m`, giãn nở `0.50 m`), chuyển đổi nóng **A\*** ($f = g + h$, heuristic Euclid chấp nhận được) và **Dijkstra** ($h = 0$), làm mượt đường đi theo tầm nhìn (LOS).
   - **Cục bộ**: Điểm nhìn trước **Lookahead** trượt theo cung đường ($L_d = 1.35\text{ m}$) + **DWA** (hỗ trợ cả Vi sai & Omni đa hướng) bám đường và né vật cản động hoàn toàn bằng dữ liệu LiDAR (phân cụm EMA theo vết vận tốc từ tick 1), kết hợp **tự động Re-planning** khi bị chặn $> 2.0\text{ s}$.
   - **Chống kẹt đa robot**: Phân cấp ưu tiên (`P5 Pin nguy cấp > P4 VIP / Manual > P3 Bàn thường > P2 Đến Bếp > P1 Rỗng > P0 Rảnh`), quy tắc nhường đường bên phải, xếp hàng gọi lượt tại quầy `PICKUP` và phân tán đám đông 2 vòng.

---

## 4. Kết quả Benchmark Hiệu năng (Báo cáo BTL)

Thử nghiệm kiểm soát cùng hạt giống (`seed=42`) trên kịch bản **5 robot phục vụ đồng thời 10 đơn hàng đa khu vực** (`VIP 1`, `VIP 2`, `Patio P1–P3`, `B3`, `B5`, `B7`, `B9`, `B11`) có khách di chuyển trong nhà hàng:

| Thuật toán | Loại Robot | Hoàn thành | Thời gian (s) | Tổng quãng đường (m) | Số nút duyệt TB | Thời gian lập KH (ms) | RMS $\Delta\mathbf{v}$ ($\text{m/s}^2$) | Suýt VC LiDAR | Re-plan | Pin tiêu thụ TB | Va chạm thực |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A\* + DWA** | Vi sai 2B | **10/10** | **68.5** | 255.3 | **519.6** | **1.41** | 1.009 | 31 | 3 | 27.0% | **0** |
| **Dijkstra + DWA** | Vi sai 2B | **10/10** | 69.5 | 239.0 | 1500.7 | 3.44 | 0.984 | 28 | 5 | 25.8% | **0** |
| **A\* + DWA** | Omni 3B | **10/10** | 106.2 | 306.6 | **479.9** | **1.34** | 1.477 | 56 | 18 | 33.1% | **0** |
| **Dijkstra + DWA** | Omni 3B | **10/10** | 93.5 | 303.0 | 1408.2 | 2.97 | 1.518 | 58 | 11 | 32.0% | **0** |

> **Nhận xét nổi bật**: Trên cùng bản đồ nhà hàng, **A\* + DWA** giữ nguyên tính tối ưu đường đi nhưng **duyệt ít nút hơn `2.89×`** (`520` vs `1501` nút) và **tính toán nhanh hơn `2.44×`** (`1.41 ms` vs `3.44 ms`) so với **Dijkstra + DWA**, đạt **0 va chạm** trên cả 4 kịch bản.

| So sánh `A* + DWA` vs `Dijkstra + DWA` | So sánh `Vi sai 2 bánh` vs `Omni 3 bánh` |
| :---: | :---: |
| ![Chart A* vs Dijkstra](data/reports/chart_1_astar_vs_dijkstra.png) | ![Chart Diff vs Omni](data/reports/chart_2_diff_vs_omni.png) |

Dữ liệu chi tiết dạng CSV lưu tại:
- [data/reports/btl_benchmark_summary.csv](data/reports/btl_benchmark_summary.csv)
- [data/reports/btl_missions_detail.csv](data/reports/btl_missions_detail.csv)

---

## 5. Cấu trúc thư mục dự án

```text
RestaurantRobotSim/
├── main.py                      # Điểm khởi chạy chính của chương trình
├── config.py                    # Tham số vật lý, bản đồ Hội An, thực đơn & màu sắc
├── kinematics.py                # Động học Vi sai 2 bánh & Omni 3 bánh 120° + mô hình pin
├── lidar.py                     # Cảm biến LiDAR 2D 360° (raycasting + nhiễu Gaussian)
├── costmap.py                   # GlobalCostmap, LocalCostmap (LiDAR-only) & Log-Odds Map
├── planners.py                  # A*, Dijkstra, Lookahead, DWA (Diff & Omni) & Re-planning
├── environment.py               # Không gian nhà hàng, định tuyến khách, Bảo vệ & đoàn VIP 15–20
├── robot_agent.py               # Máy trạng thái từng robot R1–R5 (Auto/Manual/Sạc/2 khay)
├── fleet.py                     # Điều phối đội 5 robot, hàng đợi PICKUP & chống kẹt V2V
├── orders.py                    # Thực đơn 7 món Hội An, cổng Bếp ra món, SLA & lời xin lỗi
├── dispatcher.py                # Phân công đơn ưu tiên VIP, gộp đơn & chế độ AutoSim
├── logger.py                    # Ghi nhận thông số (quãng đường, RMS Δv/Δω, suýt VC, CSV)
├── benchmark_report.py          # Chạy benchmark chuẩn BTL & sinh biểu đồ matplotlib
├── ui_pygame.py                 # Giao diện 2.5D Pygame, Modal chọn R1–R5 & Menu nổi cạnh bàn
├── requirements.txt             # Danh sách thư viện Python cần thiết
├── PROJECT_STATE.md             # Hồ sơ thiết kế & kiểm định kỹ thuật toàn dự án
├── docs/images/                 # Ảnh chụp giao diện minh họa
├── data/reports/                # File CSV & biểu đồ so sánh hiệu năng BTL
└── tests/
    ├── test_stage1_qa.py        # 13 kiểm thử Giai đoạn 1 (Động học, LiDAR, DWA, A*/Dijkstra)
    ├── test_stage2_qa.py        # 10 kiểm thử Giai đoạn 2 (5 Robot, Manual/Auto, Ưu tiên, Pin)
    ├── test_stage3_qa.py        # 11 kiểm thử Giai đoạn 3 (Bếp, VIP, Bảo vệ, Nhóm khách, AutoSim)
    └── test_stage4_qa.py        # 5 kiểm thử Giai đoạn 4 (Auto/Manual, VIP 15–20, Menu nổi, BTL)
```

---

## 6. Hướng dẫn cài đặt & chạy nhanh (VS Code / Terminal)

### Bước 1: Clone dự án & tạo môi trường ảo
```bash
git clone https://github.com/ThanhBinh1101/RestaurantRobotSim.git
cd RestaurantRobotSim
python -m venv .venv
```

- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

### Bước 2: Chạy chương trình mô phỏng chính
```bash
python main.py
```

### Bước 3: Chạy Benchmark & Xuất lại toàn bộ biểu đồ Báo cáo BTL
```bash
python benchmark_report.py
```

### Bước 4: Chạy toàn bộ 39 bài kiểm thử tự động (QA Suites)
```bash
python tests/test_stage1_qa.py
python tests/test_stage2_qa.py
python tests/test_stage3_qa.py
python tests/test_stage4_qa.py
```

---

## 7. Hướng dẫn thao tác & Phím tắt

| Thao tác / Phím | Chức năng |
|---|---|
| **Khung khởi động (`1`–`5` / Click / `Enter`)** | Chọn từng robot `R1–R5` là **Vi sai 2 bánh** hay **Omni 3 bánh**, chọn `A*`/`Dijkstra`, rồi nhấn **Bắt đầu mô phỏng** |
| **Click vào bàn ăn bất kỳ** | Mở **Menu gọi món nổi ngay cạnh bàn** (`M1–M7`) → click món để đặt ngay |
| **Click `[C] QUẦY RA MÓN`** (hoặc phím `C`) | Đầu bếp xác nhận ra món chín (khi tắt `AutoSim`) |
| **Click robot** hoặc phím **`1`–`5`** | Chọn robot `R1–R5` và bật/tắt đường quỹ đạo của robot đó |
| **`[G]`** hoặc nút **`A* / Dijkstra`** | Chuyển đổi nóng thuật toán quy hoạch toàn cục cho cả đội 5 robot |
| **`[Tab]`** hoặc nút **`AUTO / MANUAL`** | Đổi chế độ Tự động / Lái tay cho robot đang chọn |
| **`W/A/S/D` / Mũi tên** *(trong `MANUAL`)* | **Vi sai**: `W/S` tiến-lùi, `A/D` quay \| **Omni**: `W/S` tiến-lùi, `A/D` trượt ngang, `Q/E` hoặc `←/→` xoay |
| **`[U]`** hoặc nút **`Sim: ON/OFF`** | Bật/tắt chế độ Tự động Mô phỏng (mặc định **BẬT** ngay khi mở) |
| **`[P]` / `[+]`** hoặc nút **`[+] Thêm Khách`** | Đón ngẫu nhiên khách lẻ, nhóm `2–4` người hoặc **đoàn tiệc VIP `15–20` khách** |
| **`[V]` / `[L]` / `[M]`** | Bật/tắt Quỹ đạo robot chọn / Tia LiDAR / Bản đồ LiDAR Occupancy Grid |
| **`[E]`** hoặc nút **`[E] Xuất BTL`** | Xuất nhanh CSV & biểu đồ tổng kết phiên chạy hiện tại vào `data/reports/` |
| **Lăn chuột / Kéo chuột phải / `[Z]`** | Phóng to/thu nhỏ bản đồ (`1.0×–2.5×`), kéo dịch vùng xem, đặt lại `100%` |
| **`[F11]`** / **`[Space]`** / **`[R]`** / **`[Esc]`** | Toàn màn hình / Tạm dừng / Khởi động lại (giữ nguyên đội hình `R1–R5`) / Đóng Menu hoặc Thoát |
