# Restaurant Robot Sim

Mô phỏng đội robot phục vụ trong một nhà hàng phong cách phố cổ Hội An. Robot tự lập đường đi (A* / Dijkstra), né người bằng LiDAR + DWA, tự định vị bằng odometry + bộ lọc hạt (MCL), nhận lượt gọi từ các bàn, mang món từ bếp tới bàn rồi quay về trạm sạc. Robot mặc định là **omni 3 bánh**, có thể đổi sang **vi sai 2 bánh** ngay khi đang chạy. Viết bằng Python + pygame.

Đồ án môn **Robot tự hành**.

![Giao diện mô phỏng](docs/screenshot.png)

## Tính năng

| Yêu cầu | Cách thực hiện |
|---|---|
| Bàn cố định, có ghế, đánh số | 17 bàn (B1–B12, P1–P3, VIP 1, VIP 2), 102 ghế |
| Người di chuyển liên tục | Khách xếp hàng theo dây nhung ở cửa, bảo vệ mời vào khi còn ghế, khách vào ngồi, gọi robot rồi ra về bằng lối ra gần nhất (khách VIP ra lối riêng); nhân viên đi tuần; đầu bếp nấu khi có bàn gọi |
| Nhiều robot | 1–5 robot, thêm/bớt khi đang chạy |
| Điểm tập kết là nhà bếp | 5 trạm sạc S1–S5 cạnh bếp, robot đỗ thì tự sạc |
| Chế độ lái tay | Chọn robot, chuyển sang Lái tay; omni đi ngang được (A/D), vi sai thì quay tại chỗ |
| Chế độ tự động | Bếp → lấy món → bàn → về ô đỗ |
| A*, Dijkstra kết hợp DWA | Lập đường toàn cục trên lưới 0,2 m, bám đường bằng DWA; đổi thuật toán bằng phím G |
| Né vật cản bằng LiDAR | LiDAR 2D 120 tia, tầm 6,5 m; costmap cục bộ + bản đồ chiếm dụng log-odds |
| Bàn gọi robot | Khách ngồi xuống sẽ bấm gọi, hoặc bấm chuột vào bàn |
| Lưu bàn chưa phục vụ, lên kế hoạch | Lưu SQLite (`data/orders.db`), nạp lại khi mở; lập lịch VIP trước → FIFO → robot gần nhất, có ETA |
| Động học robot omni (tài liệu của thầy) | 3 bánh đặt ở 30°, 150°, 270°; động học thuận/nghịch, đổi sang omni ↔ vi sai bằng phím `T` |
| Định vị | Odometry có sai lệch hệ thống + nhiễu; MCL 150 hạt dùng LiDAR giữ sai số ~2 cm, trong khi chỉ dùng odometry thì trôi vài mét |

## Động học robot omni 3 bánh

Bánh thứ i đặt ở góc α<sub>i</sub> = 30°, 150°, 270° quanh tâm, cách tâm d = 0,17 m, hướng lăn u<sub>i</sub> = (−sin α<sub>i</sub>, cos α<sub>i</sub>).

- Động học nghịch: v<sub>i</sub> = −sin α<sub>i</sub>·v<sub>x</sub> + cos α<sub>i</sub>·v<sub>y</sub> + d·ω
- Động học thuận (nghịch đảo đúng của ma trận trên):
  - v<sub>x</sub> = (2/3)(−v<sub>1</sub>/2 − v<sub>2</sub>/2 + v<sub>3</sub>)
  - v<sub>y</sub> = (2/3)(√3/2·v<sub>1</sub> − √3/2·v<sub>2</sub>)
  - ω = (v<sub>1</sub> + v<sub>2</sub> + v<sub>3</sub>) / (3d)

Công thức (3) trong tài liệu `docs/Kinematics of Omni Robot.pdf` thiếu hệ số 2/3, nên cho vận tốc lớn gấp 1,5 lần. Code dùng công thức đúng (`kinematics_omni.forward_kinematics`). Công thức nguyên văn của tài liệu vẫn được giữ trong `forward_kinematics_document` để so sánh, và bài kiểm thử số 1 kiểm tra đúng mức lệch 1,5 lần này.

## So sánh A* và Dijkstra

```bash
python tools/benchmark_planners.py
```

Chạy 39 tuyến (quầy ra món → từng bàn, trạm sạc → quầy, bàn → bàn) trên cùng một costmap. Kết quả được ghi vào `results/benchmark_planners.csv` và `results/benchmark_planners.png`.

![A* và Dijkstra](results/benchmark_planners.png)

Đường đi của hai thuật toán gần như bằng nhau (lệch tối đa 1,4%, do lưới có nhiều đường cùng chi phí). Dijkstra duyệt nhiều ô hơn khoảng 3,4 lần và chậm hơn khoảng 2,7 lần, vì A* dùng heuristic khoảng cách để hướng việc tìm kiếm về phía đích.

## Cài đặt và chạy

Yêu cầu Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
python main.py
```

## Điều khiển

| Phím / chuột | Chức năng |
|---|---|
| `1`..`5`, bấm vào robot | Chọn robot |
| `Tab` | Chuyển Tự động / Lái tay |
| `W` / `S` | Lái tay: tiến / lùi |
| `A` / `D` | Lái tay: omni đi ngang trái / phải; vi sai quay trái / phải |
| `Q` / `E`, `←` / `→` | Lái tay: quay tại chỗ |
| `G` | Đổi A* ↔ Dijkstra |
| `T` | Đổi loại robot: omni 3 bánh ↔ vi sai 2 bánh |
| `+` / `-` | Thêm / bớt robot |
| `K` | Robot đang chọn về bếp |
| `C` | Bật / tắt khách tự vào |
| `B` | Thử pin yếu |
| `L P E D M O` | Bật/tắt lớp hiển thị: LiDAR, đường đi, ô đã duyệt, DWA, bản đồ LiDAR, định vị (hạt MCL) |
| `Space` / `R` | Tạm dừng / đặt lại mô phỏng |
| `F11` | Toàn màn hình / cửa sổ |
| `H` | Hiện bảng phím tắt |
| `Esc` | Thoát toàn màn hình, hoặc thoát chương trình |
| Bấm vào bàn | Bàn gọi robot |
| Bấm vào sàn | Robot đang chọn đi tới điểm đó |

Cửa sổ có thể phóng to hoặc kéo giãn; hình giữ đúng tỉ lệ.

## Cấu trúc mã nguồn

| File | Nội dung |
|---|---|
| `main.py` | Vòng lặp chính, xử lý phím và chuột |
| `config.py` | Toàn bộ tham số: robot, LiDAR, planner, mặt bằng, đội robot |
| `kinematics_omni.py` | Động học robot omni 3 bánh (thuận, nghịch, giới hạn tốc độ bánh) |
| `kinematics.py` | Động học robot vi sai 2 bánh, pin |
| `localization.py` | Odometry có nhiễu, định vị Monte Carlo (MCL) bằng LiDAR |
| `lidar.py` | Mô phỏng LiDAR 2D 360° |
| `costmap.py` | Costmap toàn cục, costmap cục bộ, bản đồ chiếm dụng log-odds |
| `planners.py` | A*, Dijkstra, làm mượt đường, DWA cho omni và cho vi sai |
| `robot_agent.py` | Máy trạng thái của từng robot (lấy món, giao, về, sạc) |
| `fleet.py` | Quản lý đội robot, luật nhường đường |
| `orders.py` | Lượt gọi của bàn, lưu SQLite |
| `dispatcher.py` | Lập lịch giao việc cho robot, ước lượng ETA |
| `environment.py` | Mặt bằng nhà hàng; khách xếp hàng, bảo vệ, khách và nhân viên di chuyển |
| `ui_pygame.py` | Giao diện, bảng điều khiển |
| `map_art.py`, `map_style.py` | Vẽ bản đồ Hội An: sàn gỗ, đèn lồng, bếp, đầu bếp, hàng chờ, bảo vệ |
| `tools/benchmark_planners.py` | Đo và vẽ biểu đồ so sánh A* với Dijkstra |
| `PROJECT_STATE.md` | Mô tả chi tiết kiến trúc và mô hình toán |

## Kiểm thử

```bash
python tests/test_navigation.py          # 13 bài: động học, LiDAR, A*/Dijkstra, né người, lập lại đường
python tests/test_requirements.py        # 13 bài: đối chiếu từng yêu cầu đồ án, đổi loại robot, MCL
python tests/test_navigation.py DIFF     # Chạy lại với robot vi sai 2 bánh
python tests/test_requirements.py DIFF
```
