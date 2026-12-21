# Restaurant Robot Sim

Mô phỏng đội robot phục vụ trong nhà hàng: robot tự lập đường đi (A* / Dijkstra), né người bằng LiDAR + DWA, nhận lượt gọi từ các bàn và mang món từ bếp tới bàn rồi quay về khu tập kết. Viết bằng Python + pygame.

Đồ án môn **Robot tự hành**.

![Giao diện mô phỏng](docs/screenshot.png)

## Tính năng

| Yêu cầu | Cách thực hiện |
|---|---|
| Bàn cố định, có ghế, đánh số | 17 bàn (B1–B12, P1–P3, VIP 1, VIP 2), 102 ghế |
| Người di chuyển liên tục | Khách tự vào ngồi, gọi robot rồi ra về; nhân viên đi tuần |
| Nhiều robot | 1–8 robot, thêm/bớt khi đang chạy |
| Điểm tập kết là nhà bếp | 8 ô đỗ K1–K8 cạnh bếp, robot đỗ thì tự sạc |
| Chế độ lái tay | Chọn robot, chuyển sang Lái tay, điều khiển bằng WASD / phím mũi tên |
| Chế độ tự động | Bếp → lấy món → bàn → về ô đỗ |
| A*, Dijkstra kết hợp DWA | Lập đường toàn cục trên lưới 0,2 m, bám đường bằng DWA; đổi thuật toán bằng phím G |
| Né vật cản bằng LiDAR | LiDAR 2D 120 tia, tầm 6,5 m; costmap cục bộ + bản đồ chiếm dụng log-odds |
| Bàn gọi robot | Khách ngồi xuống sẽ bấm gọi, hoặc bấm chuột vào bàn |
| Lưu bàn chưa phục vụ, lên kế hoạch | Lưu SQLite (`data/orders.db`), nạp lại khi mở; lập lịch VIP trước → FIFO → robot gần nhất, có ETA |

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
| `1`..`8`, bấm vào robot | Chọn robot |
| `Tab` | Chuyển Tự động / Lái tay |
| `W A S D`, phím mũi tên | Lái robot (chế độ tay) |
| `G` | Đổi A* ↔ Dijkstra |
| `+` / `-` | Thêm / bớt robot |
| `K` | Robot đang chọn về bếp |
| `C` | Bật / tắt khách tự vào |
| `B` | Thử pin yếu |
| `L P E D M` | Bật/tắt lớp hiển thị: LiDAR, đường đi, ô đã duyệt, DWA, bản đồ LiDAR |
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
| `kinematics.py` | Động học robot vi sai 2 bánh, pin |
| `lidar.py` | Mô phỏng LiDAR 2D 360° |
| `costmap.py` | Costmap toàn cục, costmap cục bộ, bản đồ chiếm dụng log-odds |
| `planners.py` | A*, Dijkstra, làm mượt đường, DWA |
| `robot_agent.py` | Máy trạng thái của từng robot (lấy món, giao, về, sạc) |
| `fleet.py` | Quản lý đội robot, luật nhường đường |
| `orders.py` | Lượt gọi của bàn, lưu SQLite |
| `dispatcher.py` | Lập lịch giao việc cho robot, ước lượng ETA |
| `environment.py` | Mặt bằng nhà hàng, khách và nhân viên di chuyển |
| `ui_pygame.py` | Giao diện |
| `PROJECT_STATE.md` | Mô tả chi tiết kiến trúc và mô hình toán |

## Kiểm thử

```bash
python tests/test_navigation.py     # 13 bài: động học, LiDAR, A*/Dijkstra, né người, lập lại đường
python tests/test_requirements.py   # 11 bài: đối chiếu từng yêu cầu đồ án
```
