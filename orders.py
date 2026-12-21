"""
orders.py — Lưu trữ các bàn gọi robot (SQLite) và trạng thái phục vụ.

Vòng đời một lượt gọi:
    CHO (chưa có robot) -> DA_GIAO_VIEC (robot đang tới bếp lấy món)
        -> DANG_GIAO (robot mang món tới bàn) -> HOAN_THANH

Mỗi thay đổi trạng thái được ghi ngay xuống CSDL SQLite (`cfg.ORDER_DB_PATH`), nên:
  - Có thể xem lại toàn bộ lịch sử phục vụ sau khi tắt chương trình.
  - Khởi động lại sẽ nạp lại các bàn CHƯA được phục vụ (nếu `cfg.ORDER_RESTORE_PENDING`).

Module này không phụ thuộc pygame hay robot: chỉ là "sổ đặt bàn" của nhà hàng.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import sqlite3

import config as cfg

WAITING = "CHO"
ASSIGNED = "DA_GIAO_VIEC"
DELIVERING = "DANG_GIAO"
DONE = "HOAN_THANH"
ACTIVE_STATUSES = (WAITING, ASSIGNED, DELIVERING)

STATUS_TEXT: Dict[str, str] = {
    WAITING: "Chờ",
    ASSIGNED: "Lấy món",
    DELIVERING: "Đang giao",
    DONE: "Xong",
}


@dataclass
class TableCall:
    call_id: int
    table_label: str
    is_vip: bool
    source: str                    # "KHACH" (khách bấm nút) | "CLICK" (bấm trên bản đồ) | "KHOI_PHUC"
    created_s: float               # Thời điểm gọi (giây mô phỏng)
    status: str = WAITING
    robot_name: Optional[str] = None
    assigned_s: Optional[float] = None
    done_s: Optional[float] = None
    eta_s: Optional[float] = None  # Ước lượng thời gian tới bàn (cập nhật liên tục)

    def wait_s(self, now_s: float) -> float:
        end = self.done_s if self.done_s is not None else now_s
        return max(0.0, end - self.created_s)

    def is_overdue(self, now_s: float) -> bool:
        return self.status != DONE and self.wait_s(now_s) > cfg.ORDER_SLA_WARN_S


class OrderStore:
    """Lớp lưu trữ SQLite. `path=None` -> chỉ lưu trong RAM (dùng cho kiểm thử)."""

    def __init__(self, path: Optional[str] = cfg.ORDER_DB_PATH) -> None:
        if path is None:
            self.path = ":memory:"
        else:
            p = Path(path)
            if not p.is_absolute():
                p = Path(__file__).resolve().parent / p
            p.parent.mkdir(parents=True, exist_ok=True)
            self.path = str(p)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS table_calls (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session     TEXT    NOT NULL,
                table_label TEXT    NOT NULL,
                is_vip      INTEGER NOT NULL,
                source      TEXT    NOT NULL,
                status      TEXT    NOT NULL,
                robot       TEXT,
                created_s   REAL    NOT NULL,
                assigned_s  REAL,
                done_s      REAL,
                wait_s      REAL,
                created_at  TEXT    NOT NULL,
                updated_at  TEXT    NOT NULL
            )
            """
        )
        self.conn.commit()
        self.session = datetime.now().strftime("%Y%m%d-%H%M%S")

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat(timespec="seconds")

    def insert(self, call: TableCall) -> int:
        cur = self.conn.execute(
            "INSERT INTO table_calls (session, table_label, is_vip, source, status, robot, created_s,"
            " assigned_s, done_s, wait_s, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.session, call.table_label, int(call.is_vip), call.source, call.status, call.robot_name,
             call.created_s, call.assigned_s, call.done_s, None, self._now(), self._now()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def update(self, call: TableCall, now_s: float) -> None:
        self.conn.execute(
            "UPDATE table_calls SET status=?, robot=?, assigned_s=?, done_s=?, wait_s=?, updated_at=? WHERE id=?",
            (call.status, call.robot_name, call.assigned_s, call.done_s,
             call.wait_s(now_s) if call.status == DONE else None, self._now(), call.call_id),
        )
        self.conn.commit()

    def load_pending_labels(self) -> List[str]:
        """Các bàn chưa được phục vụ từ những lần chạy trước (mỗi bàn một lần)."""
        rows = self.conn.execute(
            "SELECT table_label FROM table_calls WHERE status IN (?,?,?) AND session != ? ORDER BY id",
            (*ACTIVE_STATUSES, self.session),
        ).fetchall()
        seen: List[str] = []
        for (lbl,) in rows:
            if lbl not in seen:
                seen.append(lbl)
        return seen

    def close_previous_pending(self) -> None:
        """Đóng các lượt gọi dở dang của phiên trước (đã được nạp lại thành lượt gọi mới)."""
        self.conn.execute(
            "UPDATE table_calls SET status='DA_NAP_LAI', updated_at=? WHERE status IN (?,?,?) AND session != ?",
            (self._now(), *ACTIVE_STATUSES, self.session),
        )
        self.conn.commit()

    def history_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM table_calls").fetchone()[0])

    def close(self) -> None:
        self.conn.close()


class OrderBook:
    """Danh sách lượt gọi của phiên hiện tại + đồng bộ xuống SQLite."""

    def __init__(self, store: Optional[OrderStore] = None) -> None:
        self.store = store if store is not None else OrderStore(None)
        self.calls: Dict[int, TableCall] = {}
        self._local_id = 0

    # --- tạo & truy vấn -------------------------------------------------
    def active_call_for_table(self, label: str) -> Optional[TableCall]:
        for c in self.calls.values():
            if c.table_label == label and c.status in ACTIVE_STATUSES:
                return c
        return None

    def add_call(self, table: cfg.TableSpec, now_s: float, source: str) -> TableCall:
        """Bàn gọi robot. Nếu bàn đang chờ rồi thì không tạo thêm lượt gọi trùng."""
        existing = self.active_call_for_table(table.label)
        if existing is not None:
            return existing
        call = TableCall(0, table.label, bool(table.is_vip), source, now_s)
        try:
            call.call_id = self.store.insert(call)
        except sqlite3.Error:
            self._local_id -= 1
            call.call_id = self._local_id
        self.calls[call.call_id] = call
        return call

    def restore_pending(self, env_tables: List[cfg.TableSpec], now_s: float = 0.0) -> List[str]:
        by_label = {t.label: t for t in env_tables}
        labels = [lbl for lbl in self.store.load_pending_labels() if lbl in by_label]
        self.store.close_previous_pending()
        for lbl in labels:
            self.add_call(by_label[lbl], now_s, "KHOI_PHUC")
        return labels

    def active_calls(self) -> List[TableCall]:
        return [c for c in self.calls.values() if c.status in ACTIVE_STATUSES]

    def waiting_calls(self) -> List[TableCall]:
        return [c for c in self.calls.values() if c.status == WAITING]

    def done_calls(self) -> List[TableCall]:
        return [c for c in self.calls.values() if c.status == DONE]

    def queue_order(self, now_s: float) -> List[TableCall]:
        """Thứ tự lập lịch: (VIP trước nếu bật) -> bàn chờ lâu hơn trước (FIFO)."""
        waiting = self.waiting_calls()
        if cfg.ORDER_VIP_FIRST:
            waiting.sort(key=lambda c: (-int(c.is_vip), c.created_s, c.call_id))
        else:
            waiting.sort(key=lambda c: (c.created_s, c.call_id))
        return waiting

    # --- chuyển trạng thái ----------------------------------------------
    def _set(self, call: TableCall, status: str, now_s: float) -> None:
        call.status = status
        try:
            self.store.update(call, now_s)
        except sqlite3.Error:
            pass

    def mark_assigned(self, call: TableCall, robot_name: str, now_s: float) -> None:
        call.robot_name = robot_name
        call.assigned_s = now_s
        self._set(call, ASSIGNED, now_s)

    def mark_delivering(self, call: TableCall, now_s: float) -> None:
        self._set(call, DELIVERING, now_s)

    def mark_done(self, call: TableCall, now_s: float) -> None:
        call.done_s = now_s
        call.eta_s = 0.0
        self._set(call, DONE, now_s)

    def requeue(self, call: TableCall, now_s: float) -> None:
        """Robot bỏ dở (chuyển MANUAL, hết pin, bị xoá) -> trả bàn về hàng chờ."""
        call.robot_name = None
        call.assigned_s = None
        call.eta_s = None
        self._set(call, WAITING, now_s)

    # --- thống kê -------------------------------------------------------
    def avg_wait_done_s(self) -> float:
        done = self.done_calls()
        if not done:
            return 0.0
        return sum(c.wait_s(c.done_s or 0.0) for c in done) / len(done)

    def reset(self) -> None:
        for c in self.active_calls():
            self._set(c, "HUY", c.created_s)
        self.calls.clear()
