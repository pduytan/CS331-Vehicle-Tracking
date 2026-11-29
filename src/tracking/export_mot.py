"""Xuất prediction, KHÔNG ghi hoặc thay đổi ground truth của data pipeline.

File MOT-like dùng 10 cột, giữ gốc tọa độ nội bộ 0-based. Evaluator tương lai
phải đối chiếu/chuẩn hóa cả GT và prediction trước khi gọi loader bên ngoài.
"""

from contextlib import ExitStack
import csv
from pathlib import Path

from .types import Track, _check_integer


DETAIL_COLUMNS = (
    "frame_id", "track_id", "x1", "y1", "x2", "y2", "confidence", "class_id",
    "metadata_source", "source_detection_index",
)


def mot_row(track: Track) -> tuple:
    """Score -1 chỉ là sentinel không biết, không phải confidence được suy ra.

    Ba cột cuối là placeholder tọa độ thế giới, KHÔNG chứa class/visibility.
    Không cộng 1, không clip hoặc làm tròn tọa độ về số nguyên.
    """
    box = track.bbox
    return (
        track.frame_id, track.track_id, box.x1, box.y1, box.width, box.height,
        track.confidence if track.confidence is not None else -1, -1, -1, -1,
    )


class TrackOutputWriter:
    """Ghi theo frame để không giữ toàn bộ prediction trong RAM.

    File mở bằng mode x: từ chối ghi đè. Cả frame không track cũng phải được
    gọi write_frame để kiểm tra tính liên tục; không tạo dòng prediction giả.
    """

    def __init__(self, mot_path: str | Path, detail_path: str | Path):
        self.mot_path = Path(mot_path)
        self.detail_path = Path(detail_path)
        self._stack = None
        self._last_frame = 0

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("Writer is already open")
        stack = ExitStack()
        try:
            self._mot = csv.writer(stack.enter_context(
                self.mot_path.open("x", encoding="utf-8", newline="")
            ), lineterminator="\n")
            self._detail = csv.writer(stack.enter_context(
                self.detail_path.open("x", encoding="utf-8", newline="")
            ), lineterminator="\n")
            self._detail.writerow(DETAIL_COLUMNS)
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        self._last_frame = 0
        return self

    def write_frame(self, frame_id: int, tracks: list[Track]) -> None:
        if self._stack is None:
            raise RuntimeError("Use TrackOutputWriter inside a with block")
        _check_integer("frame_id", frame_id, minimum=1)
        if frame_id != self._last_frame + 1:
            raise ValueError(f"Expected frame {self._last_frame + 1}, got {frame_id}")
        ids = set()
        # Kiểm tra cả batch trước khi ghi để một track lỗi không tạo nửa frame.
        for track in tracks:
            if not isinstance(track, Track):
                raise TypeError("tracks must contain Track objects")
            if track.frame_id != frame_id:
                raise ValueError("Track frame_id does not match the current frame")
            if track.track_id in ids:
                raise ValueError(f"Duplicate track_id {track.track_id} in frame {frame_id}")
            ids.add(track.track_id)
        for track in sorted(tracks, key=lambda item: item.track_id):
            self._mot.writerow(mot_row(track))
            box = track.bbox
            # csv ghi None thành ô rỗng: giữ rõ sự khác biệt giữa thiếu và bằng 0.
            self._detail.writerow((
                frame_id, track.track_id, box.x1, box.y1, box.x2, box.y2,
                track.confidence, track.class_id, track.metadata_source, track.source_detection_index,
            ))
        self._last_frame = frame_id

    def __exit__(self, *exc):
        if self._stack is not None:
            self._stack.close()
            self._stack = None
