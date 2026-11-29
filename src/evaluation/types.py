"""GT có class/visibility khác prediction; không dùng Track để đọc nhầm GT."""

from dataclasses import dataclass
from math import isfinite

from tracking.types import _check_finite, _check_integer


@dataclass(frozen=True)
class GroundTruth:
    """Một annotation GT dạng ltwh, giữ nguyên tọa độ kể cả box vượt biên.

    Bản export của project dùng mark=1 và visibility=-1 nếu không biết.
    Class nguồn được giữ đến khi xuất bản đánh giá class-agnostic.
    """

    frame_id: int
    track_id: int
    left: float
    top: float
    width: float
    height: float
    mark: int
    class_id: int
    visibility: float

    def __post_init__(self):
        _check_integer("frame_id", self.frame_id, 1)
        _check_integer("track_id", self.track_id, 1)
        _check_integer("class_id", self.class_id, 0)
        for name in ("left", "top", "width", "height", "visibility"):
            _check_finite(name, getattr(self, name))
        if self.width <= 0 or self.height <= 0:
            raise ValueError("GT width and height must be positive")
        if not all(isfinite(v) for v in (self.left + self.width, self.top + self.height)):
            raise ValueError("GT right/bottom must be finite")
        if self.mark != 1:
            raise ValueError("Project GT requires mark=1; do not silently discard other marks")
        if self.visibility != -1 and not 0 <= self.visibility <= 1:
            raise ValueError("visibility must be -1 or in [0, 1]")

    def evaluation_row(self):
        # 1 là nhãn kỹ thuật của lớp vehicle, không đổi identity và visibility.
        return (self.frame_id, self.track_id, self.left, self.top,
                self.width, self.height, 1, 1, self.visibility)
