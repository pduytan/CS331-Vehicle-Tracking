"""Hợp đồng dữ liệu nội bộ; chưa phụ thuộc YOLO, DeepSORT hoặc TrackEval.

Frame bắt đầu từ 1. Box dùng pixel trên ảnh gốc, tọa độ bắt đầu từ 0.
Việc chuyển sang định dạng của thư viện tracker hoặc file MOT sẽ nằm ở adapter.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real


def _check_integer(name: str, value: int, minimum: int) -> None:
    """Không chấp nhận bool dù Python xem bool là một kiểu số nguyên."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def _check_finite(name: str, value: float) -> None:
    """Loại NaN và vô cực để không đưa dữ liệu lỗi vào tracker/evaluator."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _check_confidence(value: float) -> None:
    _check_finite("confidence", value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence must be in [0, 1]")


@dataclass(frozen=True)
class BoundingBox:
    """Box xyxy trên ảnh gốc: x tăng sang phải, y tăng xuống dưới.

    Chiều rộng = x2 - x1, chiều cao = y2 - y1; không cộng thêm 1.
    Chưa kiểm tra biên ảnh tại đây vì box không chứa kích thước ảnh.
    Adapter/bộ đọc sẽ quyết định cách xử lý box vượt biên.
    """

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2"):
            _check_finite(name, getattr(self, name))
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Bounding box width and height must be positive")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass(frozen=True)
class Detection:
    """Một quan sát từ detector; chưa có danh tính xuyên thời gian.

    class_id theo bảng nhãn của nhóm, không phải class ID của TrackEval.
    Frame không có detection được biểu diễn bằng list rỗng, không tạo box giả.
    """

    frame_id: int
    bbox: BoundingBox
    confidence: float
    class_id: int

    def __post_init__(self) -> None:
        _check_integer("frame_id", self.frame_id, minimum=1)
        if not isinstance(self.bbox, BoundingBox):
            raise TypeError("bbox must be a BoundingBox")
        _check_confidence(self.confidence)
        _check_integer("class_id", self.class_id, minimum=0)


@dataclass(frozen=True)
class Track:
    """Một kết quả tracking tại một frame, không phải toàn bộ quỹ đạo.

    track_id dương và chỉ có ý nghĩa trong sequence hiện tại.
    confidence/class_id có thể thiếu nếu tracker không cung cấp: dùng None.
    Không lấy điểm dự đoán chuyển động làm confidence của detector.
    metadata_source ghi nguồn liên kết; source_detection_index là chỉ số 0-based
    trong input của frame, có thể thiếu khi backend không trả index hoặc bị trùng.
    """

    frame_id: int
    track_id: int
    bbox: BoundingBox
    confidence: float | None = None
    class_id: int | None = None
    metadata_source: str = "unknown"
    source_detection_index: int | None = None  # 0-based within this frame's input list.

    def __post_init__(self) -> None:
        _check_integer("frame_id", self.frame_id, minimum=1)
        _check_integer("track_id", self.track_id, minimum=1)
        if not isinstance(self.bbox, BoundingBox):
            raise TypeError("bbox must be a BoundingBox")
        if self.confidence is not None:
            _check_confidence(self.confidence)
        if self.class_id is not None:
            _check_integer("class_id", self.class_id, minimum=0)
        if self.metadata_source not in ("unknown", "matched_detection",
                                        "ocsort_observation_exact", "ocsort_observation_ambiguous"):
            raise ValueError("Unsupported metadata_source")
        if self.source_detection_index is not None:
            _check_integer("source_detection_index", self.source_detection_index, minimum=0)


@dataclass(frozen=True)
class SequenceMetadata:
    """Thông tin một sequence, kể cả những frame không có detection.

    width/height tính bằng pixel; fps là tốc độ frame gốc.
    num_frames xác định miền frame hợp lệ: 1 đến num_frames.
    Bộ đọc sẽ kiểm tra frame_id theo miền này khi ghép dữ liệu.
    """

    name: str
    width: int
    height: int
    fps: float
    num_frames: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")
        if not self.name.strip():
            raise ValueError("name must not be empty")
        _check_integer("width", self.width, minimum=1)
        _check_integer("height", self.height, minimum=1)
        _check_integer("num_frames", self.num_frames, minimum=1)
        _check_finite("fps", self.fps)
        if self.fps <= 0:
            raise ValueError("fps must be positive")
