"""Chuyển dữ liệu project sang OC-SORT cố định phiên bản, không sửa thuật toán.

Backend chỉ được import khi khởi tạo tracker thật. Đọc cấu hình hoặc import
package tracking không cài dependency, tải code/model hay tạo tracker.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .types import BoundingBox, Detection, Track, _check_finite, _check_integer

if TYPE_CHECKING:
    import numpy as np

UPSTREAM_COMMIT = "8462e7e729a93ccd3bd995c0a79a890336cb3a0b"
BACKEND_MODULE = "tracking._vendor.ocsort.ocsort"


@dataclass(frozen=True)
class OCSortConfig:
    """Các kwargs của constructor upstream; không chứa cấu hình evaluator.

    det_thresh=0.05 là điểm khởi đầu của project, không phải giá trị đã tune.
    Backend dùng score > det_thresh; adapter không lọc hoặc sửa score trước đó.
    """

    det_thresh: float = 0.05
    max_age: int = 30
    min_hits: int = 3
    iou_threshold: float = 0.3
    delta_t: int = 3
    asso_func: str = "iou"
    inertia: float = 0.2
    use_byte: bool = False

    def __post_init__(self) -> None:
        _check_integer("max_age", self.max_age, minimum=0)
        for name in ("min_hits", "delta_t"):
            _check_integer(name, getattr(self, name), minimum=1)
        _check_finite("det_thresh", self.det_thresh)
        if not 0 <= self.det_thresh <= 1:
            raise ValueError("det_thresh must be in [0, 1]")
        _check_finite("iou_threshold", self.iou_threshold)
        if not 0 < self.iou_threshold <= 1:
            raise ValueError("iou_threshold must be in (0, 1]")
        _check_finite("inertia", self.inertia)
        if self.inertia < 0:
            raise ValueError("inertia must be non-negative")
        if self.asso_func not in ("iou", "giou", "ciou", "diou", "ct_dist"):
            raise ValueError("Unsupported asso_func")
        if type(self.use_byte) is not bool:
            raise TypeError("use_byte must be a boolean")


def load_ocsort_config(
    config_path: str | Path = "configs/ocsort.yaml",
    project_root: str | Path | None = None,
) -> OCSortConfig:
    """Đọc phần tracking, không yêu cầu dataset đã tải hoặc điền đường dẫn.

    Kiểm tra commit/module để YAML không âm thầm chọn backend khác. Việc đọc
    sequence và kiểm tra hợp đồng CSV vẫn do load_sequence_config đảm nhiệm.
    """
    import yaml

    root = (Path(project_root) if project_root is not None
            else Path(__file__).resolve().parents[2]).resolve()
    path = Path(config_path).expanduser()
    path = (path if path.is_absolute() else root / path).resolve()
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        section = document.get("tracking") if isinstance(document, dict) else None
        if not isinstance(section, dict):
            raise ValueError("tracking must be a mapping")
        expected = {
            "algorithm": "OC-SORT", "implementation": "noahcao/OC_SORT",
            "upstream_commit": UPSTREAM_COMMIT, "backend_module": BACKEND_MODULE,
            "class_mode": "class_agnostic", "output_policy": "native_ocsort",
        }
        for key, value in expected.items():
            if section.get(key) != value:
                raise ValueError(f"tracking.{key} must be {value!r}")
        unknown = set(section) - set(expected) - {"parameters"}
        if unknown:
            raise ValueError(f"Unknown tracking fields: {sorted(unknown)}")
        parameters = section.get("parameters")
        if not isinstance(parameters, dict):
            raise ValueError("tracking.parameters must be a mapping")
        return OCSortConfig(**parameters)
    except (ValueError, TypeError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: invalid OC-SORT configuration: {error}") from error


def _create_backend(**kwargs):
    """Lazy import; không tác động tới dependency của luồng DeepSORT."""
    try:
        from .ocsort_metadata import ObservedOCSort
    except ImportError as error:
        raise ImportError(
            "Cannot import OC-SORT. Install requirements-ocsort.txt before "
            "creating the real backend."
        ) from error
    return ObservedOCSort(**kwargs)


class OCSortAdapter:
    """Một sequence, update liên tiếp từ frame 1; giữ output policy upstream.

    API giữ frame BGR để runner có giao diện chung; backend chỉ cần kích thước,
    không nhận pixel ảnh/ReID. Chạy sequence tuần tự vì upstream có bộ đếm ID
    cấp lớp: không tạo/reset nhiều instance chạy xen kẽ trong cùng tiến trình.
    """

    def __init__(self, config: OCSortConfig, *, backend_factory: Callable | None = None):
        if not isinstance(config, OCSortConfig):
            raise TypeError("config must be OCSortConfig")
        self.config = config
        self._factory = backend_factory if backend_factory is not None else _create_backend
        self.reset()

    def reset(self) -> None:
        """Tạo backend mới; nếu khởi tạo lỗi thì không tiếp tục trên trạng thái cũ."""
        self._needs_reset = True
        backend = self._factory(**asdict(self.config))
        self._backend = backend
        self._last_frame_id = 0
        self._needs_reset = False

    def update(
        self, frame_id: int, frame: "np.ndarray", detections: list[Detection],
    ) -> list[Track]:
        """Kiểm tra đầu vào trước khi thay đổi trạng thái backend."""
        import numpy as np

        if self._needs_reset:
            raise RuntimeError("Previous backend/output error; reset before continuing")
        _check_integer("frame_id", frame_id, minimum=1)
        if frame_id != self._last_frame_id + 1:
            raise ValueError(f"Expected frame {self._last_frame_id + 1}, got {frame_id}")
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3
                or frame.shape[0] == 0 or frame.shape[1] == 0):
            raise ValueError("frame must be a non-empty BGR uint8 image of shape HxWx3")

        height, width = frame.shape[:2]
        rows = []
        for detection in detections:
            if not isinstance(detection, Detection):
                raise TypeError("detections must contain Detection objects")
            if detection.frame_id != frame_id:
                raise ValueError("Detection frame_id does not match the current frame")
            box = detection.bbox
            if box.x1 < 0 or box.y1 < 0 or box.x2 > width or box.y2 > height:
                raise ValueError("Detection bounding box exceeds current image bounds")
            # Không có crop embedding: box hợp lệ nhỏ hơn 1 pixel vẫn được nhận.
            rows.append((box.x1, box.y1, box.x2, box.y2, detection.confidence))

        # Backend chia bbox tại chỗ: luôn cấp bộ nhớ mới, không dùng view của cache.
        # float64 giữ độ chính xác số đọc từ CSV, kể cả ở biên score > det_thresh.
        raw = np.array(rows, dtype=np.float64).reshape(-1, 5)
        # Index exact observations before backend mutation. Duplicate rows are
        # kept as multiple candidates; never pick an arbitrary class/index.
        observations = {}
        for index, row in enumerate(rows):
            observations.setdefault(tuple(row), []).append(index)
        size = (height, width)  # img_info == img_size -> scale = 1.
        self._needs_reset = True
        result = self._backend.update(raw, size, size)

        # update() đã đổi trạng thái; lỗi ở đây buộc reset, không phát lại frame.
        if (not isinstance(result, np.ndarray) or result.ndim != 2
                or result.shape[1] != 5 or result.dtype.kind not in "fiu"):
            raise ValueError("OC-SORT output must be a numeric array of shape (N, 5)")
        if not np.isfinite(result).all():
            raise ValueError("OC-SORT output must contain finite boxes and IDs")
        trace = getattr(self._backend, "current_observations", None)
        trace = trace if isinstance(trace, dict) else {}
        tracks, seen = [], set()
        for row in result:
            identity = row[4]
            # Upstream concatenate box+ID thành float. Chỉ nhận float nguyên;
            # không dùng int() đơn thuần vì nó âm thầm biến 1.5 thành 1.
            if (identity != int(identity)
                    or (result.dtype.kind == "f" and abs(identity) > 2**53 - 1)):
                raise ValueError("OC-SORT track_id must be an exactly representable integer")
            track_id = int(identity)
            _check_integer("track_id", track_id, minimum=1)
            if track_id in seen:
                raise ValueError(f"Duplicate track_id {track_id} in frame {frame_id}")
            seen.add(track_id)
            confidence = class_id = detection_index = None
            metadata_source = "unknown"
            observation = trace.get(track_id)
            candidates = observations.get(tuple(observation), []) if observation is not None else []
            if candidates:
                confidence = float(observation[4])
                classes = {detections[index].class_id for index in candidates}
                class_id = next(iter(classes)) if len(classes) == 1 else None
                if len(candidates) == 1:
                    detection_index = candidates[0]
                    metadata_source = "ocsort_observation_exact"
                else:
                    metadata_source = "ocsort_observation_ambiguous"
            tracks.append(Track(
                frame_id=frame_id, track_id=track_id,
                bbox=BoundingBox(*(float(value) for value in row[:4])),
                # Actual backend observation, not an IoU re-match. Unknowns
                # remain None if there is no verified observation/candidate.
                confidence=confidence, class_id=class_id,
                metadata_source=metadata_source, source_detection_index=detection_index,
            ))
        self._last_frame_id = frame_id
        self._needs_reset = False
        return tracks
