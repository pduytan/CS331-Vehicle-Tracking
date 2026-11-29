"""Adapter baseline DeepSORT: dữ liệu dự án <-> deep-sort-realtime.

Không cài package hoặc tải model khi import module. Backend thật chỉ được
khởi tạo khi tạo adapter; bài kiểm tra có thể truyền factory của tracker giả.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .types import BoundingBox, Detection, Track, _check_finite, _check_integer

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class DeepSortConfig:
    """Tên trường khớp kwargs của DeepSort, không phải tham số của detector.

    mobilenet dùng đặc trưng ImageNet, chưa phải vehicle ReID chuyên biệt.
    embedder_wts=None yêu cầu dùng checkpoint mặc định đi kèm package.
    """

    max_age: int = 30
    n_init: int = 3
    max_cosine_distance: float = 0.2
    max_iou_distance: float = 0.7
    nn_budget: int = 100
    nms_max_overlap: float = 1.0
    min_confidence: float = 0.0
    embedder: str = "mobilenet"
    embedder_gpu: bool = False
    half: bool = False
    bgr: bool = True
    embedder_wts: str | None = None

    def __post_init__(self) -> None:
        for name in ("max_age", "n_init", "nn_budget"):
            _check_integer(name, getattr(self, name), minimum=1)
        for name, maximum in (("max_cosine_distance", 2), ("max_iou_distance", 1)):
            value = getattr(self, name)
            _check_finite(name, value)
            if not 0 <= value <= maximum:
                raise ValueError(f"{name} must be in [0, {maximum}]")
        # Giữ nguyên detection cache: baseline không áp dụng thêm NMS.
        _check_finite("nms_max_overlap", self.nms_max_overlap)
        if self.nms_max_overlap != 1.0:
            raise ValueError("Baseline requires nms_max_overlap=1.0")
        _check_finite("min_confidence", self.min_confidence)
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        if self.embedder != "mobilenet":
            raise ValueError("This baseline supports only the mobilenet embedder")
        for name in ("embedder_gpu", "half", "bgr"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        if not self.bgr:
            raise ValueError("SequenceReader supplies BGR images; bgr must be True")
        if self.half and not self.embedder_gpu:
            raise ValueError("CPU baseline requires half=False")
        if self.embedder_wts is not None:
            if not isinstance(self.embedder_wts, str) or not self.embedder_wts.strip():
                raise ValueError("embedder_wts must be a non-empty path or None")
            if not Path(self.embedder_wts).is_file():
                raise FileNotFoundError(f"Embedder checkpoint not found: {self.embedder_wts}")


def load_deepsort_config(
    config_path: str | Path = "configs/deepsort.yaml",
    project_root: str | Path | None = None,
) -> DeepSortConfig:
    """Đọc riêng phần tracking; chưa cần điền sequence để kiểm tra cấu hình này."""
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
            "algorithm": "DeepSORT", "implementation": "deep-sort-realtime",
            "class_mode": "class_agnostic",
            "output_policy": "confirmed_matched_detection",
        }
        for key, value in expected.items():
            if section.get(key) != value:
                raise ValueError(f"tracking.{key} must be {value!r}")
        parameters = section.get("parameters")
        if not isinstance(parameters, dict):
            raise ValueError("tracking.parameters must be a mapping")
        parameters = dict(parameters)
        # Một nguồn cấu hình duy nhất cho checkpoint: tránh hai đường dẫn khác nhau.
        if "embedder_wts" in parameters:
            raise ValueError("Use tracking.reid_weights instead of parameters.embedder_wts")
        if "reid_weights" not in section:
            raise ValueError("tracking.reid_weights is required (null uses package weights)")
        weights = section["reid_weights"]
        if weights is not None:
            if not isinstance(weights, str) or not weights.strip():
                raise ValueError("tracking.reid_weights must be a path or null")
            weights_path = Path(weights).expanduser()
            weights = str((weights_path if weights_path.is_absolute()
                           else root / weights_path).resolve())
        return DeepSortConfig(**parameters, embedder_wts=weights)
    except (ValueError, TypeError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: invalid DeepSORT configuration: {error}") from error


def _create_backend(**kwargs):
    """Lazy import để bộ đọc dữ liệu không bắt buộc đã có PyTorch/DeepSORT."""
    try:
        from deep_sort_realtime.deepsort_tracker import DeepSort
    except ImportError as error:
        raise ImportError(
            "Cannot import DeepSORT. Prepare the dependencies in requirements.txt "
            "before running the real backend."
        ) from error
    return DeepSort(**kwargs)


class DeepSortAdapter:
    """Một adapter cho một sequence, nhận các frame liên tiếp từ 1.

    Chỉ xuất track đã xác nhận và được ghép detection hiện tại. Tracker vẫn
    dự đoán/giữ các track mất quan sát bên trong, nhưng không xuất box đó.
    """

    def __init__(
        self, config: DeepSortConfig,
        *, backend_factory: Callable | None = None,
    ):
        self.config = config
        self._factory = backend_factory if backend_factory is not None else _create_backend
        self.reset()

    def reset(self) -> None:
        """Tạo backend mới để xóa cả track, bộ nhớ đặc trưng và bộ đếm ID.

        Model có thể được nạp lại: gọi ở đầu sequence, không gọi mỗi frame.
        """
        backend_kwargs = asdict(self.config)
        backend_kwargs.pop("min_confidence", None)
        backend = self._factory(**backend_kwargs)
        self._backend = backend
        self._last_frame_id = 0
        self._needs_reset = False

    def update(
        self, frame_id: int, frame: "np.ndarray | None", detections: list[Detection],
        *, embeds: list | None = None,
    ) -> list[Track]:
        """Cập nhật đúng một frame; không được bỏ qua frame có detections=[]."""
        import numpy as np

        if self._needs_reset:
            raise RuntimeError("Previous backend/output error; reset before continuing")
        _check_integer("frame_id", frame_id, minimum=1)
        if frame_id != self._last_frame_id + 1:
            raise ValueError(f"Expected frame {self._last_frame_id + 1}, got {frame_id}")

        if embeds is not None and len(embeds) != len(detections):
            raise ValueError("embeds length must match detections length")

        if embeds is None or frame is not None:
            if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                    or frame.ndim != 3 or frame.shape[2] != 3
                    or frame.shape[0] == 0 or frame.shape[1] == 0):
                raise ValueError("frame must be a non-empty BGR uint8 image of shape HxWx3")
            height, width = frame.shape[:2]
        else:
            height, width = None, None

        min_conf = self.config.min_confidence
        raw_detections = []
        filtered_embeds = [] if embeds is not None else None
        for idx, detection in enumerate(detections):
            if not isinstance(detection, Detection):
                raise TypeError("detections must contain Detection objects")
            if detection.frame_id != frame_id:
                raise ValueError("Detection frame_id does not match the current frame")
            box = detection.bbox
            if height is not None and width is not None:
                if box.x1 < 0 or box.y1 < 0 or box.x2 > width or box.y2 > height:
                    raise ValueError("Detection bounding box exceeds current image bounds")
            elif box.x1 < 0 or box.y1 < 0:
                raise ValueError("Detection bounding box must have non-negative coordinates")
            # Backend cắt crop bằng int(width/height). Box dưới 1 pixel sẽ tạo crop rỗng.
            if int(box.width) < 1 or int(box.height) < 1:
                raise ValueError("Detection must have width/height >= 1 pixel for embedding")
            if detection.confidence < min_conf:
                continue
            raw_detections.append((
                [box.x1, box.y1, box.width, box.height],
                detection.confidence, detection.class_id,
            ))
            if filtered_embeds is not None:
                filtered_embeds.append(embeds[idx])

        # Sau khi backend đã đổi trạng thái, lỗi không được khắc phục bằng cách
        # phát lại cùng frame. Nếu lỗi xảy ra, yêu cầu reset và chạy lại sequence.
        self._needs_reset = True
        if filtered_embeds is not None:
            backend_tracks = self._backend.update_tracks(raw_detections, embeds=filtered_embeds)
        else:
            backend_tracks = self._backend.update_tracks(raw_detections, frame=frame)
        tracks = []
        seen_ids = set()
        for backend_track in backend_tracks:
            if not backend_track.is_confirmed() or backend_track.time_since_update != 0:
                continue
            box = backend_track.to_ltrb(orig=True, orig_strict=True)
            if box is None:
                continue
            # deep-sort-realtime trả ID dạng chuỗi số khi không dùng today/date.
            track_id = backend_track.track_id
            if isinstance(track_id, str) and track_id.isdecimal():
                track_id = int(track_id)
            _check_integer("track_id", track_id, minimum=1)
            if track_id in seen_ids:
                raise ValueError(f"Duplicate track_id {track_id} in frame {frame_id}")
            seen_ids.add(track_id)
            tracks.append(Track(
                frame_id=frame_id, track_id=track_id,
                bbox=BoundingBox(*(float(value) for value in box)),
                confidence=backend_track.get_det_conf(),
                class_id=backend_track.get_det_class(),
                metadata_source="matched_detection",
            ))
        self._last_frame_id = frame_id
        self._needs_reset = False
        return tracks
