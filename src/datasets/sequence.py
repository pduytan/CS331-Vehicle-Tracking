"""Đọc sequence MOT-style và prediction CSV theo hợp đồng của nhóm.

Metadata có một nguồn duy nhất là seqinfo.ini. Không đọc gt/gt.txt làm
detection và không loại frame thiếu annotation ở giai đoạn chạy tracker.
"""

from configparser import ConfigParser, Error as ConfigParserError
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

from tracking.detection_cache import DETECTION_COLUMNS, load_detection_cache
from tracking.types import Detection, SequenceMetadata

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class SequenceConfig:
    """Cấu hình đã được đọc: các đường dẫn đều là đường dẫn tuyệt đối."""

    metadata: SequenceMetadata
    frames_dir: Path
    detections_file: Path
    frame_pattern: str
    class_names: dict[int, str]


def read_sequence_info(sequence_dir: str | Path) -> tuple[SequenceMetadata, Path, str]:
    """Đọc metadata từ INI; ảnh export của project được đánh số 6 chữ số.

    Không suy chiều dài từ CSV vì frame cuối có thể không có detection.
    """
    sequence_dir = Path(sequence_dir).resolve()
    path = sequence_dir / "seqinfo.ini"
    if not path.is_file():
        raise FileNotFoundError(f"Sequence info not found: {path}")
    parser = ConfigParser(interpolation=None)
    try:
        with path.open(encoding="utf-8-sig") as stream:
            parser.read_file(stream)
        section = parser["Sequence"]
        metadata = SequenceMetadata(
            name=section["name"], width=section.getint("imWidth"),
            height=section.getint("imHeight"), fps=section.getfloat("frameRate"),
            num_frames=section.getint("seqLength"),
        )
        if metadata.name != sequence_dir.name:
            raise ValueError("Sequence name must match its directory name")
        image_directory = Path(section["imDir"])
        frames_dir = (sequence_dir / image_directory).resolve()
        if image_directory.is_absolute() or not frames_dir.is_relative_to(sequence_dir):
            raise ValueError("imDir must stay inside the sequence directory")
        extension = section["imExt"].lower()
        if extension not in (".jpg", ".jpeg", ".png", ".bmp"):
            raise ValueError(f"Unsupported imExt: {extension!r}")
    except (KeyError, ValueError, TypeError, ConfigParserError) as error:
        raise ValueError(f"{path}: invalid sequence info: {error}") from error
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")
    return metadata, frames_dir, "{frame_id:06d}" + extension


def load_sequence_config(
    config_path: str | Path = "configs/deepsort.yaml",
    project_root: str | Path | None = None,
) -> SequenceConfig:
    """Đọc directory, detections_file và classes_file; metadata lấy từ INI.

    Mặc định root được xác định từ vị trí module, không từ CWD của notebook.
    project_root cho phép kiểm tra với một thư mục dữ liệu giả độc lập.
    """
    import yaml

    root = (Path(project_root) if project_root is not None
            else Path(__file__).resolve().parents[2]).resolve()

    def absolute_path(value: str) -> Path:
        path = Path(value).expanduser()
        return (path if path.is_absolute() else root / path).resolve()

    path = absolute_path(str(config_path))
    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error

    def required(key: str):
        value = config
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                raise ValueError(f"{path}: missing configuration: {key}")
            value = value[part]
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{path}: configuration must be filled: {key}")
        return value

    def required_path(key: str) -> Path:
        value = required(key)
        if not isinstance(value, str):
            raise ValueError(f"{path}: {key} must be a string")
        return absolute_path(value)

    # Từ chối cấu hình mô tả hệ tọa độ khác thay vì âm thầm đọc sai box.
    expected = {
        "format": "csv",
        "frame_id_start": 1, "bbox_format": "xyxy", "coordinate_origin": 0,
        "coordinate_space": "original_image_pixels",
    }
    for key, value in expected.items():
        actual = required(f"detection_cache.{key}")
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{path}: unsupported detection_cache.{key}: {actual!r}")

    columns = required("detection_cache.columns")
    if (not isinstance(columns, list) or not all(isinstance(c, str) for c in columns)
            or len(columns) != len(DETECTION_COLUMNS) or set(columns) != set(DETECTION_COLUMNS)):
        raise ValueError(f"{path}: detection_cache.columns must name the seven detection fields")

    classes_file = required_path("dataset.classes_file")
    try:
        document = yaml.safe_load(classes_file.read_text(encoding="utf-8-sig"))
        classes = document.get("classes") if isinstance(document, dict) else None
        if (not isinstance(classes, dict) or not classes
                or any(type(key) is not int for key in classes)
                or sorted(classes) != list(range(len(classes)))
                or any(not isinstance(name, str) or not name.strip() for name in classes.values())
                or len(set(classes.values())) != len(classes)):
            raise ValueError("classes must map consecutive integer IDs from 0 to unique names")
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{classes_file}: invalid class mapping: {error}") from error

    sequence_dir = required_path("dataset.sequence.directory")
    metadata, frames_dir, pattern = read_sequence_info(sequence_dir)
    detections_file = required_path("dataset.sequence.detections_file")
    if not detections_file.is_file():
        raise FileNotFoundError(f"Detection CSV not found: {detections_file}")
    return SequenceConfig(metadata, frames_dir, detections_file, pattern, dict(classes))


class SequenceReader:
    """Cache detection một lần; đọc ảnh lần lượt để không giữ cả video trong RAM."""

    def __init__(self, config: SequenceConfig):
        self.config = config
        self.metadata = config.metadata
        self._detections = load_detection_cache(
            config.detections_file, self.metadata, config.class_names
        )

    def frame_path(self, frame_id: int) -> Path:
        """Không cho đọc frame ngoài miền đã khai báo trong metadata."""
        if isinstance(frame_id, bool) or not isinstance(frame_id, int):
            raise TypeError("frame_id must be an integer")
        if not 1 <= frame_id <= self.metadata.num_frames:
            raise ValueError(f"frame_id must be in 1..{self.metadata.num_frames}")
        return self.config.frames_dir / self.config.frame_pattern.format(frame_id=frame_id)

    def read_frame(self, frame_id: int) -> "np.ndarray":
        """Trả ảnh BGR uint8, quy ước mặc định của OpenCV, chưa chuyển RGB.

        Đọc bytes bằng NumPy rồi imdecode để hỗ trợ đường dẫn tiếng Việt
        trên Windows. Không resize, không bỏ frame thiếu hoặc ảnh hỏng.
        """
        path = self.frame_path(frame_id)
        if not path.is_file():
            raise FileNotFoundError(f"Frame {frame_id} not found: {path}")

        import cv2
        import numpy as np

        encoded = np.fromfile(path, dtype=np.uint8)
        if encoded.size == 0:
            raise ValueError(f"Frame {frame_id} is empty: {path}")
        try:
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except cv2.error as error:
            raise ValueError(f"Cannot decode frame {frame_id}: {path}") from error
        if image is None:
            raise ValueError(f"Cannot decode frame {frame_id}: {path}")
        if image.shape[:2] != (self.metadata.height, self.metadata.width):
            raise ValueError(
                f"Frame {frame_id}: expected {self.metadata.width}x{self.metadata.height}, "
                f"got {image.shape[1]}x{image.shape[0]}: {path}"
            )
        return image

    def get_detections(self, frame_id: int) -> list[Detection]:
        """Trả list mới để code gọi không sửa nhầm cache bên trong."""
        self.frame_path(frame_id)  # Kiểm tra miền frame, không đọc ảnh.
        return list(self._detections.get(frame_id, []))

    def __iter__(self) -> Iterator[tuple[int, "np.ndarray", list[Detection]]]:
        """Duyệt đầy đủ frame, kể cả khi CSV không có detection ở frame đó."""
        for frame_id in range(1, self.metadata.num_frames + 1):
            yield frame_id, self.read_frame(frame_id), self.get_detections(frame_id)
