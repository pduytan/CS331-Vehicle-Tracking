"""Vẽ trên bản sao ảnh và ghi/kiểm chứng video, độc lập với thuật toán tracker."""

from pathlib import Path
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .types import SequenceMetadata, Track


@dataclass(frozen=True)
class VisualizationConfig:
    show_class: bool = True
    show_confidence: bool = True
    show_ignore_regions: bool = True
    ignored_regions_file: str | None = None


def load_visualization_config(document, project_root):
    """Optional display-only configuration; null path means no region source."""
    section = document.get("visualization", {})
    if not isinstance(section, dict):
        raise ValueError("visualization must be a mapping")
    settings = VisualizationConfig(**section)
    for name in ("show_class", "show_confidence", "show_ignore_regions"):
        if type(getattr(settings, name)) is not bool:
            raise TypeError(f"visualization.{name} must be a boolean")
    path = settings.ignored_regions_file
    if path is not None:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("visualization.ignored_regions_file must be a non-empty path or null")
        path = Path(path).expanduser()
        path = (path if path.is_absolute() else Path(project_root) / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Ignore regions not found: {path}")
        settings = VisualizationConfig(settings.show_class, settings.show_confidence,
                                       settings.show_ignore_regions, str(path))
    return settings


def track_color(track_id: int) -> tuple[int, int, int]:
    """Màu BGR chỉ phụ thuộc ID; không đổi khi thứ tự track thay đổi."""
    return tuple(64 + ((track_id * factor) % 192) for factor in (37, 67, 97))


def draw_tracks(frame, tracks: list[Track], frame_id: int, *, class_names=None,
                ignored_regions=(), show_class=True, show_confidence=True,
                show_ignore_regions=True):
    """Không vẽ lên frame gốc vì ảnh đó còn được dùng để trích xuất đặc trưng.

    Chỉ tọa độ vẽ được giới hạn trong ảnh; Track và file prediction giữ nguyên.
    Class/score là metadata detection của frame hiện tại, không làm ổn định
    class theo trajectory và không phải xác suất tracker giữ đúng danh tính.
    """
    image = frame.copy()
    height, width = image.shape[:2]
    if show_ignore_regions and ignored_regions:
        # Use the union mask so overlapping regions are not tinted twice.
        mask = np.zeros((height, width), dtype=bool)
        for x, y, w, h in ignored_regions:
            left, top = max(0, math.floor(x)), max(0, math.floor(y))
            right, bottom = min(width, math.ceil(x+w)), min(height, math.ceil(y+h))
            if right > left and bottom > top:
                mask[top:bottom, left:right] = True
        tint = np.zeros_like(image)
        tint[:, :] = (0, 0, 255)
        blended = cv2.addWeighted(image, .75, tint, .25, 0)
        image[mask] = blended[mask]
        for x, y, w, h in ignored_regions:
            left, top = max(0, math.floor(x)), max(0, math.floor(y))
            right, bottom = min(width, math.ceil(x+w)), min(height, math.ceil(y+h))
            if right > left and bottom > top:
                cv2.rectangle(image, (left, top), (right-1, bottom-1), (0, 0, 255), 1)
        cv2.putText(image, "IGNORE (display only)", (5, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 255), 1, cv2.LINE_AA)
    for track in tracks:
        box = track.bbox
        left = max(0, min(width - 1, round(box.x1)))
        top = max(0, min(height - 1, round(box.y1)))
        right = max(0, min(width - 1, round(box.x2)))
        bottom = max(0, min(height - 1, round(box.y2)))
        color = track_color(track.track_id)
        cv2.rectangle(image, (left, top), (right, bottom), color, 2)
        label = f"ID {track.track_id}"
        if show_class:
            if track.class_id is None:
                label += " | class=N/A"
            else:
                name = (class_names or {}).get(track.class_id, "unknown")
                label += f" | {name} (class={track.class_id})"
        if show_confidence:
            label += (" | det_conf=N/A" if track.confidence is None
                      else f" | det_conf={track.confidence:.2f}")
        # Keep the whole label inside the image and readable on bright vehicles.
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        label_x = max(0, min(left, width - text_width - 2))
        label_y = min(height - baseline - 1, max(text_height + 2, top - 5))
        cv2.rectangle(image, (label_x, max(0, label_y - text_height - 2)),
                      (min(width - 1, label_x + text_width + 2), label_y + baseline), (0, 0, 0), -1)
        cv2.putText(image, label, (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(image, f"Frame {frame_id} | Tracks {len(tracks)}", (5, height - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return image


class AnnotatedVideoWriter:
    """MP4/mp4v theo FPS và kích thước gốc, không tự resize frame."""

    def __init__(self, path: str | Path, metadata: SequenceMetadata):
        self.path = Path(path)
        self.metadata = metadata
        self._writer = None

    def __enter__(self):
        if self.path.exists():
            raise FileExistsError(f"Video already exists: {self.path}")
        # mp4v có thể âm thầm cắt một pixel nếu chiều ảnh lẻ. Báo lỗi thay vì đổi ảnh.
        if self.metadata.width % 2 or self.metadata.height % 2:
            raise ValueError("mp4v output requires even image width and height")
        self._writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.metadata.fps,
            (self.metadata.width, self.metadata.height),
        )
        if not self._writer.isOpened():
            self._writer.release()
            self._writer = None
            raise RuntimeError(f"Cannot open MP4 writer: {self.path}")
        return self

    def write(self, frame) -> None:
        if self._writer is None:
            raise RuntimeError("Video writer is not open")
        if (frame.shape != (self.metadata.height, self.metadata.width, 3)
                or str(frame.dtype) != "uint8"):
            raise ValueError("Video frame must match the original size and uint8 BGR format")
        self._writer.write(frame)

    def __exit__(self, *exc):
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def verify_video(path: str | Path, metadata: SequenceMetadata) -> dict:
    """Giải mã từng frame sau release; không chỉ tin metadata frame count."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot reopen output video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != (metadata.height, metadata.width):
                raise ValueError("Decoded video resolution does not match sequence metadata")
            count += 1
        if count != metadata.num_frames:
            raise ValueError(f"Expected {metadata.num_frames} video frames, decoded {count}")
        if abs(fps - metadata.fps) > 0.01:
            raise ValueError(f"Expected video FPS {metadata.fps}, got {fps}")
        return {"status": "passed", "decoded_frames": count, "fps": fps,
                "width": metadata.width, "height": metadata.height, "codec_requested": "mp4v"}
    finally:
        capture.release()
