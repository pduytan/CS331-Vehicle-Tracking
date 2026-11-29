"""Đọc CSV của một sequence; không chạy lại detector hay lọc confidence."""

import csv
from collections.abc import Collection
from pathlib import Path

from .types import BoundingBox, Detection, SequenceMetadata


DETECTION_COLUMNS = (
    "frame_id", "class_id", "confidence", "x1", "y1", "x2", "y2"
)


def load_detection_cache(
    path: str | Path, metadata: SequenceMetadata, class_ids: Collection[int]
) -> dict[int, list[Detection]]:
    """Nhóm detection theo frame; frame vắng mặt được đọc bằng cache.get(id, []).

    Đọc theo tên cột, không phụ thuộc thứ tự header. Class phải thuộc mapping
    chung. CSV có thể chưa được sắp xếp. Chấp nhận file chỉ có header, nhưng không
    chấp nhận file rỗng hoàn toàn. Mỗi lỗi dữ liệu đều chỉ rõ file và dòng.
    Box vượt biên bị từ chối, không tự cắt hay thay đổi đầu ra detector.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Detection CSV not found: {path}")

    cache: dict[int, list[Detection]] = {}
    # utf-8-sig đọc được cả CSV UTF-8 thường và CSV có BOM từ Excel.
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            header = reader.fieldnames
            # So cả số lượng để từ chối header có tên cột lặp lại.
            if (header is None or len(header) != len(DETECTION_COLUMNS)
                    or set(header) != set(DETECTION_COLUMNS)):
                raise ValueError(
                    f"Expected header {','.join(DETECTION_COLUMNS)}, "
                    f"got {reader.fieldnames!r}"
                )
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Row has missing or extra columns")

                detection = Detection(
                    frame_id=int(row["frame_id"]),
                    bbox=BoundingBox(
                        x1=float(row["x1"]), y1=float(row["y1"]),
                        x2=float(row["x2"]), y2=float(row["y2"]),
                    ),
                    confidence=float(row["confidence"]),
                    class_id=int(row["class_id"]),
                )
                if detection.frame_id > metadata.num_frames:
                    raise ValueError(
                        f"frame_id must be in 1..{metadata.num_frames}"
                    )
                if detection.class_id not in class_ids:
                    raise ValueError(f"Unknown class_id: {detection.class_id}")
                box = detection.bbox
                # Quy ước xyxy liên tục: cạnh phải/dưới được bằng width/height.
                if (box.x1 < 0 or box.y1 < 0
                        or box.x2 > metadata.width or box.y2 > metadata.height):
                    raise ValueError(
                        f"Bounding box exceeds image bounds "
                        f"{metadata.width}x{metadata.height}"
                    )
                cache.setdefault(detection.frame_id, []).append(detection)
        except (ValueError, TypeError, csv.Error) as error:
            raise ValueError(
                f"{path}: line {max(reader.line_num, 1)}: {error}"
            ) from error
    return cache
