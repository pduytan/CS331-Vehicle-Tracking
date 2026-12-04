"""Lọc prediction hoặc track nằm chủ yếu trong vùng DETRAC ignore."""
import math
import csv
from pathlib import Path

import numpy as np


def load_ignored_regions(path, sequence):
    """Read sequence-specific XYWH for display; never filter tracker input.

    Evaluation keeps its existing preparation/parser/filter policy unchanged.
    """
    regions = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames
        if (fields is None or len(fields) != len(set(fields))
                or not {"sequence", "x", "y", "w", "h"}.issubset(fields)):
            raise ValueError(f"{path}: invalid ignore-region header")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path}: line {reader.line_num}: invalid columns")
            if row["sequence"] != sequence:
                continue
            box = tuple(float(row[k]) for k in ("x", "y", "w", "h"))
            if not all(math.isfinite(v) for v in box) or box[2] <= 0 or box[3] <= 0:
                raise ValueError(f"{path}: line {reader.line_num}: invalid ignore box")
            regions.append(box)
    return regions


def filter_ignored_boxes(boxes, regions, width, height, threshold=0.5):
    """Remove boxes whose visible area overlaps ignore regions by threshold."""
    if len(regions) == 0:
        return list(boxes)
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")

    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, box_width, box_height in regions:
        left = max(0, int(math.floor(x)))
        top = max(0, int(math.floor(y)))
        right = min(width, int(math.ceil(x + box_width)))
        bottom = min(height, int(math.ceil(y + box_height)))
        if right > left and bottom > top:
            mask[top:bottom, left:right] = 1

    # Integral image tính giao box-ignore nhanh mà không đếm vùng chồng lặp.
    # Phép inclusion-exclusion có thể có kết quả trung gian âm. uint64 mặc định
    # của cumsum trên mask uint8 gây underflow/overflow dù diện tích cuối dương.
    integral = np.pad(mask.cumsum(0, dtype=np.int64).cumsum(1, dtype=np.int64), ((1, 0), (1, 0)))
    kept = []
    for box in boxes:
        x, y, box_width, box_height = box[:4]
        left = max(0, int(math.floor(x)))
        top = max(0, int(math.floor(y)))
        right = min(width, int(math.ceil(x + box_width)))
        bottom = min(height, int(math.ceil(y + box_height)))
        area = max(0, right - left) * max(0, bottom - top)
        if area == 0:
            continue
        overlap = (
            integral[bottom, right] - integral[top, right]
            - integral[bottom, left] + integral[top, left]
        )
        if overlap / area < threshold:
            kept.append(box)
    return kept
