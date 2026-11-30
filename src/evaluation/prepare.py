"""Chuẩn bị GT/prediction cho protocol của dự án, không tính metrics.

Giữ frame ID gốc. Evaluator Bước 6 BẮT BUỘC dùng evaluated_frames.csv để
loại timestep chưa gán nhãn, không được coi timeline trống là GT negative.
"""

import csv
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
import re

import yaml

from datasets.sequence import read_sequence_info
from tracking.types import BoundingBox, Track
from .types import GroundTruth

# Package data không import pandas ở hai module này; dùng lại policy/checksum chung.
from data.ignore_regions import filter_ignored_boxes
from data.utils import sha256

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _csv_rows(path: Path, columns: int):
    """GT/prediction không header; file rỗng hợp lệ khi không có đối tượng."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            for row in reader:
                if len(row) != columns:
                    raise ValueError(f"Expected {columns} columns, got {len(row)}")
                yield reader.line_num, row
        except (ValueError, csv.Error) as error:
            raise ValueError(f"{path}: line {reader.line_num}: {error}") from error


def _metadata_rows(path: Path, required: set[str], sequence: str):
    """Metadata có thể có thêm cột (density, attributes_json...) và sequence khác."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            header = reader.fieldnames
            if (header is None or len(header) != len(set(header))
                    or not required.issubset(header)):
                raise ValueError(f"Expected unique header containing {sorted(required)}")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Missing or extra columns")
                if row["sequence"] == sequence:
                    yield reader.line_num, row
        except (ValueError, csv.Error) as error:
            raise ValueError(f"{path}: line {max(reader.line_num, 1)}: {error}") from error


def _frame_set(path: Path, sequence: str, length: int) -> set[int]:
    result = set()
    for line, row in _metadata_rows(path, {"sequence", "frame_id"}, sequence):
        try:
            frame = int(row["frame_id"])
            if not 1 <= frame <= length or frame in result:
                raise ValueError("Duplicate or out-of-range frame_id")
            result.add(frame)
        except ValueError as error:
            raise ValueError(f"{path}: line {line}: {error}") from error
    return result


def _read_gt(path: Path, length: int, classes: dict) -> list[GroundTruth]:
    result, seen = [], set()
    for line, row in _csv_rows(path, 9):
        try:
            item = GroundTruth(
                int(row[0]), int(row[1]), *map(float, row[2:6]),
                int(row[6]), int(row[7]), float(row[8]),
            )
            key = (item.frame_id, item.track_id)
            if item.frame_id > length or key in seen:
                raise ValueError("Duplicate frame/ID or frame exceeds sequence length")
            if item.class_id not in classes:
                raise ValueError(f"Unknown GT class_id: {item.class_id}")
            seen.add(key)
            result.append(item)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}: line {line}: {error}") from error
    return sorted(result, key=lambda item: (item.frame_id, item.track_id))


def _read_predictions(path: Path, length: int) -> list[Track]:
    result, seen = [], set()
    for line, row in _csv_rows(path, 10):
        try:
            frame, identity = int(row[0]), int(row[1])
            left, top, width, height, score = map(float, row[2:7])
            if width <= 0 or height <= 0 or not all(isfinite(v) for v in (left, top, width, height, score)):
                raise ValueError("Prediction box/score must be finite with positive width/height")
            if any(float(value) != -1 for value in row[7:]):
                raise ValueError("Prediction columns 8..10 must be -1, not class/visibility")
            item = Track(frame, identity, BoundingBox(left, top, left + width, top + height),
                         None if score == -1 else score)
            key = (frame, identity)
            if frame > length or key in seen:
                raise ValueError("Duplicate frame/ID or frame exceeds sequence length")
            seen.add(key)
            result.append(item)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}: line {line}: {error}") from error
    return sorted(result, key=lambda item: (item.frame_id, item.track_id))


def _regions(path: Path, sequence: str) -> list[tuple]:
    result = []
    for line, row in _metadata_rows(path, {"sequence", "x", "y", "w", "h"}, sequence):
        try:
            box = tuple(float(row[name]) for name in ("x", "y", "w", "h"))
            if not all(isfinite(value) for value in box) or box[2] <= 0 or box[3] <= 0:
                raise ValueError("Ignore region must be finite with positive size")
            result.append(box)
        except ValueError as error:
            raise ValueError(f"{path}: line {line}: {error}") from error
    return result


def prepare_evaluation(
    config_path: str | Path, run_name: str, *, project_root: str | Path | None = None,
) -> Path:
    """Tạo bundle mới sau khi validate toàn bộ dữ liệu, giữ nguyên các file nguồn."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_name):
        raise ValueError("Invalid run_name; use ASCII letters/digits, '_' or '-'")
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT

    def absolute(value):
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("A non-empty path is required")
        path = Path(value).expanduser()
        return (path if path.is_absolute() else root / path).resolve()

    path = absolute(config_path)
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or not isinstance(config.get("inputs"), dict):
        raise ValueError(f"{path}: inputs must be a mapping")
    inputs = config["inputs"]
    keys = ("sequence_dir", "predictions_file", "annotated_frames_file", "unannotated_frames_file",
            "ignored_regions_file", "classes_file", "preprocessing_file")
    sources = {}
    for key in keys:
        if inputs.get(key) is None:
            raise ValueError(f"{path}: inputs.{key} must be filled")
        sources[key] = absolute(inputs[key])
    expected_base = {"class_mode": "class_agnostic", "evaluation_class_id": 1,
                     "coordinate_origin": 0, "frame_policy": "explicit_evaluated_frame_list"}
    allowed_ignore_policies = ("filter_predictions_only", "filter_gt_and_predictions")
    policy_cfg = config.get("policy")
    if (not isinstance(policy_cfg, dict)
            or set(policy_cfg.keys()) != {*expected_base.keys(), "ignore_policy"}
            or any(policy_cfg.get(key) != value or type(policy_cfg.get(key)) is not type(value)
                   for key, value in expected_base.items())
            or type(policy_cfg.get("ignore_policy")) is not str
            or policy_cfg.get("ignore_policy") not in allowed_ignore_policies):
        raise ValueError("Unsupported evaluation policy; review the baseline policy explicitly")
    ignore_policy = policy_cfg["ignore_policy"]
    expected = {**expected_base, "ignore_policy": ignore_policy}
    classes_document = yaml.safe_load(sources["classes_file"].read_text(encoding="utf-8-sig"))
    classes = classes_document.get("classes") if isinstance(classes_document, dict) else None
    if (not isinstance(classes, dict) or not classes or any(type(k) is not int for k in classes)
            or sorted(classes) != list(range(len(classes)))
            or any(not isinstance(v, str) or not v.strip() for v in classes.values())
            or len(set(classes.values())) != len(classes)):
        raise ValueError("Invalid shared class mapping")
    preprocessing = yaml.safe_load(sources["preprocessing_file"].read_text(encoding="utf-8-sig"))
    if not isinstance(preprocessing, dict):
        raise ValueError("Preprocessing must be a mapping")
    ignore_config = preprocessing.get("ignored_regions", {})
    allowed_preproc_eval_policies = (
        "filter_predictions_at_50_percent_overlap",
        "filter_gt_and_predictions_at_50_percent_overlap",
    )
    if (preprocessing.get("unannotated_frame_policy") != "exclude_from_detection_and_evaluation"
            or not isinstance(ignore_config, dict)
            or ignore_config.get("evaluation_policy") not in allowed_preproc_eval_policies):
        raise ValueError("Unsupported preprocessing evaluation policy")
    threshold = ignore_config.get("overlap_threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or threshold != 0.5:
        raise ValueError("Baseline requires overlap_threshold=0.5")

    metadata, _, _ = read_sequence_info(sources["sequence_dir"])
    gt_path = sources["sequence_dir"] / "gt/gt.txt"
    evaluated = _frame_set(sources["annotated_frames_file"], metadata.name, metadata.num_frames)
    excluded = _frame_set(sources["unannotated_frames_file"], metadata.name, metadata.num_frames)
    if evaluated & excluded or evaluated | excluded != set(range(1, metadata.num_frames + 1)):
        raise ValueError("Annotated/unannotated frame sets must be disjoint and cover the entire timeline")
    if not evaluated:
        raise ValueError("Sequence has no evaluated frames")
    gt = _read_gt(gt_path, metadata.num_frames, classes)
    if any(item.frame_id not in evaluated for item in gt):
        raise ValueError("GT appears in an unannotated frame; metadata contradicts GT")
    predictions = _read_predictions(sources["predictions_file"], metadata.num_frames)
    regions = _regions(sources["ignored_regions_file"], metadata.name)
    on_evaluated_frames = [item for item in predictions if item.frame_id in evaluated]

    if ignore_policy == "filter_gt_and_predictions":
        # Protocol v2: lọc ignore đối xứng cả GT và prediction với cùng union ignore mask (>= 50% visible area).
        gt_candidates = [(item.left, item.top, item.width, item.height, idx) for idx, item in enumerate(gt)]
        gt_kept = filter_ignored_boxes(gt_candidates, regions, metadata.width, metadata.height, threshold)
        gt_kept_indices = {int(box[4]) for box in gt_kept}
        gt_filtered = [item for idx, item in enumerate(gt) if idx in gt_kept_indices]

        pred_candidates = [
            (item.bbox.x1, item.bbox.y1, item.bbox.width, item.bbox.height, idx)
            for idx, item in enumerate(on_evaluated_frames)
        ]
        kept = filter_ignored_boxes(pred_candidates, regions, metadata.width, metadata.height, threshold)
        kept_indices = {int(box[4]) for box in kept}
        outside = []
        filtered = [item for idx, item in enumerate(on_evaluated_frames) if idx in kept_indices]
    else:
        gt_filtered = gt
        # Protocol v1 legacy: chỉ lọc prediction có phần nhìn thấy trong ảnh; giữ box hoàn toàn ngoài ảnh.
        candidates, outside = [], []
        for index, item in enumerate(on_evaluated_frames):
            box = item.bbox
            if box.x1 >= metadata.width or box.y1 >= metadata.height or box.x2 <= 0 or box.y2 <= 0:
                outside.append(index)
            else:
                candidates.append((box.x1, box.y1, box.width, box.height, index))
        kept = filter_ignored_boxes(candidates, regions, metadata.width, metadata.height, threshold)
        kept_indices = {int(box[4]) for box in kept} | set(outside)
        filtered = [item for index, item in enumerate(on_evaluated_frames) if index in kept_indices]

    output_config = config.get("output")
    if not isinstance(output_config, dict):
        raise ValueError("output must be a mapping")
    output_root = absolute(output_config.get("root_dir"))
    # Không để kết quả nằm trong sequence, tránh trộn với GT/ảnh gốc.
    if output_root == sources["sequence_dir"] or output_root.is_relative_to(sources["sequence_dir"]):
        raise ValueError("Evaluation output must be outside the source sequence")
    destination = output_root / run_name
    for source in (*sources.values(), gt_path):
        if source == destination or source.is_relative_to(destination):
            raise ValueError("Evaluation output must not contain source files")
    report = {
        "status": "prepared", "metrics": None, "sequence": metadata.name,
        "protocol_version": 2 if ignore_policy == "filter_gt_and_predictions" else 1,
        "policy": expected, "ignore_overlap_threshold": threshold,
        "ignore_overlap_method": "union_pixel_mask / visible_box_area; floor/ceil rasterization",
        "evaluation_class": {"id": 1, "name": "vehicle", "source_classes": classes},
        "counts": {"timeline_frames": metadata.num_frames, "evaluated_frames": len(evaluated),
                   "excluded_frames": len(excluded), "gt_input": len(gt),
                   "gt_removed_ignore": len(gt) - len(gt_filtered), "gt_output": len(gt_filtered),
                   "predictions_input": len(predictions),
                   "predictions_removed_unannotated": len(predictions) - len(on_evaluated_frames),
                   "predictions_removed_ignore": len(on_evaluated_frames) - len(filtered),
                   "predictions_outside_image_kept": len(outside), "predictions_output": len(filtered),
                   "ignore_regions": len(regions)},
        "requires_evaluated_frame_mask": True,
        "evaluator_note": "Preserve original frame IDs; Step 6 must select evaluated timesteps explicitly. Not an official benchmark result.",
        "sources": {key: str(value) for key, value in sources.items()},
        "source_sha256": {key: sha256(value) for key, value in sources.items() if value.is_file()},
    }
    report["sources"]["gt_file"] = str(gt_path)
    report["sources"]["seqinfo_file"] = str(sources["sequence_dir"] / "seqinfo.ini")
    report["sources"]["configuration_file"] = str(path)
    report["source_sha256"]["gt_file"] = sha256(gt_path)
    report["source_sha256"]["seqinfo_file"] = sha256(sources["sequence_dir"] / "seqinfo.ini")
    report["source_sha256"]["configuration_file"] = sha256(path)
    # Reserve sau validate; không ghi đè lần chạy cũ hoặc sửa file nguồn.
    destination.mkdir(parents=True, exist_ok=False)
    report_path = destination / "preparation_report.json"
    try:
        (destination / "gt" / metadata.name).mkdir(parents=True)
        (destination / "predictions").mkdir()
        with (destination / "gt" / metadata.name / "gt.txt").open("x", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(item.evaluation_row() for item in gt_filtered)
        # Dùng lại quy tắc prediction 10 cột của Bước 4.
        from tracking.export_mot import mot_row
        with (destination / "predictions" / f"{metadata.name}.txt").open("x", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(mot_row(item) for item in filtered)
        for filename, frames in (("evaluated_frames.csv", evaluated), ("excluded_frames.csv", excluded)):
            with (destination / filename).open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["sequence", "frame_id"])
                writer.writerows((metadata.name, frame) for frame in sorted(frames))
        (destination / "sequence_info.json").write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")
        (destination / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        raise
    return destination
