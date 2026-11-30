"""Chuyển bundle Bước 5 sang dictionary metric API của TrackEval.

Không dùng loader pedestrian/MOT17, không lọc ignore lần nữa. Frame thiếu nhãn
được bỏ khỏi danh sách timestep, không biến thành frame negative giả.
"""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from tracking.types import SequenceMetadata
from .prepare import _frame_set, _read_gt, _read_predictions


def box_iou(gt_boxes: np.ndarray, prediction_boxes: np.ndarray) -> np.ndarray:
    """IoU xywh liên tục: không +1 pixel, không clip box gốc vào ảnh."""
    if len(gt_boxes) == 0 or len(prediction_boxes) == 0:
        return np.zeros((len(gt_boxes), len(prediction_boxes)), dtype=np.float64)
    top_left = np.maximum(gt_boxes[:, None, :2], prediction_boxes[None, :, :2])
    bottom_right = np.minimum(
        (gt_boxes[:, :2] + gt_boxes[:, 2:])[:, None, :],
        (prediction_boxes[:, :2] + prediction_boxes[:, 2:])[None, :, :],
    )
    overlap = np.maximum(0, bottom_right - top_left)
    intersection = overlap[..., 0] * overlap[..., 1]
    gt_area = gt_boxes[:, 2] * gt_boxes[:, 3]
    pred_area = prediction_boxes[:, 2] * prediction_boxes[:, 3]
    result = intersection / (gt_area[:, None] + pred_area[None, :] - intersection)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite IoU; check bounding box magnitudes")
    return result


def build_metric_data(gt, predictions, evaluated_frames: list[int]) -> dict:
    """Remap ID RIÊNG cho GT/prediction; không ép danh tính hai bên bằng nhau.

    Bỏ timestep chưa được đánh giá chỉ trong bộ nhớ. Quan sát liên tục được
    hiểu theo thứ tự các frame đánh giá kế tiếp; file nguồn không đổi số frame.
    """
    if (not evaluated_frames or any(type(frame) is not int or frame < 1 for frame in evaluated_frames)
            or evaluated_frames != sorted(set(evaluated_frames))):
        raise ValueError("evaluated_frames must be non-empty, sorted and unique")
    selected = set(evaluated_frames)
    gt = [item for item in gt if item.frame_id in selected]
    predictions = [item for item in predictions if item.frame_id in selected]
    gt_map = {identity: index for index, identity in enumerate(sorted({item.track_id for item in gt}))}
    pred_map = {identity: index for index, identity in enumerate(sorted({item.track_id for item in predictions}))}
    gt_by_frame, pred_by_frame = {}, {}
    for item in gt:
        gt_by_frame.setdefault(item.frame_id, []).append(item)
    for item in predictions:
        pred_by_frame.setdefault(item.frame_id, []).append(item)
    data = {
        "num_timesteps": len(evaluated_frames),
        "num_gt_ids": len(gt_map), "num_tracker_ids": len(pred_map),
        "num_gt_dets": len(gt), "num_tracker_dets": len(predictions),
        "gt_ids": [], "tracker_ids": [], "similarity_scores": [],
        "gt_dets": [], "tracker_dets": [],
    }
    for frame in evaluated_frames:
        gt_frame = gt_by_frame.get(frame, [])
        pred_frame = pred_by_frame.get(frame, [])
        gt_ids = np.array([gt_map[item.track_id] for item in gt_frame], dtype=np.int64)
        pred_ids = np.array([pred_map[item.track_id] for item in pred_frame], dtype=np.int64)
        if len(set(gt_ids)) != len(gt_ids) or len(set(pred_ids)) != len(pred_ids):
            raise ValueError(f"Duplicate identity in frame {frame}")
        gt_boxes = np.array([(item.left, item.top, item.width, item.height) for item in gt_frame],
                            dtype=np.float64).reshape(-1, 4)
        pred_boxes = np.array([(item.bbox.x1, item.bbox.y1, item.bbox.width, item.bbox.height)
                              for item in pred_frame], dtype=np.float64).reshape(-1, 4)
        data["gt_ids"].append(gt_ids)
        data["tracker_ids"].append(pred_ids)
        data["gt_dets"].append(gt_boxes)
        data["tracker_dets"].append(pred_boxes)
        data["similarity_scores"].append(box_iou(gt_boxes, pred_boxes))
    return data


def load_metric_bundle(bundle_dir: str | Path) -> tuple[dict, dict, dict[str, Path]]:
    """Đọc bundle đã prepared; không yêu cầu ảnh hoặc source paths còn tồn tại."""
    bundle = Path(bundle_dir).resolve()
    files = {name: bundle / name for name in (
        "preparation_report.json", "sequence_info.json", "evaluated_frames.csv", "excluded_frames.csv"
    )}
    report = json.loads(files["preparation_report.json"].read_text(encoding="utf-8"))
    if report.get("status") != "prepared" or report.get("requires_evaluated_frame_mask") is not True:
        raise ValueError("Bundle must be prepared and explicitly require the evaluated frame mask")
    expected_base = {"class_mode": "class_agnostic", "evaluation_class_id": 1,
                     "coordinate_origin": 0, "frame_policy": "explicit_evaluated_frame_list"}
    allowed_ignore_policies = ("filter_predictions_only", "filter_gt_and_predictions")
    policy = report.get("policy")
    if (not isinstance(policy, dict)
            or set(policy.keys()) != {*expected_base.keys(), "ignore_policy"}
            or any(policy.get(key) != value or type(policy.get(key)) is not type(value)
                   for key, value in expected_base.items())
            or type(policy.get("ignore_policy")) is not str
            or policy.get("ignore_policy") not in allowed_ignore_policies):
        raise ValueError("Bundle has an unsupported preparation policy")
    metadata = SequenceMetadata(**json.loads(files["sequence_info.json"].read_text(encoding="utf-8")))
    if metadata.name != report.get("sequence") or Path(metadata.name).name != metadata.name:
        raise ValueError("Invalid/mismatched sequence name in bundle")
    files["gt"] = bundle / "gt" / metadata.name / "gt.txt"
    files["predictions"] = bundle / "predictions" / f"{metadata.name}.txt"
    evaluated = _frame_set(files["evaluated_frames.csv"], metadata.name, metadata.num_frames)
    excluded = _frame_set(files["excluded_frames.csv"], metadata.name, metadata.num_frames)
    if evaluated & excluded or evaluated | excluded != set(range(1, metadata.num_frames + 1)):
        raise ValueError("Bundle frame lists must be disjoint and cover the timeline")
    # Tái dùng parser nội bộ cùng package: GT 9 cột, prediction 10 cột.
    gt = _read_gt(files["gt"], metadata.num_frames, {1: "vehicle"})
    predictions = _read_predictions(files["predictions"], metadata.num_frames)
    counts = report.get("counts", {})
    if not isinstance(counts, dict):
        raise ValueError("Preparation counts must be a mapping")
    actual_counts = {"gt_output": len(gt), "predictions_output": len(predictions),
                     "timeline_frames": metadata.num_frames, "evaluated_frames": len(evaluated),
                     "excluded_frames": len(excluded)}
    for name, actual in actual_counts.items():
        if name in counts and counts[name] != actual:
            raise ValueError(f"Bundle count mismatch for {name}: report={counts[name]}, actual={actual}")
    data = build_metric_data(gt, predictions, sorted(evaluated))
    audit = {"sequence": asdict(metadata), "evaluated_frame_ids": sorted(evaluated),
             "excluded_frame_ids": sorted(excluded), "preparation_policy": policy,
             "gt_rows_read": len(gt), "prediction_rows_read": len(predictions),
             "gt_rows_evaluated": data["num_gt_dets"], "prediction_rows_evaluated": data["num_tracker_dets"],
             "num_gt_ids": data["num_gt_ids"], "num_tracker_ids": data["num_tracker_ids"],
             "preparation_counts": report.get("counts", {}),
             "timeline_semantics": "consecutive evaluated observations; original frame IDs retained in audit"}
    return data, audit, files
