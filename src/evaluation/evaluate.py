"""Gọi metric chính thức của TrackEval; không tự cài lại công thức metric."""

import csv
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml

from data.utils import sha256
from .trackeval_adapter import load_metric_bundle

TRACK_EVAL_VERSION = "1.3.0"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _threshold(value, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or not 0 < value <= 1):
        raise ValueError(f"{name} must be a finite IoU threshold in (0, 1]")
    return float(value)


def make_clear_metric(clear_iou: float = 0.7, *, clear_empty_frame_reset: bool = False):
    """Build TrackEval CLEAR metric, optionally resetting prev_timestep_tracker_id on empty frames."""
    import trackeval

    cfg = {"THRESHOLD": clear_iou, "PRINT_CONFIG": False}
    if not clear_empty_frame_reset:
        return trackeval.metrics.CLEAR(cfg)

    class _EmptyFrameResetCLEAR(trackeval.metrics.CLEAR):
        """Matches CLEAR with UCMC_LOCAL_PATCHES empty-frame state reset for Protocol v2 parity."""

        @trackeval._timing.time
        def eval_sequence(self, data):
            res = {}
            for field in self.fields:
                res[field] = 0

            if data["num_tracker_dets"] == 0:
                res["CLR_FN"] = data["num_gt_dets"]
                res["ML"] = data["num_gt_ids"]
                res["MLR"] = 1.0
                return res
            if data["num_gt_dets"] == 0:
                res["CLR_FP"] = data["num_tracker_dets"]
                res["MLR"] = 1.0
                return res

            num_gt_ids = data["num_gt_ids"]
            gt_id_count = np.zeros(num_gt_ids)
            gt_matched_count = np.zeros(num_gt_ids)
            gt_frag_count = np.zeros(num_gt_ids)

            prev_tracker_id = np.nan * np.zeros(num_gt_ids)
            prev_timestep_tracker_id = np.nan * np.zeros(num_gt_ids)

            for t, (gt_ids_t, tracker_ids_t) in enumerate(zip(data["gt_ids"], data["tracker_ids"])):
                if len(gt_ids_t) == 0:
                    res["CLR_FP"] += len(tracker_ids_t)
                    prev_timestep_tracker_id[:] = np.nan
                    continue
                if len(tracker_ids_t) == 0:
                    res["CLR_FN"] += len(gt_ids_t)
                    gt_id_count[gt_ids_t] += 1
                    prev_timestep_tracker_id[:] = np.nan
                    continue

                similarity = data["similarity_scores"][t]
                score_mat = (tracker_ids_t[np.newaxis, :] == prev_timestep_tracker_id[gt_ids_t[:, np.newaxis]])
                score_mat = 1000 * score_mat + similarity
                score_mat[similarity < self.threshold - np.finfo("float").eps] = 0

                match_rows, match_cols = linear_sum_assignment(-score_mat)
                actually_matched_mask = score_mat[match_rows, match_cols] > 0 + np.finfo("float").eps
                match_rows = match_rows[actually_matched_mask]
                match_cols = match_cols[actually_matched_mask]

                matched_gt_ids = gt_ids_t[match_rows]
                matched_tracker_ids = tracker_ids_t[match_cols]

                prev_matched_tracker_ids = prev_tracker_id[matched_gt_ids]
                is_idsw = (np.logical_not(np.isnan(prev_matched_tracker_ids))) & (
                    np.not_equal(matched_tracker_ids, prev_matched_tracker_ids)
                )
                res["IDSW"] += np.sum(is_idsw)

                gt_id_count[gt_ids_t] += 1
                gt_matched_count[matched_gt_ids] += 1
                not_previously_tracked = np.isnan(prev_timestep_tracker_id)
                prev_tracker_id[matched_gt_ids] = matched_tracker_ids
                prev_timestep_tracker_id[:] = np.nan
                prev_timestep_tracker_id[matched_gt_ids] = matched_tracker_ids
                currently_tracked = np.logical_not(np.isnan(prev_timestep_tracker_id))
                gt_frag_count += np.logical_and(not_previously_tracked, currently_tracked)

                num_matches = len(matched_gt_ids)
                res["CLR_TP"] += num_matches
                res["CLR_FN"] += len(gt_ids_t) - num_matches
                res["CLR_FP"] += len(tracker_ids_t) - num_matches
                if num_matches > 0:
                    res["MOTP_sum"] += sum(similarity[match_rows, match_cols])

            tracked_ratio = gt_matched_count[gt_id_count > 0] / gt_id_count[gt_id_count > 0]
            res["MT"] = np.sum(np.greater(tracked_ratio, 0.8))
            res["PT"] = np.sum(np.greater_equal(tracked_ratio, 0.2)) - res["MT"]
            res["ML"] = num_gt_ids - res["MT"] - res["PT"]
            res["Frag"] = np.sum(np.subtract(gt_frag_count[gt_frag_count > 0], 1))
            res["MOTP"] = res["MOTP_sum"] / np.maximum(1.0, res["CLR_TP"])
            res["CLR_Frames"] = data["num_timesteps"]
            return self._compute_final_fields(res)

    return _EmptyFrameResetCLEAR(cfg)


def evaluate_data(
    data: dict,
    clear_iou: float = 0.7,
    identity_iou: float = 0.7,
    *,
    clear_empty_frame_reset: bool = False,
) -> dict:
    """Nhận dữ liệu adapter và trả toàn bộ kết quả engine, đơn vị tỷ lệ gốc.

    HOTA giữ dải alpha của thư viện; CLEAR/Identity được cấu hình riêng.
    Không áp dụng thêm confidence filtering, ignore filtering hoặc ghép box.
    """
    clear_iou = _threshold(clear_iou, "clear_iou")
    identity_iou = _threshold(identity_iou, "identity_iou")
    try:
        import trackeval
    except ImportError as error:
        raise ImportError("Install requirements-metrics.txt before running metrics") from error
    if version("trackeval") != TRACK_EVAL_VERSION:
        raise RuntimeError(f"Expected trackeval=={TRACK_EVAL_VERSION}; install requirements-metrics.txt")
    hota = trackeval.metrics.HOTA()
    clear = make_clear_metric(clear_iou, clear_empty_frame_reset=clear_empty_frame_reset)
    return {
        "HOTA": hota.eval_sequence(data),
        "CLEAR": clear.eval_sequence(data),
        "Identity": trackeval.metrics.Identity({"THRESHOLD": identity_iou, "PRINT_CONFIG": False}).eval_sequence(data),
        "hota_thresholds": hota.array_labels.copy(),
    }


def _json_value(value):
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def evaluate_bundle(config_path: str | Path, run_name: str,
                    *, project_root: str | Path | None = None) -> Path:
    """Một sequence/một lần chạy. Không lấy trung bình đơn giản giữa sequence.

    Mở rộng nhiều sequence sau này phải dùng combine_sequences của TrackEval.
    Không ghi lại bundle Bước 5 hoặc dùng đường dẫn nguồn của Colab cũ để đọc GT.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_name):
        raise ValueError("Invalid run_name")
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT

    def absolute(value):
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("A non-empty path is required")
        path = Path(value).expanduser()
        return (path if path.is_absolute() else root / path).resolve()

    config_path = absolute(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or any(not isinstance(config.get(key), dict)
                                         for key in ("input", "metrics", "output")):
        raise ValueError("Config must contain input, metrics and output mappings")
    bundle = absolute(config["input"].get("bundle_dir"))
    source_type = config["input"].get("detection_source")
    if source_type not in ("detector_predictions", "synthetic_fixture"):
        raise ValueError("Specify the detection_source explicitly; do not infer it from metrics")
    metrics_config = config["metrics"]
    clear_iou = _threshold(metrics_config.get("clear_iou_threshold"), "clear_iou_threshold")
    identity_iou = _threshold(metrics_config.get("identity_iou_threshold"), "identity_iou_threshold")
    clear_empty_frame_reset = metrics_config.get("clear_empty_frame_reset", False)
    if not isinstance(clear_empty_frame_reset, bool):
        raise ValueError("clear_empty_frame_reset must be a boolean")
    if metrics_config.get("hota_thresholds") != "standard":
        raise ValueError("hota_thresholds must be standard")
    data, audit, files = load_metric_bundle(bundle)
    output_root = absolute(config["output"].get("root_dir"))
    destination = output_root / run_name
    if destination == bundle or destination.is_relative_to(bundle) or bundle.is_relative_to(destination):
        raise ValueError("Metrics output and preparation bundle must be separate trees")
    if destination == config_path or config_path.is_relative_to(destination):
        raise ValueError("Metrics output must not contain its source config")
    if destination.exists():
        raise FileExistsError(f"Metrics run already exists: {destination}")
    results = evaluate_data(
        data, clear_iou, identity_iou, clear_empty_frame_reset=clear_empty_frame_reset
    )
    h, c, identity = results["HOTA"], results["CLEAR"], results["Identity"]
    rates = {
        "HOTA": float(np.mean(h["HOTA"])), "DetA": float(np.mean(h["DetA"])),
        "AssA": float(np.mean(h["AssA"])),
        f"IDF1@{identity_iou:g}": float(identity["IDF1"]),
        f"MOTA@{clear_iou:g}": float(c["MOTA"]), f"MOTP@{clear_iou:g}": float(c["MOTP"]),
    }
    counts = {"IDSW": int(c["IDSW"]), "FP": int(c["CLR_FP"]),
              "FN": int(c["CLR_FN"]), "Frag": int(c["Frag"]),
              "TP": int(c["CLR_TP"]), "evaluated_frames": data["num_timesteps"]}
    # CSV: tỷ lệ nhân 100, số đếm giữ nguyên. MOTA có thể âm, không clamp.
    csv_row = {"sequence": audit["sequence"]["name"], "detection_source": source_type,
               **{f"{key}_percent": value * 100 for key, value in rates.items()}, **counts}
    report = {
        "status": "evaluated", "scope": "project_MOT_protocol_not_official_UA_DETRAC_PR_benchmark",
        "detection_source": source_type,
        "not_a_detector_benchmark": source_type != "detector_predictions",
        "trackeval_version": version("trackeval"), "python": sys.version.split()[0],
        "packages": {package: version(package) for package in ("numpy", "scipy", "trackeval")},
        "metric_config": {"clear_iou_threshold": clear_iou, "identity_iou_threshold": identity_iou,
                          "clear_empty_frame_reset": clear_empty_frame_reset,
                          "hota_thresholds": _json_value(results["hota_thresholds"])},
        "units": {"metrics_json_rates": "fraction", "summary_csv_rates": "percent",
                  "error_fields": "integer counts", "MOTP": "mean matched-box IoU, higher is better"},
        "audit": audit,
        "bundle": str(bundle), "bundle_sha256": {name: sha256(path) for name, path in files.items()},
        "configuration_sha256": sha256(config_path),
        "warnings": (["No GT detections: some rate metrics are degenerate; raw engine values are retained."]
                     if data["num_gt_dets"] == 0 else []),
    }
    destination.mkdir(parents=True, exist_ok=False)
    report_path = destination / "evaluation_report.json"
    try:
        with (destination / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_row), lineterminator="\n")
            writer.writeheader()
            writer.writerow(csv_row)
        with (destination / "metrics.json").open("x", encoding="utf-8") as stream:
            json.dump({"summary_rates": rates, "counts": counts, "raw_trackeval": _json_value(results)},
                      stream, indent=2, allow_nan=False)
        with (destination / "hota_by_threshold.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["alpha", "HOTA", "DetA", "AssA", "TP", "FP", "FN"])
            for index, alpha in enumerate(results["hota_thresholds"]):
                writer.writerow([alpha, h["HOTA"][index], h["DetA"][index], h["AssA"][index],
                                 int(h["HOTA_TP"][index]), int(h["HOTA_FP"][index]), int(h["HOTA_FN"][index])])
        (destination / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        raise
    return destination
