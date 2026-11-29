"""Gọi metric chính thức của TrackEval; không tự cài lại công thức metric."""

import csv
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import re
import sys

import numpy as np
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


def evaluate_data(data: dict, clear_iou: float = 0.7, identity_iou: float = 0.7) -> dict:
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
    return {
        "HOTA": hota.eval_sequence(data),
        "CLEAR": trackeval.metrics.CLEAR({"THRESHOLD": clear_iou, "PRINT_CONFIG": False}).eval_sequence(data),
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
    results = evaluate_data(data, clear_iou, identity_iou)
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
