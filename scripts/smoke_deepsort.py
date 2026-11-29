"""Chạy backend DeepSORT thật; không tính metrics và không xuất video/MOT.

Từ project root:
    .venv/Scripts/python.exe scripts/smoke_deepsort.py --synthetic
    .venv/Scripts/python.exe scripts/smoke_deepsort.py --config configs/deepsort.yaml

--synthetic chỉ kiểm tra tích hợp bằng ảnh/detection giả, không phải UA-DETRAC.
"""

import argparse
import csv
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from datasets import SequenceReader, load_sequence_config
from tracking import DeepSortAdapter, load_deepsort_config
from tracking.detection_cache import DETECTION_COLUMNS


def make_synthetic_sequence(root: Path) -> Path:
    """Tạo 6 ảnh có cùng patch chuyển động; frame 4 cố ý không có detection.

    Dùng thư mục tạm để không lẫn ảnh giả vào dataset thật. Đi qua cả YAML,
    CSV và giải mã ảnh, thay vì gọi adapter bằng một backend giả.
    """
    import cv2
    import numpy as np
    import yaml

    sequence_dir = root / "ảnh giả" / "synthetic_six_frames"
    frames_dir = sequence_dir / "img1"
    frames_dir.mkdir(parents=True)
    (sequence_dir / "seqinfo.ini").write_text(
        "[Sequence]\nname=synthetic_six_frames\nimDir=img1\nframeRate=25\n"
        "seqLength=6\nimWidth=192\nimHeight=128\nimExt=.jpg\n", encoding="utf-8"
    )
    patch = np.random.default_rng(331).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    rows = []
    for frame_id in range(1, 7):
        image = np.zeros((128, 192, 3), dtype=np.uint8)
        x1, y1 = 20 + 2 * frame_id, 32
        image[y1:y1 + 48, x1:x1 + 64] = patch
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise RuntimeError("Cannot encode synthetic frame")
        encoded.tofile(frames_dir / f"{frame_id:06d}.jpg")
        if frame_id != 4:
            rows.append([frame_id, 0, 0.95, x1, y1, x1 + 64, y1 + 48])

    csv_path = root / "detections.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(DETECTION_COLUMNS)
        writer.writerows(rows)

    config = yaml.safe_load((PROJECT_ROOT / "configs/deepsort.yaml").read_text(encoding="utf-8"))
    config["dataset"] = {
        "name": "SYNTHETIC_SMOKE_ONLY",
        "classes_file": str(PROJECT_ROOT / "configs/data/classes.yaml"),
        "sequence": {
            "directory": str(sequence_dir), "detections_file": str(csv_path),
        },
    }
    # Kịch bản có đáp án dưới đây được thiết kế cho baseline mặc định đã duyệt.
    config["tracking"]["parameters"].update(n_init=3, embedder_gpu=False, half=False)
    config["tracking"]["reid_weights"] = None
    path = root / "synthetic.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


def run(config_path: Path, synthetic: bool) -> dict:
    """Khởi tạo thật MobileNetV2 + DeepSORT và ghi nhận ID từng frame."""
    import torch

    sequence_config = load_sequence_config(config_path)
    tracker_config = load_deepsort_config(config_path)
    tracker = DeepSortAdapter(tracker_config)
    frames = []
    for frame_id, image, detections in SequenceReader(sequence_config):
        tracks = tracker.update(frame_id, image, detections)
        record = {
            "frame_id": frame_id, "num_detections": len(detections),
            "track_ids": [track.track_id for track in tracks],
        }
        frames.append(record)
        print(f"Frame {frame_id}: detections={len(detections)}, IDs={record['track_ids']}")

    if synthetic:
        # Đây là kiểm tra kỹ thuật trên dữ liệu nhân tạo, không phải đo chất lượng MOT.
        if any(frames[i]["track_ids"] for i in (0, 1, 3)):
            raise AssertionError("Tentative/unmatched tracks must not be exported")
        confirmed = [frames[i]["track_ids"] for i in (2, 4, 5)]
        if not (len(confirmed[0]) == 1 and confirmed[0] == confirmed[1] == confirmed[2]):
            raise AssertionError("Expected one stable ID before/after the missing detection")

    return {
        "status": "passed", "synthetic": synthetic,
        "scope": "integration_smoke_test_not_MOT_benchmark",
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in (
            "numpy", "scipy", "PyYAML", "opencv-python", "torch", "torchvision", "deep-sort-realtime"
        )},
        "cuda_available": torch.cuda.is_available(),
        "sequence": asdict(sequence_config.metadata),
        "class_names": sequence_config.class_names,
        "tracker_config": asdict(tracker_config),
        "frames": frames,
        "metrics": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="Use artificial data, not a benchmark")
    mode.add_argument("--config", type=Path, help="Run a real sequence from a filled YAML")
    parser.add_argument("--report", type=Path, help="Optional path for a JSON integration report")
    args = parser.parse_args()
    if args.synthetic:
        with tempfile.TemporaryDirectory(prefix="deepsort_smoke_") as temp:
            report = run(make_synthetic_sequence(Path(temp)), synthetic=True)
    else:
        report = run(args.config, synthetic=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PASS: real DeepSORT backend executed; no MOT metrics were calculated.")


if __name__ == "__main__":
    main()
