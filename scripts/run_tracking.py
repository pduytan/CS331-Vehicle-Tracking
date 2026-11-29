"""Chạy một sequence: DeepSORT/OC-SORT -> prediction, CSV chi tiết và video.

    .venv/Scripts/python.exe scripts/run_tracking.py --synthetic --run-name demo_001
    .venv/Scripts/python.exe scripts/run_tracking.py --synthetic --tracker OC-SORT --run-name oc_demo_001
    .venv/Scripts/python.exe scripts/run_tracking.py --config configs/deepsort.yaml --run-name val_001
    .venv/Scripts/python.exe scripts/run_tracking.py --config configs/ocsort.yaml --run-name tune_001 --no-video

Không tính metrics, không đếm xe, không ghi đè một thư mục lần chạy đã tồn tại.
"""

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import time

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from datasets import SequenceReader, load_sequence_config
from tracking.factory import create_tracker, load_tracker_spec, tracker_runtime_info
from tracking.export_mot import TrackOutputWriter
from tracking.visualization import AnnotatedVideoWriter, draw_tracks, verify_video
from tracking.visualization import load_visualization_config
from data.ignore_regions import load_ignored_regions


def run_tracking(
    config_path: str | Path, run_name: str, *, synthetic: bool = False,
    no_video: bool = False, project_root: str | Path | None = None,
) -> Path:
    """Chạy đồng bộ và trả đường dẫn kết quả; mỗi lần gọi tạo một tracker mới.

    Báo cáo running/failed giúp phân biệt đầu ra dở dang với lần chạy thành công.
    Đầu ra lỗi được giữ để review; lần thử lại phải chọn tên run mới.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_name):
        raise ValueError("run_name must use 1..80 ASCII letters, digits, '_' or '-' and start with a letter/digit")
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    config_path = Path(config_path).expanduser()
    config_path = (config_path if config_path.is_absolute() else root / config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    spec = load_tracker_spec(config_path, project_root=root)
    sequence_config = load_sequence_config(config_path, project_root=root)
    reader = SequenceReader(sequence_config)  # Kiểm tra CSV trước khi tạo output.
    display_config = load_visualization_config(config, root)
    ignore_path = display_config.ignored_regions_file
    ignored_regions = (load_ignored_regions(ignore_path, sequence_config.metadata.name)
                       if ignore_path else [])
    output = config.get("output", {})
    output_root = output.get("root_dir") if isinstance(output, dict) else None
    if not isinstance(output_root, str) or not output_root.strip():
        raise ValueError("output.root_dir must be a non-empty path")
    output_root = Path(output_root).expanduser()
    output_root = (output_root if output_root.is_absolute() else root / output_root).resolve()
    run_dir = output_root / run_name
    # exist_ok=False là chốt chống ghi đè, kể cả khi hai tiến trình chạy cùng tên.
    run_dir.mkdir(parents=True, exist_ok=False)
    report_path = run_dir / "run_report.json"
    report = {
        "status": "running", "synthetic": synthetic, "no_video": bool(no_video),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "synthetic_output_integration_test" if synthetic else "single_sequence_tracking",
        "sequence": asdict(sequence_config.metadata),
        "class_names": sequence_config.class_names,
        "tracker_config": asdict(spec.config),
        "tracker": {"algorithm": spec.algorithm,
                    "implementation": config["tracking"]["implementation"],
                    "class_mode": config["tracking"]["class_mode"]},
        "output_policy": spec.output_policy,
        "prediction_format": {
            "columns": ["frame", "id", "left", "top", "width", "height", "score", "x", "y", "z"],
            "frame_id_start": 1, "coordinate_origin": 0,
            "coordinate_space": "original_image_pixels", "bbox_format": "ltwh",
            "unknown_score": -1, "world_coordinate_placeholders": [-1, -1, -1],
            "score_source": spec.score_source,
            "evaluation_note": "GT and prediction must be normalized consistently by a future evaluator",
        },
        "metrics": None,
        "visualization": {**asdict(display_config), "video_enabled": not no_video,
                          "ignore_regions_count": len(ignored_regions),
                          "ignore_regions_status": "loaded" if ignore_path else "not_configured",
                          "ignore_source_sha256": (hashlib.sha256(Path(ignore_path).read_bytes()).hexdigest()
                                                   if ignore_path else None),
                          "purpose": "display_only_no_tracking_or_evaluation_filter"},
    }
    if spec.algorithm == "OC-SORT":
        # Giữ định danh backend ngay cả khi khởi tạo lỗi trước runtime report.
        report["tracker"].update(upstream_commit=config["tracking"]["upstream_commit"],
                                 backend_module=config["tracking"]["backend_module"])

    def save_report():
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    save_report()
    try:
        # Lưu cấu hình thực tế của lần chạy, không sửa YAML nguồn.
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        for folder in ("predictions", "tracks", "videos"):
            (run_dir / folder).mkdir()
        name = sequence_config.metadata.name
        mot_path = run_dir / "predictions" / f"{name}.txt"
        detail_path = run_dir / "tracks" / f"{name}.csv"
        video_path = run_dir / "videos" / f"{name}.mp4"
        tracker = create_tracker(spec)
        # Chỉ đọc dependency của backend thực chạy; lỗi vẫn được lưu failed report.
        backend_info, packages = tracker_runtime_info(spec)
        report["tracker"].update(backend_info)
        report["packages"] = packages
        counts = {"frames": 0, "detections": 0, "track_rows": 0,
                  "frames_without_detections": 0, "frames_without_tracks": 0,
                  "track_rows_without_confidence": 0}
        unique_ids = set()
        metadata_sources = Counter()
        rows_with_class = 0
        frame_records = []
        video_ctx = (nullcontext(None) if no_video
                     else AnnotatedVideoWriter(video_path, sequence_config.metadata))
        t_loop0 = time.perf_counter()
        with TrackOutputWriter(mot_path, detail_path) as writer, video_ctx as video:
            for frame_id, frame, detections in reader:
                tracks = tracker.update(frame_id, frame, detections)
                writer.write_frame(frame_id, tracks)
                if video is not None:
                    video.write(draw_tracks(frame, tracks, frame_id,
                        class_names=sequence_config.class_names, ignored_regions=ignored_regions,
                        show_class=display_config.show_class,
                        show_confidence=display_config.show_confidence,
                        show_ignore_regions=display_config.show_ignore_regions))
                counts["frames"] += 1
                counts["detections"] += len(detections)
                counts["track_rows"] += len(tracks)
                counts["frames_without_detections"] += not detections
                counts["frames_without_tracks"] += not tracks
                counts["track_rows_without_confidence"] += sum(t.confidence is None for t in tracks)
                unique_ids.update(t.track_id for t in tracks)
                metadata_sources.update(t.metadata_source for t in tracks)
                rows_with_class += sum(t.class_id is not None for t in tracks)
                if synthetic:
                    frame_records.append({"frame_id": frame_id, "track_ids": [int(t.track_id) for t in tracks]})
        tracking_seconds = time.perf_counter() - t_loop0

        if no_video:
            video_check = {"status": "skipped", "reason": "no_video"}
        else:
            # VideoWriter phải đóng trước khi giải mã lại MP4 để kiểm chứng.
            video_check = verify_video(video_path, sequence_config.metadata)

        if synthetic:
            ids = [record["track_ids"] for record in frame_records]
            if spec.algorithm == "DeepSORT":
                if (len(ids) != 6 or any(ids[i] for i in (0, 1, 3))
                        or len(ids[2]) != 1 or ids[2] != ids[4] or ids[2] != ids[5]):
                    raise AssertionError("DeepSORT fixture must preserve one ID across frame 4")
            else:
                # Native OC-SORT xuất trong warm-up; sau gap hit_streak phải tích
                # lũy lại. Không ép tracker theo thời điểm xác nhận của DeepSORT.
                if (len(ids) != 6 or len(ids[0]) != 1 or ids[0] != ids[1]
                        or ids[0] != ids[2] or any(ids[i] for i in (3, 4, 5))):
                    raise AssertionError("OC-SORT fixture must retain native warm-up/gap output")
        report.update(
            status="passed", counts=dict(counts, unique_track_ids=len(unique_ids)),
            metadata_sources=dict(metadata_sources), track_rows_with_class=rows_with_class,
            video_validation=video_check,
            timing={
                "tracking_seconds": round(tracking_seconds, 6),
                "fps": round(counts["frames"] / max(tracking_seconds, 1e-6), 2),
                "video_written": not no_video,
            },
            files={"predictions": str(mot_path.relative_to(run_dir)),
                   "tracks": str(detail_path.relative_to(run_dir)),
                   "video": None if no_video else str(video_path.relative_to(run_dir))},
            python=sys.version.split()[0],
        )
        if synthetic:
            report["synthetic_fixture"] = {"seed": 331, "temporary_inputs_removed_after_run": True,
                                            "frame_results": frame_records}
        save_report()
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_report()
        raise
    return run_dir


def main():
    # Một số terminal Windows dùng cp1252: không để việc in đường dẫn tiếng Việt
    # làm CLI báo lỗi sau khi đã ghi video/report thành công.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--config", type=Path)
    parser.add_argument("--tracker", choices=("DeepSORT", "OC-SORT"),
                        help="Only with --synthetic; real runs select tracking.algorithm in YAML")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--no-video", action="store_true",
                        help="Skip rendering and verifying annotated MP4 video (faster tuning)")
    args = parser.parse_args()
    if args.tracker is not None and not args.synthetic:
        parser.error("--tracker is only for --synthetic; select the tracker in --config YAML")
    if args.synthetic:
        # Dùng lại fixture đã có để hai script kiểm tra cùng một tình huống.
        from scripts.smoke_deepsort import make_synthetic_sequence
        with tempfile.TemporaryDirectory(prefix="tracking_output_") as temp:
            path = make_synthetic_sequence(Path(temp))
            if args.tracker == "OC-SORT":
                from tracking.ocsort_adapter import OCSortConfig
                fixture = yaml.safe_load(path.read_text(encoding="utf-8"))
                oc_config = yaml.safe_load((PROJECT_ROOT / "configs/ocsort.yaml").read_text(encoding="utf-8-sig"))
                oc_config["dataset"] = fixture["dataset"]
                # Kịch bản có đáp án cố định, không dùng tham số người dùng đã tune.
                oc_config["tracking"]["parameters"] = asdict(OCSortConfig())
                path.write_text(yaml.safe_dump(oc_config, allow_unicode=True), encoding="utf-8")
            result = run_tracking(path, args.run_name, synthetic=True, no_video=args.no_video)
    else:
        result = run_tracking(args.config, args.run_name, no_video=args.no_video)
    print(f"Saved tracking outputs: {result}")
    print("No MOT metrics calculated.")


if __name__ == "__main__":
    main()
