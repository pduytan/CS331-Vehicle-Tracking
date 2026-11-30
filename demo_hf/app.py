try:
    import spaces
except ImportError:  # Local / Colab fallback when `spaces` package is unavailable.

    class _LocalSpacesShim:
        @staticmethod
        def GPU(func=None, *, duration=None):
            if func is not None:
                return func

            def decorator(fn):
                return fn

            return decorator

    spaces = _LocalSpacesShim()

import inspect
import os
from pathlib import Path
import sys
import tempfile
import time

if sys.platform == "win32":
    # Avoid Windows Conda MKL vs pip PyTorch OpenMP DLL collision (OMP #15)
    # when OC-SORT lazily imports filterpy/scipy after torch CUDA init.
    import filterpy.stats  # noqa: F401

import gradio as gr
import torch

_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from pipeline import (
    DEFAULT_CONF,
    DEFAULT_FRAME_STRIDE,
    DEFAULT_IOU,
    DEFAULT_UCMC_CALIB_CHOICE,
    DEMO_DIR,
    MAX_DURATION_SEC,
    MAX_FRAMES,
    TRACKER_CHOICES,
    UCMC_CALIB_CHOICES,
    compute_gpu_duration,
    load_class_names,
    load_deepsort_embedder,
    load_default_deepsort_config,
    load_default_ocsort_config,
    load_default_ucmc_config,
    load_detector,
    load_ucmc_calibration_registry,
    normalize_tracker_key,
    probe_video,
    render_and_export,
    resolve_weights_path,
    run_gpu_inference,
    run_tracking_cpu,
)

# ---------------------------------------------------------------------------
# Module-Level Startup Model Loading (ZeroGPU Constraint #2)
# ---------------------------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = load_class_names()
BASE_OCSORT_CONFIG = load_default_ocsort_config()
BASE_DEEPSORT_CONFIG = load_default_deepsort_config()
BASE_UCMC_CONFIG = load_default_ucmc_config()
UCMC_REGISTRY = load_ucmc_calibration_registry()
WEIGHTS_PATH = resolve_weights_path()

DETECTOR_MODEL = load_detector(WEIGHTS_PATH, DEVICE)
DEEPSORT_EMBEDDER = load_deepsort_embedder(DEVICE)


# ---------------------------------------------------------------------------
# Dynamic ZeroGPU Duration & GPU-Only Inference Function (Constraints #3 & #4)
# ---------------------------------------------------------------------------


def get_duration(
    video_path: str | None,
    conf: float,
    iou: float,
    frame_stride: int,
    tracker_choice: str,
) -> int:
    """Estimate ZeroGPU quota dynamically from input video length & stride."""
    del conf, iou
    return compute_gpu_duration(
        video_path,
        tracker_choice=tracker_choice,
        frame_stride=frame_stride,
    )


@spaces.GPU(duration=get_duration)
def gpu_infer_video(
    video_path: str,
    conf: float,
    iou: float,
    frame_stride: int,
    tracker_choice: str,
) -> dict[str, object]:
    """Run batched YOLO26-L (+ DeepSORT MobileNetV2) inference inside ZeroGPU."""
    tracker_key = normalize_tracker_key(tracker_choice)
    return run_gpu_inference(
        video_path,
        DETECTOR_MODEL,
        DEEPSORT_EMBEDDER,
        CLASS_NAMES,
        DEVICE,
        conf=float(conf),
        iou=float(iou),
        frame_stride=int(frame_stride),
        tracker_key=tracker_key,
    )


# ---------------------------------------------------------------------------
# Gradio Request Handler (CPU Tracking, Rendering, H.264 Encoding, MOT Export)
# ---------------------------------------------------------------------------


def process_video(
    video_path: str | None,
    tracker_choice: str,
    conf: float,
    iou: float,
    frame_stride: int,
    show_trajectories: bool,
    show_track_id: bool,
    ucmc_cmc: bool = True,
    ucmc_calib: str = DEFAULT_UCMC_CALIB_CHOICE,
    progress=gr.Progress(),
):
    """End-to-end Gradio callback: GPU inference -> CPU tracking -> H.264 + MOT."""
    if not video_path:
        raise gr.Error("Vui lòng tải lên hoặc chọn một video mẫu trước khi chạy.")

    total_started_at = time.perf_counter()
    stride = max(1, int(frame_stride))

    progress(0.05, desc="Đang đọc metadata video...")
    probe = probe_video(video_path, frame_stride=stride)

    if probe.was_truncated:
        gr.Warning(
            f"Video dài {probe.total_frames} frames ({probe.duration_sec:.1f}s), "
            f"vượt giới hạn demo {int(MAX_DURATION_SEC)}s / {MAX_FRAMES} frames. "
            f"Hệ thống tự động cắt và xử lý {probe.effective_frames} frames đầu tiên "
            f"({probe.effective_duration_sec:.1f}s)."
        )

    progress(
        0.15,
        desc=f"Đang chạy YOLO26-L trên {DEVICE.upper()} ({probe.sampled_frames} frames)...",
    )
    infer_payload = gpu_infer_video(
        video_path,
        float(conf),
        float(iou),
        stride,
        tracker_choice,
    )

    tracker_key = normalize_tracker_key(tracker_choice)
    progress(0.58, desc=f"Đang chạy {tracker_choice} trên CPU...")
    tracks_per_step, _, tracking_meta = run_tracking_cpu(
        infer_payload,
        tracker_key,
        float(conf),
        BASE_OCSORT_CONFIG,
        BASE_DEEPSORT_CONFIG,
        video_path=video_path,
        base_ucmc_config=BASE_UCMC_CONFIG,
        ucmc_registry=UCMC_REGISTRY,
        use_cmc=bool(ucmc_cmc),
        calib_choice=str(ucmc_calib),
    )
    if tracking_meta.get("warning"):
        gr.Warning(str(tracking_meta["warning"]))

    progress(0.70, desc="Đang vẽ quỹ đạo và mã hóa video H.264...")

    def _on_render_progress(done: int, total: int) -> None:
        ratio = 0.70 + 0.28 * (done / max(1, total))
        progress(ratio, desc=f"Đang render & encode H.264 ({done}/{total} frames)...")

    out_video_path, stats_rows, out_mot_path = render_and_export(
        video_path,
        infer_payload,
        tracks_per_step,
        CLASS_NAMES,
        tracker_choice=tracker_choice,
        frame_stride=stride,
        show_trajectories=bool(show_trajectories),
        show_track_id=bool(show_track_id),
        total_started_at=total_started_at,
        tracking_meta=tracking_meta,
        progress_cb=_on_render_progress,
    )

    progress(1.0, desc="Hoàn tất!")
    return out_video_path, stats_rows, out_mot_path


# ---------------------------------------------------------------------------
# Gradio Interface
# ---------------------------------------------------------------------------


def _discover_examples(examples_dir: Path) -> list[list[str]]:
    if not examples_dir.is_dir():
        return []
    exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    files = sorted(
        p for p in examples_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    return [[str(p)] for p in files]


APP_THEME = gr.themes.Soft(
    font=[gr.themes.GoogleFont("Be Vietnam Pro"), "ui-sans-serif", "system-ui", "sans-serif"],
)

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');
:root, .gradio-container {
    --font: 'Be Vietnam Pro', ui-sans-serif, system-ui, -apple-system, sans-serif;
}
.gradio-container,
.gradio-container * {
    font-family: 'Be Vietnam Pro', ui-sans-serif, system-ui, -apple-system, sans-serif !important;
}
.gradio-container code,
.gradio-container pre,
.gradio-container code *,
.gradio-container pre * {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
}
.demo-header { margin-bottom: 0.5rem; }
.demo-note { font-size: 0.9rem; opacity: 0.85; }
"""


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    blocks_kwargs: dict[str, object] = {
        "title": "YOLO26-L Vehicle Detection & Tracking (ZeroGPU)",
    }
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["theme"] = APP_THEME
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = APP_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            """
            # YOLO26-L Vehicle Detection & Multi-Object Tracking
            **Detector:** YOLO26-L (`E10-yolo26l-full-masked-rfs`, `imgsz=960`, class-agnostic NMS)
            | **Trackers:** UCMCTrack (E10 Tuned · HOTA 79.02%), OC-SORT (Frozen Val-12) & DeepSORT (Frozen Val-12 · MobileNetV2)
            <br>**Màu theo lớp:** `car` (Xanh lá) · `bus` (Xanh dương) · `van` (Cam) · `others` (Tím)
            """,
            elem_classes=["demo-header"],
        )

        with gr.Row():
            with gr.Column(scale=1):
                video_input = gr.Video(
                    label="Video đầu vào (tối đa 30 giây / 750 frames)",
                    sources=["upload"],
                )
                gr.Markdown(
                    f"*Lưu ý: Video dài hơn **{int(MAX_DURATION_SEC)}s / {MAX_FRAMES} frames** "
                    "sẽ hiển thị cảnh báo và tự động cắt lấy đoạn đầu để tối ưu GPU quota.*",
                    elem_classes=["demo-note"],
                )

                tracker_input = gr.Dropdown(
                    choices=TRACKER_CHOICES,
                    value=TRACKER_CHOICES[0],
                    label="Thuật toán Tracking",
                )
                with gr.Group(visible=True) as ucmc_options_group:
                    ucmc_cmc_input = gr.Checkbox(
                        value=True,
                        label="Bật Camera Motion Compensation (UCMCTrack CMC)",
                    )
                    ucmc_calib_input = gr.Dropdown(
                        choices=UCMC_CALIB_CHOICES,
                        value=DEFAULT_UCMC_CALIB_CHOICE,
                        label="Camera Homography Calibration (UCMCTrack)",
                    )
                with gr.Row():
                    conf_input = gr.Slider(
                        minimum=0.05,
                        maximum=0.90,
                        value=DEFAULT_CONF,
                        step=0.05,
                        label="Confidence Threshold (conf)",
                    )
                    iou_input = gr.Slider(
                        minimum=0.10,
                        maximum=0.95,
                        value=DEFAULT_IOU,
                        step=0.05,
                        label="NMS IoU Threshold (iou)",
                    )
                gr.Markdown(
                    "*Mặc định `conf=0.40` khớp cấu hình E10 của UCMCTrack & DeepSORT Frozen Val-12 (OC-SORT frozen dùng `0.50`).*",
                    elem_classes=["demo-note"],
                )

                frame_stride_input = gr.Slider(
                    minimum=1,
                    maximum=5,
                    value=DEFAULT_FRAME_STRIDE,
                    step=1,
                    label="Frame Stride (bước nhảy frame)",
                )
                with gr.Row():
                    traj_input = gr.Checkbox(
                        value=True,
                        label="Vẽ quỹ đạo (Trajectories)",
                    )
                    track_id_input = gr.Checkbox(
                        value=True,
                        label="Hiển thị Track ID",
                    )

                run_btn = gr.Button("Chạy Phát hiện & Theo dõi", variant="primary")

            with gr.Column(scale=1):
                video_output = gr.Video(
                    label="Video kết quả (H.264 / yuv420p)",
                )
                stats_output = gr.Dataframe(
                    headers=["Chỉ số", "Giá trị"],
                    datatype=["str", "str"],
                    type="array",
                    interactive=False,
                    label="Thống kê Tracking & Phương tiện duy nhất",
                )
                mot_output = gr.File(
                    label="Tải kết quả Tracking định dạng MOT (.txt)",
                )

        examples = _discover_examples(DEMO_DIR / "examples")
        if examples:
            gr.Examples(
                examples=examples,
                inputs=[video_input],
                label="Video mẫu (examples/)",
                cache_examples=False,
            )
        else:
            gr.Markdown(
                "*Thư mục `examples/` hiện chưa có file `.mp4`. Thêm video mẫu vào `demo_hf/examples/` để hiển thị danh sách chọn nhanh.*"
            )

        tracker_input.change(
            fn=lambda c: gr.update(visible=(normalize_tracker_key(c) == "UCMCTrack")),
            inputs=[tracker_input],
            outputs=[ucmc_options_group],
        )

        run_btn.click(
            fn=process_video,
            inputs=[
                video_input,
                tracker_input,
                conf_input,
                iou_input,
                frame_stride_input,
                traj_input,
                track_id_input,
                ucmc_cmc_input,
                ucmc_calib_input,
            ],
            outputs=[video_output, stats_output, mot_output],
        )

    return demo


demo = build_demo()


def launch_demo(**overrides) -> tuple:
    """Launch Gradio with compatibility across Gradio 5 (Spaces) and Gradio 6."""
    launch_params = inspect.signature(demo.launch).parameters
    launch_kwargs: dict[str, object] = {}

    if "theme" in launch_params and "theme" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["theme"] = APP_THEME
    if "css" in launch_params and "css" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["css"] = APP_CSS

    temp_output_root = str(Path(tempfile.gettempdir()) / "yolo26_vehicle_demo")
    Path(temp_output_root).mkdir(parents=True, exist_ok=True)
    if "allowed_paths" in launch_params:
        launch_kwargs["allowed_paths"] = [temp_output_root]

    if os.getenv("GRADIO_SHARE", "").strip().lower() in ("1", "true", "yes"):
        launch_kwargs["share"] = True

    launch_kwargs.update(overrides)
    return demo.launch(**launch_kwargs)


if __name__ == "__main__":
    launch_demo()
