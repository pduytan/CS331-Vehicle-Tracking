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
    TRACKER_CHOICES,
    compute_compare_gpu_duration,
    compute_gpu_duration,
    default_conf_for_tracker,
    load_class_names,
    load_deepsort_embedder,
    load_default_deepsort_config,
    load_default_ocsort_config,
    load_default_ucmc_config,
    load_detector,
    load_ignored_regions_registry,
    load_ucmc_calibration_registry,
    normalize_tracker_key,
    probe_video,
    render_and_export,
    render_side_by_side_comparison,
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
IGNORED_REGIONS_REGISTRY = load_ignored_regions_registry()
WEIGHTS_PATH = resolve_weights_path()

DETECTOR_MODEL = load_detector(WEIGHTS_PATH, DEVICE)
DEEPSORT_EMBEDDER = load_deepsort_embedder(DEVICE)


# ---------------------------------------------------------------------------
# Dynamic ZeroGPU Duration & GPU-Only Inference Functions (Constraints #3 & #4)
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


def get_compare_duration(
    video_path: str | None,
    conf: float,
    iou: float,
    frame_stride: int,
    tracker_a: str,
    tracker_b: str,
) -> int:
    """Estimate ZeroGPU quota for one shared inference pass comparing two trackers."""
    del conf, iou
    return compute_compare_gpu_duration(
        video_path,
        tracker_a=tracker_a,
        tracker_b=tracker_b,
        frame_stride=frame_stride,
    )


@spaces.GPU(duration=get_compare_duration)
def gpu_infer_compare(
    video_path: str,
    conf: float,
    iou: float,
    frame_stride: int,
    tracker_a: str,
    tracker_b: str,
) -> dict[str, object]:
    """Run one shared YOLO26-L GPU pass for two trackers (embeds if either is DeepSORT)."""
    key_a = normalize_tracker_key(tracker_a)
    key_b = normalize_tracker_key(tracker_b)
    need_embeds = "DeepSORT" in (key_a, key_b)
    return run_gpu_inference(
        video_path,
        DETECTOR_MODEL,
        DEEPSORT_EMBEDDER,
        CLASS_NAMES,
        DEVICE,
        conf=float(conf),
        iou=float(iou),
        frame_stride=int(frame_stride),
        tracker_key=key_a,
        extract_embeds=need_embeds,
    )


# ---------------------------------------------------------------------------
# Gradio Request Handlers (CPU Tracking, Rendering, H.264, Analytics & Exports)
# ---------------------------------------------------------------------------


def process_video(
    video_path: str | None,
    tracker_choice: str = TRACKER_CHOICES[0],
    conf: float = DEFAULT_CONF,
    iou: float = DEFAULT_IOU,
    frame_stride: int = DEFAULT_FRAME_STRIDE,
    show_trajectories: bool = True,
    show_track_id: bool = True,
    show_conf: bool = False,
    ucmc_cmc: bool = True,
    show_ground_plane: bool = False,
    mask_ignored_regions: bool = True,
    progress=gr.Progress(),
):
    """End-to-end Gradio callback: GPU inference -> CPU tracking -> H.264 + MOT/CSV + plot."""
    if not video_path:
        raise gr.Error("Vui lòng tải lên hoặc chọn một video mẫu trước khi chạy.")

    total_started_at = time.perf_counter()
    stride = max(1, int(frame_stride))

    progress(0.05, desc="Đang đọc metadata video...")
    probe = probe_video(video_path, frame_stride=stride)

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
    progress(0.56, desc=f"Đang chạy {tracker_choice} trên CPU...")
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
        calib_choice=DEFAULT_UCMC_CALIB_CHOICE,
    )
    if tracking_meta.get("warning"):
        gr.Warning(str(tracking_meta["warning"]))

    progress(0.68, desc="Đang vẽ quỹ đạo, nhãn lớp ổn định và mã hóa H.264...")

    def _on_render_progress(done: int, total: int) -> None:
        ratio = 0.68 + 0.30 * (done / max(1, total))
        progress(ratio, desc=f"Đang render & encode H.264 ({done}/{total} frames)...")

    out_video_path, stats_rows, out_mot_path, out_csv_path, analytics_fig = render_and_export(
        video_path,
        infer_payload,
        tracks_per_step,
        CLASS_NAMES,
        tracker_choice=tracker_choice,
        frame_stride=stride,
        show_trajectories=bool(show_trajectories),
        show_track_id=bool(show_track_id),
        show_conf=bool(show_conf),
        conf=float(conf),
        show_ground_plane=bool(show_ground_plane) and tracker_key == "UCMCTrack",
        enable_line_counter=False,
        ignored_regions_registry=IGNORED_REGIONS_REGISTRY,
        mask_ignored_regions=bool(mask_ignored_regions),
        total_started_at=total_started_at,
        tracking_meta=tracking_meta,
        progress_cb=_on_render_progress,
    )

    progress(1.0, desc="Hoàn tất!")
    return out_video_path, analytics_fig, stats_rows, out_mot_path, out_csv_path


def compare_trackers(
    video_path: str | None,
    tracker_a: str = TRACKER_CHOICES[0],
    tracker_b: str = TRACKER_CHOICES[1],
    conf: float = DEFAULT_CONF,
    iou: float = DEFAULT_IOU,
    frame_stride: int = DEFAULT_FRAME_STRIDE,
    show_trajectories: bool = True,
    ucmc_cmc: bool = True,
    mask_ignored_regions: bool = True,
    progress=gr.Progress(),
):
    """Run one shared GPU inference pass and compare two trackers side-by-side."""
    if not video_path:
        raise gr.Error("Vui lòng tải lên hoặc chọn một video mẫu trước khi so sánh.")

    key_a = normalize_tracker_key(tracker_a)
    key_b = normalize_tracker_key(tracker_b)
    if key_a == key_b:
        raise gr.Error("Vui lòng chọn 2 thuật toán Tracking khác nhau để so sánh.")

    total_started_at = time.perf_counter()
    stride = max(1, int(frame_stride))

    progress(0.05, desc="Đang đọc metadata video...")
    probe = probe_video(video_path, frame_stride=stride)

    progress(
        0.15,
        desc=f"Đang chạy YOLO26-L dùng chung 1 lần trên {DEVICE.upper()} ({probe.sampled_frames} frames)...",
    )
    infer_payload = gpu_infer_compare(
        video_path,
        float(conf),
        float(iou),
        stride,
        tracker_a,
        tracker_b,
    )

    progress(0.52, desc=f"Đang chạy {key_a} trên CPU...")
    tracks_a, sec_a, meta_a = run_tracking_cpu(
        infer_payload,
        key_a,
        float(conf),
        BASE_OCSORT_CONFIG,
        BASE_DEEPSORT_CONFIG,
        video_path=video_path,
        base_ucmc_config=BASE_UCMC_CONFIG,
        ucmc_registry=UCMC_REGISTRY,
        use_cmc=bool(ucmc_cmc),
        calib_choice=DEFAULT_UCMC_CALIB_CHOICE,
    )

    progress(0.62, desc=f"Đang chạy {key_b} trên CPU...")
    tracks_b, sec_b, meta_b = run_tracking_cpu(
        infer_payload,
        key_b,
        float(conf),
        BASE_OCSORT_CONFIG,
        BASE_DEEPSORT_CONFIG,
        video_path=video_path,
        base_ucmc_config=BASE_UCMC_CONFIG,
        ucmc_registry=UCMC_REGISTRY,
        use_cmc=bool(ucmc_cmc),
        calib_choice=DEFAULT_UCMC_CALIB_CHOICE,
    )

    for meta in (meta_a, meta_b):
        if meta.get("warning"):
            gr.Warning(str(meta["warning"]))

    progress(0.70, desc="Đang ghép video so sánh side-by-side H.264...")

    def _on_cmp_progress(done: int, total: int) -> None:
        ratio = 0.70 + 0.28 * (done / max(1, total))
        progress(ratio, desc=f"Đang render video so sánh ({done}/{total} frames)...")

    out_video_path, cmp_rows, cmp_fig = render_side_by_side_comparison(
        video_path,
        infer_payload,
        tracks_a,
        tracks_b,
        CLASS_NAMES,
        tracker_choice_a=tracker_a,
        tracker_choice_b=tracker_b,
        tracking_meta_a=meta_a,
        tracking_meta_b=meta_b,
        tracking_sec_a=sec_a,
        tracking_sec_b=sec_b,
        frame_stride=stride,
        show_trajectories=bool(show_trajectories),
        conf=float(conf),
        ignored_regions_registry=IGNORED_REGIONS_REGISTRY,
        mask_ignored_regions=bool(mask_ignored_regions),
        total_started_at=total_started_at,
        progress_cb=_on_cmp_progress,
    )

    progress(1.0, desc="Hoàn tất so sánh!")
    return out_video_path, cmp_fig, cmp_rows


# ---------------------------------------------------------------------------
# Gradio Interface Helpers & Layout
# ---------------------------------------------------------------------------


def _discover_examples(examples_dir: Path) -> list[list[str]]:
    if not examples_dir.is_dir():
        return []
    exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    files = sorted(
        p for p in examples_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    return [[str(p)] for p in files]


def _private_event_kwargs(event_fn) -> dict[str, object]:
    """Hide internal UI-only callbacks from `/gradio_api/info` across Gradio 5 and 6."""
    params = inspect.signature(event_fn).parameters
    kwargs: dict[str, object] = {}
    if "api_visibility" in params:
        kwargs["api_visibility"] = "private"
    else:
        if "api_name" in params:
            kwargs["api_name"] = False
        if "show_api" in params:
            kwargs["show_api"] = False
    return kwargs


def _on_tracker_change(choice: str):
    is_ucmc = normalize_tracker_key(choice) == "UCMCTrack"
    return gr.update(visible=is_ucmc), gr.update(value=default_conf_for_tracker(choice))


def _on_compare_tracker_change(tracker_a: str, tracker_b: str):
    has_ucmc = "UCMCTrack" in (
        normalize_tracker_key(tracker_a),
        normalize_tracker_key(tracker_b),
    )
    return gr.update(visible=has_ucmc)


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
.demo-note { font-size: 0.88rem; opacity: 0.85; }
"""


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application with single-tracker and comparison tabs."""
    blocks_kwargs: dict[str, object] = {
        "title": "YOLO26-L Vehicle Detection & Tracking",
    }
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["theme"] = APP_THEME
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = APP_CSS

    examples = _discover_examples(DEMO_DIR / "examples")

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            """
            # YOLO26-L Vehicle Detection & Multi-Object Tracking
            **Detector:** YOLO26-L (`E10-yolo26l-full-masked-rfs`, `imgsz=960`, class-agnostic NMS)
            | **Test-40 Benchmark:** UCMCTrack (`79.02%` HOTA) · OC-SORT (`78.26%` HOTA · `125 FPS`) · DeepSORT (`77.94%` HOTA)
            <br>**Bảng màu theo lớp:** `car` (Xanh lá) · `bus` (Xanh dương sáng) · `van` (Cam) · `others` (Tím)
            """,
            elem_classes=["demo-header"],
        )

        with gr.Tabs():
            with gr.Tab("Phát hiện & Theo dõi (Single Tracker)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        video_input = gr.Video(
                            label="Video đầu vào",
                            sources=["upload"],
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
                            show_ground_plane_input = gr.Checkbox(
                                value=False,
                                label="Hiển thị mặt phẳng Ground-Plane (UCMCTrack)",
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
                            "*`conf` tự động đồng bộ theo cấu hình chuẩn khi đổi tracker (`0.40` cho UCMCTrack & DeepSORT; `0.50` cho OC-SORT Frozen Val-12). Nhãn lớp luôn được ổn định theo Track ID.*",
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
                            show_conf_input = gr.Checkbox(
                                value=False,
                                label="Hiển thị độ tin cậy (conf)",
                            )
                        mask_ignored_input = gr.Checkbox(
                            value=True,
                            label="Tô xám & lọc Ignored Regions (UA-DETRAC)",
                        )

                        run_btn = gr.Button("Chạy Phát hiện & Theo dõi", variant="primary")

                    with gr.Column(scale=1):
                        video_output = gr.Video(
                            label="Video kết quả (H.264 / yuv420p)",
                        )
                        analytics_plot = gr.Plot(
                            label="Biểu đồ lưu lượng & phân bố Track ID",
                        )
                        stats_output = gr.Dataframe(
                            headers=["Chỉ số", "Giá trị"],
                            datatype=["str", "str"],
                            type="array",
                            interactive=False,
                            label="Thống kê Tracking & Sức khỏe Track ID",
                        )
                        gr.Markdown(
                            "*Ghi chú: `Total Unique Track IDs` đếm số Track ID khác nhau xuất hiện trong video (có thể tăng khi phương tiện bị xe lớn che khuất rồi gán ID mới).*",
                            elem_classes=["demo-note"],
                        )
                        with gr.Row():
                            mot_output = gr.File(
                                label="Tải kết quả MOT (.txt)",
                            )
                            csv_output = gr.File(
                                label="Tải bảng chi tiết (.csv)",
                            )

                if examples:
                    gr.Examples(
                        examples=examples,
                        inputs=[video_input],
                        label="Video mẫu UA-DETRAC (examples/)",
                        cache_examples=False,
                    )
                else:
                    gr.Markdown(
                        "*Thư mục `examples/` hiện chưa có file `.mp4`. Thêm video mẫu vào `demo_hf/examples/` để hiển thị danh sách chọn nhanh.*"
                    )

            with gr.Tab("So sánh trực tiếp 2 Trackers (1 lần GPU)"):
                gr.Markdown(
                    "*Chạy **YOLO26-L đúng 1 lần** trên GPU rồi so sánh trực tiếp 2 thuật toán tracking song song trên cùng bộ detection.*",
                    elem_classes=["demo-note"],
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        cmp_video_input = gr.Video(
                            label="Video đầu vào so sánh",
                            sources=["upload"],
                        )
                        with gr.Row():
                            cmp_tracker_a = gr.Dropdown(
                                choices=TRACKER_CHOICES,
                                value=TRACKER_CHOICES[0],
                                label="Tracker A (Bên trái)",
                            )
                            cmp_tracker_b = gr.Dropdown(
                                choices=TRACKER_CHOICES,
                                value=TRACKER_CHOICES[1],
                                label="Tracker B (Bên phải)",
                            )

                        with gr.Group(visible=True) as cmp_ucmc_options_group:
                            cmp_ucmc_cmc_input = gr.Checkbox(
                                value=True,
                                label="Bật Camera Motion Compensation (UCMCTrack CMC)",
                            )

                        with gr.Row():
                            cmp_conf_input = gr.Slider(
                                minimum=0.05,
                                maximum=0.90,
                                value=DEFAULT_CONF,
                                step=0.05,
                                label="Confidence Threshold dùng chung (conf)",
                            )
                            cmp_iou_input = gr.Slider(
                                minimum=0.10,
                                maximum=0.95,
                                value=DEFAULT_IOU,
                                step=0.05,
                                label="NMS IoU Threshold (iou)",
                            )
                        with gr.Row():
                            cmp_stride_input = gr.Slider(
                                minimum=1,
                                maximum=5,
                                value=DEFAULT_FRAME_STRIDE,
                                step=1,
                                label="Frame Stride",
                            )
                            cmp_traj_input = gr.Checkbox(
                                value=True,
                                label="Vẽ quỹ đạo (Trajectories)",
                            )
                            cmp_mask_ignored_input = gr.Checkbox(
                                value=True,
                                label="Tô xám & lọc Ignored Regions (UA-DETRAC)",
                            )

                        cmp_btn = gr.Button("So sánh Side-by-Side", variant="primary")

                    with gr.Column(scale=1):
                        cmp_video_output = gr.Video(
                            label="Video so sánh Side-by-Side (H.264 / yuv420p)",
                        )
                        cmp_plot_output = gr.Plot(
                            label="Biểu đồ so sánh Active Tracks & Độ phân mảnh",
                        )
                        cmp_stats_output = gr.Dataframe(
                            headers=["Chỉ số", "Tracker A", "Tracker B", "Chênh lệch (A - B)"],
                            datatype=["str", "str", "str", "str"],
                            type="array",
                            interactive=False,
                            label="Bảng đối chiếu trực tiếp",
                        )

                if examples:
                    gr.Examples(
                        examples=examples,
                        inputs=[cmp_video_input],
                        label="Video mẫu để so sánh (examples/)",
                        cache_examples=False,
                    )

        tracker_input.change(
            fn=_on_tracker_change,
            inputs=[tracker_input],
            outputs=[ucmc_options_group, conf_input],
            **_private_event_kwargs(tracker_input.change),
        )

        for cmp_dd in (cmp_tracker_a, cmp_tracker_b):
            cmp_dd.change(
                fn=_on_compare_tracker_change,
                inputs=[cmp_tracker_a, cmp_tracker_b],
                outputs=[cmp_ucmc_options_group],
                **_private_event_kwargs(cmp_dd.change),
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
                show_conf_input,
                ucmc_cmc_input,
                show_ground_plane_input,
                mask_ignored_input,
            ],
            outputs=[video_output, analytics_plot, stats_output, mot_output, csv_output],
            api_name="process_video",
        )

        cmp_btn.click(
            fn=compare_trackers,
            inputs=[
                cmp_video_input,
                cmp_tracker_a,
                cmp_tracker_b,
                cmp_conf_input,
                cmp_iou_input,
                cmp_stride_input,
                cmp_traj_input,
                cmp_ucmc_cmc_input,
                cmp_mask_ignored_input,
            ],
            outputs=[cmp_video_output, cmp_plot_output, cmp_stats_output],
            api_name="compare_trackers",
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
