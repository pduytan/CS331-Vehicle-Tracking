"""ZeroGPU-safe inference, tracking, H.264 rendering, and MOT export pipeline.

Reuses the repository's existing YOLO26-L inference contract, tracker adapters
(UCMCTrack / OC-SORT / DeepSORT), class mapping, MOT formatter, and visualization
utilities without modifying any training or evaluation code.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import csv
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import torch
import torchvision
import cv2
import numpy as np
from ultralytics import YOLO
import yaml

# ---------------------------------------------------------------------------
# Repository & Config Discovery
# ---------------------------------------------------------------------------

DEMO_DIR = Path(__file__).resolve().parent


def resolve_repo_root() -> Path:
    """Resolve root containing ``src/tracking`` and ``configs/``."""
    candidates = (DEMO_DIR, DEMO_DIR.parent)
    for candidate in candidates:
        if (candidate / "src" / "tracking").is_dir() and (candidate / "configs").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate 'src/tracking' and 'configs/' relative to demo_hf/pipeline.py"
    )


REPO_ROOT = resolve_repo_root()
for _path_str in (str(DEMO_DIR), str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from tracking.deepsort_adapter import (  # noqa: E402
    DeepSortAdapter,
    DeepSortConfig,
    load_deepsort_config,
)
from tracking.export_mot import mot_row  # noqa: E402
from tracking.ocsort_adapter import (  # noqa: E402
    OCSortAdapter,
    OCSortConfig,
    load_ocsort_config,
)
from tracking.types import BoundingBox, Detection, Track  # noqa: E402
from ucmc_runner import (  # noqa: E402
    DEFAULT_UCMC_CALIB_CHOICE,
    UCMC_CALIB_CHOICES,
    load_default_ucmc_config,
    load_ucmc_calibration_registry,
    run_ucmc_tracking_cpu,
)

# ---------------------------------------------------------------------------
# Constants & Defaults (Matched to E10 Handoff Contract)
# ---------------------------------------------------------------------------

DEFAULT_HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "")
DEFAULT_HF_MODEL_FILENAME = os.getenv("HF_MODEL_FILENAME", "best.pt")

DEFAULT_IMGSZ = 960
DEFAULT_MAX_DET = 300
DEFAULT_MIN_BOX_WH = 2.0
DEFAULT_BATCH_SIZE = 16

DEFAULT_CONF = 0.40
DEFAULT_IOU = 0.70
DEFAULT_FRAME_STRIDE = 1

MAX_DURATION_SEC = 30.0
MAX_FRAMES = 750

MIN_GPU_DURATION_SEC = 15
MAX_GPU_DURATION_SEC = 120

CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (0, 255, 0),      # car: green
    1: (255, 0, 0),      # bus: blue
    2: (0, 165, 255),    # van: orange
    3: (240, 32, 160),   # others: purple
}
DEFAULT_CLASS_COLOR_BGR = (240, 32, 160)

TRACKER_CHOICES = [
    "UCMCTrack (E10 Tuned · HOTA 79.02%)",
    "OC-SORT (Frozen Val-12)",
    "DeepSORT (Frozen Val-12 · MobileNetV2)",
]
TRACKER_LABEL_TO_KEY = {
    "UCMCTrack (E10 Tuned · HOTA 79.02%)": "UCMCTrack",
    "UCMCTrack": "UCMCTrack",
    "OC-SORT (Frozen Val-12)": "OC-SORT",
    "DeepSORT (Frozen Val-12 · MobileNetV2)": "DeepSORT",
    "DeepSORT (MobileNetV2)": "DeepSORT",
    "OC-SORT": "OC-SORT",
    "DeepSORT": "DeepSORT",
}

# Serialize GPU calls in single-process local runs and OC-SORT execution because
# the pinned upstream KalmanBoxTracker uses a class-level ID counter.
_GPU_INFER_LOCK = threading.Lock()
_OCSORT_LOCK = threading.Lock()


@dataclass(frozen=True)
class VideoProbeInfo:
    """Lightweight video header probe used for GPU quota and truncation checks."""

    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    effective_frames: int
    effective_duration_sec: float
    sampled_frames: int
    was_truncated: bool


# ---------------------------------------------------------------------------
# Config & Weight Loaders
# ---------------------------------------------------------------------------


def normalize_tracker_key(tracker_choice: str) -> str:
    """Map UI tracker label to canonical tracker key."""
    key = TRACKER_LABEL_TO_KEY.get(tracker_choice)
    if key is None:
        raise ValueError(f"Unsupported tracker selection: {tracker_choice!r}")
    return key


def load_class_names(repo_root: Path = REPO_ROOT) -> dict[int, str]:
    """Load canonical class mapping from ``configs/data/classes.yaml``."""
    classes_path = repo_root / "configs" / "data" / "classes.yaml"
    doc = yaml.safe_load(classes_path.read_text(encoding="utf-8-sig"))
    raw = doc["classes"]
    return {int(k): str(v) for k, v in raw.items()}


def load_default_ocsort_config(repo_root: Path = REPO_ROOT) -> OCSortConfig:
    """Load Val-12 frozen OC-SORT parameters from repository config."""
    frozen_path = repo_root / "configs" / "frozen" / "ocsort" / "ocsort_frozen_for_test.yaml"
    if frozen_path.is_file():
        return load_ocsort_config(frozen_path, project_root=repo_root)
    return load_ocsort_config(repo_root / "configs" / "ocsort.yaml", project_root=repo_root)


def load_default_deepsort_config(repo_root: Path = REPO_ROOT) -> DeepSortConfig:
    """Load Val-12 frozen DeepSORT parameters from repository config."""
    frozen_path = (
        repo_root / "configs" / "frozen" / "deepsort" / "deepsort_frozen_for_test.yaml"
    )
    if frozen_path.is_file():
        return load_deepsort_config(frozen_path, project_root=repo_root)
    return load_deepsort_config(repo_root / "configs" / "deepsort.yaml", project_root=repo_root)


def resolve_weights_path() -> Path:
    """Locate ``best.pt`` locally or download it from Hugging Face Hub.

    Priority:
    1. ``MODEL_WEIGHTS_PATH`` environment variable.
    2. Local file ``demo_hf/weights/best.pt`` (or ``demo_hf/best.pt``).
    3. ``huggingface_hub.hf_hub_download`` using ``HF_MODEL_REPO`` /
       ``DEFAULT_HF_MODEL_REPO``.
    """
    env_weights = os.getenv("MODEL_WEIGHTS_PATH", "").strip()
    if env_weights:
        path = Path(os.path.abspath(os.path.expanduser(env_weights)))
        if not path.is_file():
            raise FileNotFoundError(f"MODEL_WEIGHTS_PATH does not exist: {path}")
        return path

    local_candidates = (
        DEMO_DIR / "weights" / DEFAULT_HF_MODEL_FILENAME,
        DEMO_DIR / DEFAULT_HF_MODEL_FILENAME,
        REPO_ROOT / "weights" / DEFAULT_HF_MODEL_FILENAME,
    )
    for candidate in local_candidates:
        if candidate.is_file():
            return Path(os.path.abspath(candidate))

    repo_id = (os.getenv("HF_MODEL_REPO") or DEFAULT_HF_MODEL_REPO).strip()
    filename = (os.getenv("HF_MODEL_FILENAME") or DEFAULT_HF_MODEL_FILENAME).strip() or "best.pt"
    if not repo_id:
        raise FileNotFoundError(
            "YOLO26-L weights not found locally and HF_MODEL_REPO is not set. "
            "Set HF_MODEL_REPO='<user>/<repo>' (or MODEL_WEIGHTS_PATH) or place "
            f"{filename!r} under demo_hf/weights/."
        )

    from huggingface_hub import hf_hub_download

    token = os.getenv("HF_TOKEN", "").strip() or None
    downloaded = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
    return Path(os.path.abspath(downloaded))


# ---------------------------------------------------------------------------
# Startup PyTorch Model Loaders (No CUDA kernels executed at startup)
# ---------------------------------------------------------------------------


def resolve_predict_precision_kwargs(device: str) -> dict[str, object]:
    """Match ``notebooks/01_detector_yolo26.ipynb`` FP16 precision helper."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


def load_detector(weights_path: str | Path, device: str) -> YOLO:
    """Load YOLO26-L at module startup and place weights on target device."""
    model = YOLO(str(weights_path), task="detect")
    model.to(device)
    if hasattr(model, "model") and model.model is not None:
        model.model.eval()
    return model


def load_deepsort_embedder(device: str):
    """Load MobileNetV2 embedder safely at startup for ZeroGPU.

    ``MobileNetv2_Embedder.__init__`` executes a warmup forward pass; passing
    ``gpu=False`` keeps that warmup strictly on CPU so no CUDA kernels run at
    module import time. Weights are then moved to ``device`` via ``.to(device)``.
    """
    from deep_sort_realtime.embedder.embedder_pytorch import MobileNetv2_Embedder

    embedder = MobileNetv2_Embedder(
        half=False,
        max_batch_size=16,
        bgr=True,
        gpu=False,
    )
    if str(device).startswith("cuda") and torch.cuda.is_available():
        embedder.model.to(device)
        embedder.gpu = True
    embedder.model.eval()
    return embedder


# ---------------------------------------------------------------------------
# Video Probing & Dynamic GPU Quota Estimation
# ---------------------------------------------------------------------------


def probe_video(
    video_path: str | Path,
    frame_stride: int = 1,
    max_duration_sec: float = MAX_DURATION_SEC,
    max_frames: int = MAX_FRAMES,
) -> VideoProbeInfo:
    """Inspect video metadata and compute effective bounds after cap & stride."""
    stride = max(1, int(frame_stride))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    try:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 25.0

        total_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if total_frames <= 0:
            counted = 0
            while cap.grab():
                counted += 1
            total_frames = counted

        if width <= 0 or height <= 0 or total_frames <= 0:
            raise ValueError("Uploaded video contains no readable frames.")

        max_by_duration = max(1, int(math.floor(max_duration_sec * fps)))
        cap_limit = min(int(max_frames), max_by_duration)
        effective_frames = min(total_frames, cap_limit)
        was_truncated = total_frames > cap_limit
        sampled_frames = (effective_frames + stride - 1) // stride

        return VideoProbeInfo(
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_sec=total_frames / fps,
            effective_frames=effective_frames,
            effective_duration_sec=effective_frames / fps,
            sampled_frames=sampled_frames,
            was_truncated=was_truncated,
        )
    finally:
        cap.release()


def compute_gpu_duration(
    video_path: str | Path | None,
    tracker_choice: str = TRACKER_CHOICES[0],
    frame_stride: int = DEFAULT_FRAME_STRIDE,
    max_frames: int = MAX_FRAMES,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> int:
    """Dynamically estimate ZeroGPU allocation seconds in [15, 120]."""
    if not video_path:
        return MIN_GPU_DURATION_SEC
    try:
        info = probe_video(
            video_path,
            frame_stride=frame_stride,
            max_duration_sec=max_duration_sec,
            max_frames=max_frames,
        )
        tracker_key = normalize_tracker_key(tracker_choice)
        per_frame = 0.14 if tracker_key == "DeepSORT" else 0.08
        estimated = int(math.ceil(15.0 + info.sampled_frames * per_frame))
        return max(MIN_GPU_DURATION_SEC, min(MAX_GPU_DURATION_SEC, estimated))
    except Exception:
        return 60


# ---------------------------------------------------------------------------
# GPU-Only Inference Stage (Returns Pure Python/NumPy Only)
# ---------------------------------------------------------------------------


def _extract_frame_embeds(
    embedder,
    frame_bgr: np.ndarray,
    raw_boxes: list[tuple[float, float, float, float, float, int]],
) -> np.ndarray:
    """Extract MobileNetV2 appearance embeddings for one frame on GPU."""
    if not raw_boxes:
        return np.zeros((0, 1280), dtype=np.float32)

    img_h, img_w = frame_bgr.shape[:2]
    crops: list[np.ndarray] = []
    for x1, y1, x2, y2, _, _ in raw_boxes:
        left = max(0, int(x1))
        top = max(0, int(y1))
        right = min(img_w, left + max(1, int(x2 - x1)))
        bottom = min(img_h, top + max(1, int(y2 - y1)))
        if right <= left:
            right = min(img_w, left + 1)
            left = max(0, right - 1)
        if bottom <= top:
            bottom = min(img_h, top + 1)
            top = max(0, bottom - 1)
        crops.append(frame_bgr[top:bottom, left:right])

    feats = embedder.predict(crops)
    arr = np.asarray(feats, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    return np.ascontiguousarray(arr)


def _postprocess_yolo_result(
    res,
    iou_thresh: float,
    class_names: dict[int, str],
    min_box_wh: float = DEFAULT_MIN_BOX_WH,
) -> list[tuple[float, float, float, float, float, int]]:
    """Apply E10 handoff post-processing (class-agnostic NMS + box clamping)."""
    if res.boxes is None or len(res.boxes) == 0:
        return []

    orig_h, orig_w = res.orig_shape
    boxes_t = res.boxes.xyxy.detach().cpu().float()
    confs_t = res.boxes.conf.detach().cpu().float()
    cls_t = res.boxes.cls.detach().cpu().int()

    if len(boxes_t) > 1:
        keep = torchvision.ops.nms(boxes_t, confs_t, float(iou_thresh))
        boxes_t = boxes_t[keep]
        confs_t = confs_t[keep]
        cls_t = cls_t[keep]

    filtered: list[tuple[float, float, float, float, float, int]] = []
    for (x1, y1, x2, y2), conf, cls_id in zip(
        boxes_t.numpy(), confs_t.numpy(), cls_t.numpy()
    ):
        cls_int = int(cls_id)
        if cls_int not in class_names:
            continue
        cx1 = max(0.0, min(float(x1), float(orig_w)))
        cy1 = max(0.0, min(float(y1), float(orig_h)))
        cx2 = max(0.0, min(float(x2), float(orig_w)))
        cy2 = max(0.0, min(float(y2), float(orig_h)))
        if (cx2 - cx1) < min_box_wh or (cy2 - cy1) < min_box_wh:
            continue
        conf_val = max(0.0, min(1.0, float(conf)))
        filtered.append((cx1, cy1, cx2, cy2, conf_val, cls_int))
    return filtered


def run_gpu_inference(
    video_path: str | Path,
    detector: YOLO,
    embedder,
    class_names: dict[int, str],
    device: str,
    *,
    conf: float = DEFAULT_CONF,
    iou: float = DEFAULT_IOU,
    frame_stride: int = DEFAULT_FRAME_STRIDE,
    tracker_key: str = "OC-SORT",
    max_frames: int = MAX_FRAMES,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Run batched YOLO26-L (+ optional MobileNetV2) inference on GPU.

    Returns strictly plain Python / CPU NumPy structures (never CUDA tensors).
    """
    info = probe_video(
        video_path,
        frame_stride=frame_stride,
        max_duration_sec=MAX_DURATION_SEC,
        max_frames=max_frames,
    )
    stride = max(1, int(frame_stride))
    precision_kwargs = resolve_predict_precision_kwargs(device)

    orig_frame_ids: list[int] = []
    detections_per_frame: list[list[tuple[float, float, float, float, float, int]]] = []
    embeds_per_frame: list[np.ndarray] | None = [] if tracker_key == "DeepSORT" else None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    t_gpu0 = time.perf_counter()
    try:
        batch_frames: list[np.ndarray] = []
        batch_frame_ids: list[int] = []

        def flush_batch() -> None:
            if not batch_frames:
                return
            results = detector.predict(
                batch_frames,
                imgsz=DEFAULT_IMGSZ,
                conf=float(conf),
                iou=float(iou),
                nms=True,
                max_det=DEFAULT_MAX_DET,
                device=device,
                **precision_kwargs,
                verbose=False,
            )
            for fid, frame_bgr, res in zip(batch_frame_ids, batch_frames, results):
                raw_boxes = _postprocess_yolo_result(res, iou, class_names)
                orig_frame_ids.append(fid)
                detections_per_frame.append(raw_boxes)
                if embeds_per_frame is not None:
                    embeds_per_frame.append(
                        _extract_frame_embeds(embedder, frame_bgr, raw_boxes)
                    )
            batch_frames.clear()
            batch_frame_ids.clear()

        with _GPU_INFER_LOCK, torch.inference_mode():
            for idx in range(info.effective_frames):
                if idx % stride == 0:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break
                    batch_frames.append(frame_bgr)
                    batch_frame_ids.append(idx + 1)
                    if len(batch_frames) >= batch_size:
                        flush_batch()
                else:
                    if not cap.grab():
                        break
            flush_batch()
    finally:
        cap.release()

    gpu_seconds = time.perf_counter() - t_gpu0
    return {
        "orig_frame_ids": orig_frame_ids,
        "detections_per_frame": detections_per_frame,
        "embeds_per_frame": embeds_per_frame,
        "gpu_seconds": float(gpu_seconds),
        "width": int(info.width),
        "height": int(info.height),
        "fps": float(info.fps),
        "total_frames": int(info.total_frames),
        "effective_frames": int(info.effective_frames),
        "frame_stride": int(stride),
        "num_sampled_frames": len(orig_frame_ids),
        "was_truncated": bool(info.was_truncated),
    }


# ---------------------------------------------------------------------------
# CPU-Only Per-Request Tracking Stage (Isolated State)
# ---------------------------------------------------------------------------


def _no_embedder_backend_factory(**kwargs):
    """Instantiate DeepSORT tracker without loading a duplicate embedder."""
    from deep_sort_realtime.deepsort_tracker import DeepSort

    return DeepSort(
        max_age=kwargs["max_age"],
        n_init=kwargs["n_init"],
        nms_max_overlap=kwargs["nms_max_overlap"],
        max_cosine_distance=kwargs["max_cosine_distance"],
        nn_budget=kwargs["nn_budget"],
        max_iou_distance=kwargs["max_iou_distance"],
        embedder=None,
    )


def _to_detections(
    step_id: int,
    raw_boxes: list[tuple[float, float, float, float, float, int]],
) -> list[Detection]:
    return [
        Detection(
            frame_id=step_id,
            bbox=BoundingBox(x1, y1, x2, y2),
            confidence=conf,
            class_id=cls_id,
        )
        for x1, y1, x2, y2, conf, cls_id in raw_boxes
    ]


def run_tracking_cpu(
    infer_payload: dict[str, object],
    tracker_key: str,
    conf: float,
    base_ocsort_config: OCSortConfig,
    base_deepsort_config: DeepSortConfig,
    *,
    video_path: str | Path | None = None,
    base_ucmc_config: dict[str, object] | None = None,
    ucmc_registry: dict | None = None,
    use_cmc: bool = True,
    calib_choice: str = DEFAULT_UCMC_CALIB_CHOICE,
) -> tuple[list[list[Track]], float, dict[str, object]]:
    """Run fresh, request-isolated tracker state over inferred detections on CPU."""
    detections_per_frame: list[list[tuple[float, float, float, float, float, int]]] = (
        infer_payload["detections_per_frame"]  # type: ignore[assignment]
    )
    embeds_per_frame: list[np.ndarray] | None = infer_payload["embeds_per_frame"]  # type: ignore[assignment]
    width = int(infer_payload["width"])  # type: ignore[arg-type]
    height = int(infer_payload["height"])  # type: ignore[arg-type]

    if tracker_key == "UCMCTrack":
        return run_ucmc_tracking_cpu(
            video_path,
            infer_payload,
            float(conf),
            base_ucmc_config,
            use_cmc=use_cmc,
            calib_choice=calib_choice,
            registry=ucmc_registry,
        )

    tracks_per_step: list[list[Track]] = []
    t0 = time.perf_counter()

    if tracker_key == "OC-SORT":
        # OC-SORT uses strict `score > det_thresh`; offset by 1e-6 so exact conf passes.
        oc_params = asdict(base_ocsort_config)
        oc_params["det_thresh"] = max(0.0, float(conf) - 1e-6)
        oc_cfg = OCSortConfig(**oc_params)
        dummy_shape_frame = np.empty((height, width, 3), dtype=np.uint8)

        with _OCSORT_LOCK:
            tracker = OCSortAdapter(oc_cfg)
            for step_id, raw_boxes in enumerate(detections_per_frame, start=1):
                dets = _to_detections(step_id, raw_boxes)
                tracks_per_step.append(tracker.update(step_id, dummy_shape_frame, dets))
    elif tracker_key == "DeepSORT":
        if embeds_per_frame is None:
            raise ValueError("DeepSORT tracking requires embeddings from GPU inference.")
        ds_params = asdict(base_deepsort_config)
        ds_params["min_confidence"] = 0.0
        ds_params["embedder_gpu"] = False
        ds_params["half"] = False
        ds_cfg = DeepSortConfig(**ds_params)

        tracker = DeepSortAdapter(ds_cfg, backend_factory=_no_embedder_backend_factory)
        for step_id, (raw_boxes, emb_arr) in enumerate(
            zip(detections_per_frame, embeds_per_frame), start=1
        ):
            dets = _to_detections(step_id, raw_boxes)
            frame_embeds = [emb_arr[i] for i in range(len(dets))]
            tracks_per_step.append(tracker.update(step_id, None, dets, embeds=frame_embeds))
    else:
        raise ValueError(f"Unsupported tracker: {tracker_key!r}")

    tracking_seconds = time.perf_counter() - t0
    return tracks_per_step, tracking_seconds, {}


# ---------------------------------------------------------------------------
# CPU-Only Visualization, H.264 Re-Encoding, MOT Export & Statistics
# ---------------------------------------------------------------------------


def _find_ffmpeg_executable() -> str:
    """Resolve system ``ffmpeg`` (Linux/Space) or bundled ``imageio-ffmpeg`` binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg not found. Install system ffmpeg or `imageio-ffmpeg`."
        ) from exc


def _compute_dominant_classes(
    tracks_per_step: list[list[Track]],
) -> tuple[set[int], dict[int, int]]:
    """Collect all track IDs and resolve each track's majority observed class."""
    track_cls_votes: dict[int, Counter[int]] = defaultdict(Counter)
    all_track_ids: set[int] = set()
    for tracks in tracks_per_step:
        for trk in tracks:
            all_track_ids.add(trk.track_id)
            if trk.class_id is not None:
                track_cls_votes[trk.track_id][trk.class_id] += 1

    dominant: dict[int, int] = {}
    for tid, votes in track_cls_votes.items():
        dominant[tid] = min(votes.items(), key=lambda item: (-item[1], item[0]))[0]
    return all_track_ids, dominant


def _resolve_track_class_id(
    track: Track,
    dominant_class_by_tid: dict[int, int],
) -> int | None:
    if track.class_id is not None:
        return track.class_id
    return dominant_class_by_tid.get(track.track_id)


def _class_color_bgr(class_id: int | None) -> tuple[int, int, int]:
    if class_id is None:
        return DEFAULT_CLASS_COLOR_BGR
    return CLASS_COLORS_BGR.get(class_id, DEFAULT_CLASS_COLOR_BGR)


def _draw_tracks_class_style(
    canvas: np.ndarray,
    tracks: list[Track],
    frame_id: int,
    effective_frames: int,
    tracker_label: str,
    class_names: dict[int, str],
    dominant_class_by_tid: dict[int, int],
    *,
    show_track_id: bool,
) -> np.ndarray:
    """Render fixed class-color bboxes and compact labels matching Cell 55 style."""
    height, width = canvas.shape[:2]
    for track in tracks:
        box = track.bbox
        x1 = max(0, min(width - 1, round(box.x1)))
        y1 = max(0, min(height - 1, round(box.y1)))
        x2 = max(0, min(width - 1, round(box.x2)))
        y2 = max(0, min(height - 1, round(box.y2)))
        if x2 <= x1 or y2 <= y1:
            continue

        cls_id = _resolve_track_class_id(track, dominant_class_by_tid)
        color = _class_color_bgr(cls_id)
        cls_name = class_names.get(cls_id, "others") if cls_id is not None else "vehicle"
        label = f"{cls_name} ID:{track.track_id}" if show_track_id else cls_name

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tx = max(0, min(max(0, width - tw - 2), x1))
        ty = y1 - 6 if y1 - 6 >= th + 2 else min(height - 4, y2 + th + 6)
        cv2.putText(
            canvas,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    hud = f"{tracker_label} | Frame {frame_id}/{effective_frames} | Tracks {len(tracks)}"
    cv2.putText(canvas, hud, (13, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def _draw_trajectories(
    canvas: np.ndarray,
    tracks: list[Track],
    track_history: dict[int, deque[tuple[int, int]]],
    dominant_class_by_tid: dict[int, int],
) -> None:
    """Append bottom-center points for active tracks and render class-colored trails."""
    height, width = canvas.shape[:2]
    for track in tracks:
        cx = max(0, min(width - 1, round((track.bbox.x1 + track.bbox.x2) * 0.5)))
        cy = max(0, min(height - 1, round(track.bbox.y2)))
        history = track_history[track.track_id]
        history.append((cx, cy))
        if len(history) >= 2:
            cls_id = _resolve_track_class_id(track, dominant_class_by_tid)
            pts = np.asarray(history, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                canvas,
                [pts],
                isClosed=False,
                color=_class_color_bgr(cls_id),
                thickness=2,
                lineType=cv2.LINE_AA,
            )


def _compute_stats_rows(
    *,
    tracker_choice: str,
    orig_frame_ids: list[int],
    tracks_per_step: list[list[Track]],
    class_names: dict[int, str],
    total_frames: int,
    effective_frames: int,
    was_truncated: bool,
    frame_stride: int,
    orig_fps: float,
    output_fps: float,
    gpu_seconds: float,
    total_seconds: float,
    tracking_meta: dict[str, object] | None = None,
) -> list[list[str]]:
    """Build summary statistics rows for ``gr.Dataframe``."""
    num_sampled = len(orig_frame_ids)
    gpu_fps = num_sampled / max(gpu_seconds, 1e-6)
    overall_fps = num_sampled / max(total_seconds, 1e-6)

    all_track_ids, dominant = _compute_dominant_classes(tracks_per_step)
    per_class_unique: Counter[int] = Counter(dominant.values())
    unknown_count = len(all_track_ids) - len(dominant)

    trunc_note = (
        f" (truncated from {total_frames} frames to {effective_frames})"
        if was_truncated
        else ""
    )
    stride_note = f", stride={frame_stride}" if frame_stride > 1 else ""
    fps_text = (
        f"{output_fps:.2f} FPS (orig {orig_fps:.2f} / stride {frame_stride})"
        if frame_stride > 1
        else f"{output_fps:.2f} FPS"
    )

    rows = [
        ["Tracker", tracker_choice],
    ]
    if tracking_meta and tracking_meta.get("display"):
        rows.append(["UCMC Calibration", str(tracking_meta["display"])])
    rows.extend(
        [
            ["Processed Frames", f"{num_sampled} sampled frames{trunc_note}{stride_note}"],
            ["Video Output FPS", fps_text],
            ["Avg GPU Inference Speed", f"{gpu_fps:.2f} FPS ({gpu_seconds:.2f}s GPU)"],
            ["Avg End-to-End Speed", f"{overall_fps:.2f} FPS ({total_seconds:.2f}s total)"],
            ["Total Unique Vehicles", str(len(all_track_ids))],
        ]
    )
    for cls_id in sorted(class_names):
        rows.append([f"Unique — {class_names[cls_id]}", str(per_class_unique[cls_id])])
    if unknown_count > 0:
        rows.append(["Unique — unknown", str(unknown_count)])
    return rows


def render_and_export(
    video_path: str | Path,
    infer_payload: dict[str, object],
    tracks_per_step: list[list[Track]],
    class_names: dict[int, str],
    *,
    tracker_choice: str,
    frame_stride: int,
    show_trajectories: bool,
    show_track_id: bool,
    total_started_at: float,
    tracking_meta: dict[str, object] | None = None,
    progress_cb=None,
) -> tuple[str, list[list[str]], str]:
    """Render annotated H.264 MP4 and MOT ``.txt`` into a unique temp folder."""
    orig_frame_ids: list[int] = infer_payload["orig_frame_ids"]  # type: ignore[assignment]
    width = int(infer_payload["width"])  # type: ignore[arg-type]
    height = int(infer_payload["height"])  # type: ignore[arg-type]
    orig_fps = float(infer_payload["fps"])  # type: ignore[arg-type]
    total_frames = int(infer_payload["total_frames"])  # type: ignore[arg-type]
    effective_frames = int(infer_payload["effective_frames"])  # type: ignore[arg-type]
    was_truncated = bool(infer_payload["was_truncated"])
    gpu_seconds = float(infer_payload["gpu_seconds"])  # type: ignore[arg-type]

    stride = max(1, int(frame_stride))
    output_fps = max(1.0, orig_fps / stride)

    out_dir = Path(tempfile.gettempdir()) / "yolo26_vehicle_demo" / uuid.uuid4().hex
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem or "tracked"
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem)[:48]
    output_video_path = out_dir / f"{safe_stem}_tracked_h264.mp4"
    output_mot_path = out_dir / f"{safe_stem}_mot.txt"

    ffmpeg_exe = _find_ffmpeg_executable()
    ffmpeg_cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{output_fps:.6f}",
        "-i",
        "-",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_video_path),
    ]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot reopen video for rendering: {video_path}")

    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    track_history: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=30))
    _, dominant_class_by_tid = _compute_dominant_classes(tracks_per_step)
    tracker_label = normalize_tracker_key(tracker_choice)
    total_steps = max(1, len(orig_frame_ids))

    try:
        target_set = set(orig_frame_ids)
        step_cursor = 0

        with output_mot_path.open("w", encoding="utf-8", newline="") as mot_file:
            mot_writer = csv.writer(mot_file, lineterminator="\n")

            for idx in range(effective_frames):
                orig_fid = idx + 1
                if orig_fid not in target_set:
                    if not cap.grab():
                        break
                    continue

                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                if step_cursor >= len(tracks_per_step):
                    break

                tracks = tracks_per_step[step_cursor]
                step_cursor += 1

                # Write MOT rows mapped back to original 1-based video frame index.
                for trk in sorted(tracks, key=lambda item: item.track_id):
                    mapped = Track(
                        frame_id=orig_fid,
                        track_id=trk.track_id,
                        bbox=trk.bbox,
                        confidence=trk.confidence,
                        class_id=trk.class_id,
                        metadata_source=trk.metadata_source,
                        source_detection_index=trk.source_detection_index,
                    )
                    mot_writer.writerow(mot_row(mapped))

                canvas = frame_bgr.copy()
                if show_trajectories:
                    _draw_trajectories(
                        canvas, tracks, track_history, dominant_class_by_tid
                    )
                annotated = _draw_tracks_class_style(
                    canvas,
                    tracks,
                    orig_fid,
                    effective_frames,
                    tracker_label,
                    class_names,
                    dominant_class_by_tid,
                    show_track_id=show_track_id,
                )

                assert proc.stdin is not None
                proc.stdin.write(np.ascontiguousarray(annotated).tobytes())

                if progress_cb is not None and (step_cursor % 10 == 0 or step_cursor == total_steps):
                    progress_cb(step_cursor, total_steps)

        if proc.stdin is not None:
            proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        return_code = proc.wait()
        if return_code != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg H.264 encoding failed (code {return_code}): {err_msg}")
    except BaseException:
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        proc.kill()
        proc.wait()
        raise
    finally:
        cap.release()

    total_seconds = time.perf_counter() - total_started_at
    stats_rows = _compute_stats_rows(
        tracker_choice=tracker_choice,
        orig_frame_ids=orig_frame_ids,
        tracks_per_step=tracks_per_step,
        class_names=class_names,
        total_frames=total_frames,
        effective_frames=effective_frames,
        was_truncated=was_truncated,
        frame_stride=stride,
        orig_fps=orig_fps,
        output_fps=output_fps,
        gpu_seconds=gpu_seconds,
        total_seconds=total_seconds,
        tracking_meta=tracking_meta,
    )
    return str(output_video_path), stats_rows, str(output_mot_path)
