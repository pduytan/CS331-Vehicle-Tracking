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
import re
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
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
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
    GroundMapper,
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

MIN_GPU_DURATION_SEC = 15
MAX_GPU_DURATION_SEC = 120

_DEMO_TEMP_ROOT = Path(tempfile.gettempdir()) / "yolo26_vehicle_demo"

CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (60, 210, 50),    # car: emerald green
    1: (245, 165, 35),   # bus: sky/dodger blue (high contrast on dark/wet roads)
    2: (20, 150, 255),   # van: vivid orange
    3: (235, 95, 200),   # others: bright orchid/magenta
}
DEFAULT_CLASS_COLOR_BGR = (235, 95, 200)

TRACKER_CHOICES = [
    "UCMCTrack (E10 Tuned · HOTA 79.02%)",
    "OC-SORT (Frozen Val-12 · HOTA 78.26% · 125 FPS)",
    "DeepSORT (Frozen Val-12 · HOTA 77.94% · MobileNetV2)",
]
TRACKER_DEFAULT_CONF: dict[str, float] = {
    "UCMCTrack": 0.40,
    "OC-SORT": 0.50,
    "DeepSORT": 0.40,
}
TRACKER_LABEL_TO_KEY = {
    "UCMCTrack (E10 Tuned · HOTA 79.02%)": "UCMCTrack",
    "UCMCTrack": "UCMCTrack",
    "OC-SORT (Frozen Val-12 · HOTA 78.26% · 125 FPS)": "OC-SORT",
    "OC-SORT (Frozen Val-12)": "OC-SORT",
    "OC-SORT": "OC-SORT",
    "DeepSORT (Frozen Val-12 · HOTA 77.94% · MobileNetV2)": "DeepSORT",
    "DeepSORT (Frozen Val-12 · MobileNetV2)": "DeepSORT",
    "DeepSORT (MobileNetV2)": "DeepSORT",
    "DeepSORT": "DeepSORT",
}

# Serialize GPU calls in single-process local runs and OC-SORT execution because
# the pinned upstream KalmanBoxTracker uses a class-level ID counter.
_GPU_INFER_LOCK = threading.Lock()
_OCSORT_LOCK = threading.Lock()


@dataclass(frozen=True)
class VideoProbeInfo:
    """Lightweight video header probe for metadata and progress reporting."""

    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    sampled_frames: int


# ---------------------------------------------------------------------------
# Config & Weight Loaders
# ---------------------------------------------------------------------------


def normalize_tracker_key(tracker_choice: str) -> str:
    """Map UI tracker label to canonical tracker key."""
    key = TRACKER_LABEL_TO_KEY.get(tracker_choice)
    if key is None:
        raise ValueError(f"Unsupported tracker selection: {tracker_choice!r}")
    return key


def default_conf_for_tracker(tracker_choice: str) -> float:
    """Return frozen/tuned default confidence threshold for the chosen tracker."""
    key = normalize_tracker_key(tracker_choice)
    return TRACKER_DEFAULT_CONF.get(key, DEFAULT_CONF)


def load_class_names(repo_root: Path = REPO_ROOT) -> dict[int, str]:
    """Load canonical class mapping from ``configs/data/classes.yaml``."""
    classes_path = repo_root / "configs" / "data" / "classes.yaml"
    doc = yaml.safe_load(classes_path.read_text(encoding="utf-8-sig"))
    raw = doc["classes"]
    return {int(k): str(v) for k, v in raw.items()}


def load_ignored_regions_registry(
    demo_dir: Path = DEMO_DIR,
) -> dict[str, list[tuple[float, float, float, float]]]:
    """Load bundled UA-DETRAC ignored regions CSV keyed by uppercase sequence name."""
    csv_path = demo_dir / "calibration" / "ignored_regions.csv"
    if not csv_path.is_file():
        return {}

    registry: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not {"sequence", "x", "y", "w", "h"}.issubset(fields):
            raise ValueError(f"Invalid ignored_regions.csv header: {fields}")
        for row in reader:
            seq = (row.get("sequence") or "").strip().upper()
            if not seq:
                continue
            box = (
                float(row["x"]),
                float(row["y"]),
                float(row["w"]),
                float(row["h"]),
            )
            if all(math.isfinite(v) for v in box) and box[2] > 0.0 and box[3] > 0.0:
                registry[seq].append(box)
    return dict(registry)


def resolve_video_ignored_regions(
    video_path: str | Path | None,
    width: int,
    height: int,
    registry: dict[str, list[tuple[float, float, float, float]]] | None,
    *,
    base_width: int = 960,
    base_height: int = 540,
) -> tuple[str | None, list[tuple[float, float, float, float]]]:
    """Match UA-DETRAC sequence name in filename and scale ignore boxes to video size."""
    if not video_path or not registry:
        return None, []
    match = re.search(r"(MVI_\d+)", Path(video_path).stem, flags=re.IGNORECASE)
    if not match:
        return None, []
    seq = match.group(1).upper()
    raw_regions = registry.get(seq)
    if not raw_regions:
        return None, []

    if width == base_width and height == base_height:
        return seq, list(raw_regions)

    sx = float(width) / float(max(1, base_width))
    sy = float(height) / float(max(1, base_height))
    scaled = [(x * sx, y * sy, w * sx, h * sy) for x, y, w, h in raw_regions]
    return seq, scaled


def filter_tracks_by_ignored_regions(
    tracks_per_step: list[list[Track]],
    regions: list[tuple[float, float, float, float]],
    width: int,
    height: int,
    *,
    threshold: float = 0.5,
) -> tuple[list[list[Track]], int]:
    """Post-filter tracks whose area overlaps UA-DETRAC ignored regions >= threshold."""
    if not regions or width <= 0 or height <= 0:
        return tracks_per_step, 0
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")

    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, box_w, box_h in regions:
        left = max(0, int(math.floor(x)))
        top = max(0, int(math.floor(y)))
        right = min(width, int(math.ceil(x + box_w)))
        bottom = min(height, int(math.ceil(y + box_h)))
        if right > left and bottom > top:
            mask[top:bottom, left:right] = 1

    # Use int64 cumsum (matching src/data/ignore_regions.py) to prevent uint64 underflow.
    integral = np.pad(
        mask.cumsum(0, dtype=np.int64).cumsum(1, dtype=np.int64),
        ((1, 0), (1, 0)),
    )

    filtered_steps: list[list[Track]] = []
    dropped_count = 0
    for step_tracks in tracks_per_step:
        kept: list[Track] = []
        for trk in step_tracks:
            box = trk.bbox
            left = max(0, int(math.floor(box.x1)))
            top = max(0, int(math.floor(box.y1)))
            right = min(width, int(math.ceil(box.x1 + box.width)))
            bottom = min(height, int(math.ceil(box.y1 + box.height)))
            area = max(0, right - left) * max(0, bottom - top)
            if area == 0:
                dropped_count += 1
                continue
            overlap = (
                integral[bottom, right]
                - integral[top, right]
                - integral[bottom, left]
                + integral[top, left]
            )
            if (float(overlap) / float(area)) < threshold:
                kept.append(trk)
            else:
                dropped_count += 1
        filtered_steps.append(kept)

    return filtered_steps, dropped_count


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
) -> VideoProbeInfo:
    """Inspect video metadata and compute sampled frames after stride."""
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

        sampled_frames = (total_frames + stride - 1) // stride

        return VideoProbeInfo(
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_sec=total_frames / fps,
            sampled_frames=sampled_frames,
        )
    finally:
        cap.release()


def _estimate_gpu_seconds(
    video_path: str | Path | None,
    *,
    needs_embeds: bool,
    frame_stride: int = DEFAULT_FRAME_STRIDE,
) -> int:
    """Dynamically estimate ZeroGPU allocation seconds in [15, 120]."""
    if not video_path:
        return MIN_GPU_DURATION_SEC
    try:
        info = probe_video(
            video_path,
            frame_stride=frame_stride,
        )
        per_frame = 0.14 if needs_embeds else 0.08
        estimated = int(math.ceil(15.0 + info.sampled_frames * per_frame))
        return max(MIN_GPU_DURATION_SEC, min(MAX_GPU_DURATION_SEC, estimated))
    except Exception:
        return 60


def compute_gpu_duration(
    video_path: str | Path | None,
    tracker_choice: str = TRACKER_CHOICES[0],
    frame_stride: int = DEFAULT_FRAME_STRIDE,
) -> int:
    """Estimate ZeroGPU quota for single-tracker inference."""
    needs_embeds = normalize_tracker_key(tracker_choice) == "DeepSORT"
    return _estimate_gpu_seconds(
        video_path,
        needs_embeds=needs_embeds,
        frame_stride=frame_stride,
    )


def compute_compare_gpu_duration(
    video_path: str | Path | None,
    tracker_a: str = TRACKER_CHOICES[0],
    tracker_b: str = TRACKER_CHOICES[1],
    frame_stride: int = DEFAULT_FRAME_STRIDE,
) -> int:
    """Estimate ZeroGPU quota for one shared GPU pass supporting two trackers."""
    needs_embeds = "DeepSORT" in (
        normalize_tracker_key(tracker_a),
        normalize_tracker_key(tracker_b),
    )
    return _estimate_gpu_seconds(
        video_path,
        needs_embeds=needs_embeds,
        frame_stride=frame_stride,
    )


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
    extract_embeds: bool | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Run batched YOLO26-L (+ optional MobileNetV2) inference on GPU.

    Returns strictly plain Python / CPU NumPy structures (never CUDA tensors).
    """
    info = probe_video(
        video_path,
        frame_stride=frame_stride,
    )
    stride = max(1, int(frame_stride))
    precision_kwargs = resolve_predict_precision_kwargs(device)
    need_embeds = (tracker_key == "DeepSORT") if extract_embeds is None else bool(extract_embeds)

    orig_frame_ids: list[int] = []
    detections_per_frame: list[list[tuple[float, float, float, float, float, int]]] = []
    embeds_per_frame: list[np.ndarray] | None = [] if need_embeds else None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    t_gpu0 = time.perf_counter()
    idx = 0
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
            while True:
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
                idx += 1
            flush_batch()
    finally:
        cap.release()

    processed_total = idx if idx > 0 else int(info.total_frames)
    gpu_seconds = time.perf_counter() - t_gpu0
    return {
        "orig_frame_ids": orig_frame_ids,
        "detections_per_frame": detections_per_frame,
        "embeds_per_frame": embeds_per_frame,
        "gpu_seconds": float(gpu_seconds),
        "conf": float(conf),
        "iou": float(iou),
        "width": int(info.width),
        "height": int(info.height),
        "fps": float(info.fps),
        "total_frames": int(processed_total),
        "effective_frames": int(processed_total),
        "frame_stride": int(stride),
        "num_sampled_frames": len(orig_frame_ids),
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
    stride = max(1, int(infer_payload.get("frame_stride") or 1))
    t0 = time.perf_counter()

    if tracker_key == "OC-SORT":
        # OC-SORT uses strict `score > det_thresh`; offset by 1e-6 so exact conf passes.
        oc_params = asdict(base_ocsort_config)
        oc_params["det_thresh"] = max(0.0, float(conf) - 1e-6)
        if stride > 1:
            oc_params["max_age"] = max(5, int(round(base_ocsort_config.max_age / stride)))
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
        if stride > 1:
            ds_params["max_age"] = max(5, int(round(base_deepsort_config.max_age / stride)))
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
# CPU-Only Visualization, H.264 Re-Encoding, MOT/CSV Export & Analytics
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


def _cleanup_old_temp_runs(
    root_dir: Path = _DEMO_TEMP_ROOT,
    *,
    max_age_sec: float = 3600.0,
    keep_latest: int = 20,
) -> None:
    """Remove stale temporary output directories to keep Space disk usage bounded."""
    if not root_dir.is_dir():
        return
    try:
        entries = [p for p in root_dir.iterdir() if p.is_dir()]
    except OSError:
        return
    if len(entries) <= keep_latest:
        now = time.time()
        for entry in entries:
            try:
                if (now - entry.stat().st_mtime) > max_age_sec:
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                pass
        return

    entries_with_mtime: list[tuple[float, Path]] = []
    for entry in entries:
        try:
            entries_with_mtime.append((entry.stat().st_mtime, entry))
        except OSError:
            continue
    entries_with_mtime.sort(key=lambda item: item[0], reverse=True)
    now = time.time()
    for idx, (mtime, entry) in enumerate(entries_with_mtime):
        if idx >= keep_latest or (now - mtime) > max_age_sec:
            shutil.rmtree(entry, ignore_errors=True)


def _open_ffmpeg_h264_writer(
    output_video_path: Path,
    width: int,
    height: int,
    output_fps: float,
) -> subprocess.Popen[bytes]:
    """Launch ffmpeg subprocess piping raw BGR24 frames into H.264 yuv420p MP4."""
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
    return subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _finalize_ffmpeg_writer(proc: subprocess.Popen[bytes]) -> None:
    """Flush, close stdin, and verify ffmpeg exited cleanly."""
    if proc.stdin is not None:
        proc.stdin.close()
    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    return_code = proc.wait()
    if return_code != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg H.264 encoding failed (code {return_code}): {err_msg}")


def _abort_ffmpeg_writer(proc: subprocess.Popen[bytes]) -> None:
    """Terminate ffmpeg safely on error without leaving zombie processes."""
    try:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
    except Exception:
        pass
    proc.kill()
    proc.wait()


def _compute_dominant_classes(
    tracks_per_step: list[list[Track]],
) -> tuple[set[int], dict[int, int]]:
    """Collect all track IDs and resolve each track's confidence-weighted dominant class."""
    track_cls_votes: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    all_track_ids: set[int] = set()
    for tracks in tracks_per_step:
        for trk in tracks:
            all_track_ids.add(trk.track_id)
            if trk.class_id is not None:
                weight = max(float(trk.confidence), 1e-3) if trk.confidence is not None else 1.0
                track_cls_votes[trk.track_id][trk.class_id] += weight

    dominant: dict[int, int] = {}
    for tid, votes in track_cls_votes.items():
        dominant[tid] = min(votes.items(), key=lambda item: (-item[1], item[0]))[0]
    return all_track_ids, dominant


def _resolve_track_class_id(
    track: Track,
    dominant_class_by_tid: dict[int, int],
) -> int | None:
    """Always prefer stabilized track-level majority class before per-frame class."""
    dominant = dominant_class_by_tid.get(track.track_id)
    if dominant is not None:
        return dominant
    return track.class_id


def _class_color_bgr(class_id: int | None) -> tuple[int, int, int]:
    if class_id is None:
        return DEFAULT_CLASS_COLOR_BGR
    return CLASS_COLORS_BGR.get(class_id, DEFAULT_CLASS_COLOR_BGR)


def _bgr_to_mpl_rgb(bgr: tuple[int, int, int]) -> tuple[float, float, float]:
    b, g, r = bgr
    return (r / 255.0, g / 255.0, b / 255.0)


def _contrast_text_bgr(bg_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    b, g, r = bg_bgr
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return (14, 18, 24) if luminance > 125.0 else (255, 255, 255)


def _draw_translucent_rect(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    fill_bgr: tuple[int, int, int] = (15, 18, 24),
    alpha: float = 0.58,
    border_bgr: tuple[int, int, int] | None = None,
    border_thick: int = 1,
) -> None:
    h, w = canvas.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    roi = canvas[cy1:cy2, cx1:cx2]
    fill = np.empty_like(roi)
    fill[:, :] = fill_bgr
    cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0.0, roi)
    if border_bgr is not None and border_thick > 0:
        cv2.rectangle(canvas, (cx1, cy1), (cx2 - 1, cy2 - 1), border_bgr, border_thick)


def _overlap_fraction(cand: tuple[int, int, int, int], other: tuple[int, int, int, int]) -> float:
    """Intersection area divided by candidate rectangle area."""
    ix1 = max(cand[0], other[0])
    iy1 = max(cand[1], other[1])
    ix2 = min(cand[2], other[2])
    iy2 = min(cand[3], other[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    cand_area = max(1, (cand[2] - cand[0]) * (cand[3] - cand[1]))
    return float((ix2 - ix1) * (iy2 - iy1)) / float(cand_area)


class _LineCrossingCounter:
    """Horizontal virtual tripwire counter using bottom-center vehicle positions."""

    def __init__(self, height: int, line_position: float = 0.60) -> None:
        clamped_pos = max(0.10, min(0.90, float(line_position)))
        self.height = height
        self.y_line = max(2, min(height - 3, int(round(height * clamped_pos))))
        self.last_y: dict[int, float] = {}
        self.counted: set[int] = set()
        self.down_total = 0
        self.up_total = 0
        self.per_class: Counter[int] = Counter()
        self.flashes: list[list[object]] = []

    @property
    def total(self) -> int:
        return self.down_total + self.up_total

    def update(self, tracks: list[Track], dominant_class_by_tid: dict[int, int]) -> None:
        next_flashes: list[list[object]] = []
        for fx, fy, ttl, color in self.flashes:
            if int(ttl) > 1:
                next_flashes.append([fx, fy, int(ttl) - 1, color])
        self.flashes = next_flashes

        max_step_jump = max(40.0, 0.35 * float(self.height))
        for trk in tracks:
            tid = trk.track_id
            cx = (trk.bbox.x1 + trk.bbox.x2) * 0.5
            cy = trk.bbox.y2
            prev_y = self.last_y.get(tid)
            if prev_y is not None and tid not in self.counted:
                if abs(cy - prev_y) <= max_step_jump:
                    crossed_down = prev_y < self.y_line <= cy
                    crossed_up = prev_y > self.y_line >= cy
                    if crossed_down or crossed_up:
                        if crossed_down:
                            self.down_total += 1
                        else:
                            self.up_total += 1
                        cls_id = _resolve_track_class_id(trk, dominant_class_by_tid)
                        if cls_id is not None:
                            self.per_class[cls_id] += 1
                        self.counted.add(tid)
                        self.flashes.append([round(cx), self.y_line, 9, _class_color_bgr(cls_id)])
            self.last_y[tid] = cy

    def draw(self, canvas: np.ndarray, res_scale: float) -> None:
        h, w = canvas.shape[:2]
        y = self.y_line
        line_thick = max(2, round(2.0 * res_scale))
        overlay = canvas.copy()
        cv2.line(overlay, (0, y), (w - 1, y), (240, 220, 60), line_thick, cv2.LINE_AA)
        dash_len = max(10, round(14 * res_scale))
        for x0 in range(0, w, dash_len * 2):
            cv2.line(
                overlay,
                (x0, y),
                (min(w - 1, x0 + dash_len), y),
                (255, 255, 255),
                max(1, line_thick - 1),
                cv2.LINE_AA,
            )
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)

        for fx, fy, ttl, color in self.flashes:
            radius = max(5, round((12 - int(ttl)) * 1.4 * res_scale))
            cv2.circle(canvas, (int(fx), int(fy)), radius, color, 2, cv2.LINE_AA)

        badge = f"LINE: {self.total} (DN:{self.down_total} UP:{self.up_total})"
        f_scale = 0.46 * res_scale
        f_thick = max(1, round(1.4 * res_scale))
        (tw, th), baseline = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, f_scale, f_thick)
        pad_x = max(6, round(8 * res_scale))
        pad_y = max(4, round(5 * res_scale))
        bx2 = w - 10
        bx1 = max(8, bx2 - tw - 2 * pad_x)
        by2 = max(th + 2 * pad_y + 4, y - 6)
        if y < th + 2 * pad_y + 12:
            by1 = y + 6
            by2 = min(h - 4, by1 + th + 2 * pad_y)
        else:
            by1 = by2 - (th + 2 * pad_y)
        _draw_translucent_rect(
            canvas,
            bx1,
            by1,
            bx2,
            by2,
            fill_bgr=(15, 22, 32),
            alpha=0.72,
            border_bgr=(240, 220, 60),
            border_thick=1,
        )
        cv2.putText(
            canvas,
            badge,
            (bx1 + pad_x, by2 - pad_y - max(0, baseline // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            f_scale,
            (245, 245, 255),
            f_thick,
            cv2.LINE_AA,
        )


def _draw_ground_plane_overlay(
    canvas: np.ndarray,
    tracking_meta: dict[str, object] | None,
    res_scale: float,
) -> None:
    """Render translucent UCMCTrack ground-plane grid and reviewed homography quad."""
    if not tracking_meta or "A_ground_to_image" not in tracking_meta:
        return
    height, width = canvas.shape[:2]
    try:
        mat_a = np.asarray(tracking_meta["A_ground_to_image"], dtype=float)
        raw_img_pts = tracking_meta.get("image_points")
        img_pts = (
            [[float(p[0]), float(p[1])] for p in raw_img_pts]  # type: ignore[union-attr]
            if isinstance(raw_img_pts, (list, tuple)) and len(raw_img_pts) >= 3
            else None
        )
        mapper = GroundMapper(mat_a, img_pts)
    except Exception:
        return

    raw_gnd_pts = tracking_meta.get("ground_points")
    gnd_pts: list[list[float]] | None = None
    if isinstance(raw_gnd_pts, (list, tuple)) and len(raw_gnd_pts) >= 3:
        gnd_pts = [[float(p[0]), float(p[1])] for p in raw_gnd_pts]  # type: ignore[union-attr]
    elif img_pts is not None:
        projected_gnd: list[list[float]] = []
        for u, v in img_pts:
            try:
                pos, _ = mapper.uv2xy([u, v], np.eye(2))
                projected_gnd.append([float(pos[0, 0]), float(pos[1, 0])])
            except ValueError:
                pass
        if len(projected_gnd) >= 3:
            gnd_pts = projected_gnd
    if not gnd_pts:
        gnd_pts = [[0.0, 0.0], [3.5, 0.0], [3.5, 6.0], [0.0, 6.0]]

    xs = [p[0] for p in gnd_pts]
    ys = [p[1] for p in gnd_pts]
    gx_min, gx_max = min(xs), max(xs)
    gy_min, gy_max = min(ys), max(ys)

    span_x = max(3.5, gx_max - gx_min)
    span_y = max(6.0, gy_max - gy_min)
    x_lo, x_hi = gx_min - 2.0 * span_x, gx_max + 2.0 * span_x
    y_lo, y_hi = gy_min - 2.0 * span_y, gy_max + 3.0 * span_y

    dx = max(span_x, (x_hi - x_lo) / 10.0)
    dy = max(span_y * 0.5, (y_hi - y_lo) / 14.0)
    grid_x = np.arange(x_lo, x_hi + 0.5 * dx, dx, dtype=float)[:13]
    grid_y = np.arange(y_lo, y_hi + 0.5 * dy, dy, dtype=float)[:17]

    def _safe_proj(gx: float, gy: float) -> tuple[int, int] | None:
        try:
            u, v = mapper.xy2uv(float(gx), float(gy))
        except ValueError:
            return None
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        if mapper.horizon_distance(u, v) <= 15.0:
            return None
        if u < -width or u > 2 * width or v < -height or v > 2 * height:
            return None
        return (int(round(u)), int(round(v)))

    pts_grid: list[list[tuple[int, int] | None]] = [
        [_safe_proj(gx, gy) for gx in grid_x] for gy in grid_y
    ]

    overlay = canvas.copy()
    grid_color = (220, 200, 50)
    line_thick = max(1, round(1.0 * res_scale))
    clip_rect = (0, 0, width, height)

    for r in range(len(grid_y)):
        for c in range(len(grid_x)):
            p0 = pts_grid[r][c]
            if p0 is None:
                continue
            if c + 1 < len(grid_x) and pts_grid[r][c + 1] is not None:
                ok, cp1, cp2 = cv2.clipLine(clip_rect, p0, pts_grid[r][c + 1])  # type: ignore[arg-type]
                if ok:
                    cv2.line(overlay, cp1, cp2, grid_color, line_thick, cv2.LINE_AA)
            if r + 1 < len(grid_y) and pts_grid[r + 1][c] is not None:
                ok, cp1, cp2 = cv2.clipLine(clip_rect, p0, pts_grid[r + 1][c])  # type: ignore[arg-type]
                if ok:
                    cv2.line(overlay, cp1, cp2, grid_color, line_thick, cv2.LINE_AA)

    if img_pts is not None and len(img_pts) >= 3:
        quad_pts = np.asarray(
            [[round(p[0]), round(p[1])] for p in img_pts], dtype=np.int32
        )
        cv2.polylines(
            overlay,
            [quad_pts.reshape(-1, 1, 2)],
            isClosed=True,
            color=(40, 195, 255),
            thickness=max(2, round(1.8 * res_scale)),
            lineType=cv2.LINE_AA,
        )
        for qx, qy in quad_pts:
            if 0 <= qx < width and 0 <= qy < height:
                cv2.circle(overlay, (int(qx), int(qy)), max(3, round(3.5 * res_scale)), (40, 195, 255), -1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0.0, canvas)


def _draw_ignored_regions_overlay(
    canvas: np.ndarray,
    regions: list[tuple[float, float, float, float]],
    res_scale: float,
) -> None:
    """Shade UA-DETRAC ignored regions with a uniform semi-transparent gray mask."""
    if not regions:
        return
    height, width = canvas.shape[:2]
    mask = np.zeros((height, width), dtype=bool)
    clipped_rects: list[tuple[int, int, int, int]] = []
    for x, y, box_w, box_h in regions:
        left = max(0, min(width - 1, int(math.floor(x))))
        top = max(0, min(height - 1, int(math.floor(y))))
        right = max(0, min(width, int(math.ceil(x + box_w))))
        bottom = max(0, min(height, int(math.ceil(y + box_h))))
        if right > left and bottom > top:
            mask[top:bottom, left:right] = True
            clipped_rects.append((left, top, right, bottom))

    if not mask.any():
        return

    gray_fill = np.full_like(canvas, 95)
    blended = cv2.addWeighted(gray_fill, 0.55, canvas, 0.45, 0.0)
    canvas[mask] = blended[mask]

    border_thick = max(1, round(1.0 * res_scale))
    for left, top, right, bottom in clipped_rects:
        cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), (165, 165, 165), border_thick)

    widest = max(clipped_rects, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    w_span = widest[2] - widest[0]
    h_span = widest[3] - widest[1]
    if h_span >= 22 * res_scale and w_span >= 80 * res_scale:
        tag = "IGNORED"
        f_scale = 0.42 * res_scale
        f_thick = max(1, round(1.2 * res_scale))
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, f_scale, f_thick)
        tx = widest[2] - tw - max(8, round(10 * res_scale))
        ty = widest[3] - max(6, round(8 * res_scale))
        if tx > 380 or ty > 68:
            cv2.putText(
                canvas,
                tag,
                (max(widest[0] + 6, tx), max(widest[1] + th + 4, ty)),
                cv2.FONT_HERSHEY_SIMPLEX,
                f_scale,
                (220, 220, 220),
                f_thick,
                cv2.LINE_AA,
            )


class _DisplayBBoxSmoother:
    """Velocity-adaptive display-only bbox smoother to damp occlusion jitter."""

    def __init__(self) -> None:
        self._state: dict[int, tuple[int, float, float, float, float]] = {}

    def smooth_tracks(
        self,
        tracks: list[Track],
        *,
        step_cursor: int,
        stride: int,
        width: int,
        height: int,
    ) -> tuple[list[Track], dict[int, float]]:
        max_gap = max(3, int(round(6.0 / max(1, stride))))
        max_prune_age = max(60, int(round(120.0 / max(1, stride))))
        smoothed: list[Track] = []
        smooth_areas: dict[int, float] = {}

        for trk in tracks:
            box = trk.bbox
            rcx = (box.x1 + box.x2) * 0.5
            rcy = (box.y1 + box.y2) * 0.5
            rw = max(1.0, float(box.width))
            rh = max(1.0, float(box.height))

            prev = self._state.get(trk.track_id)
            if prev is None:
                scx, scy, sw, sh = rcx, rcy, rw, rh
            else:
                last_step, pcx, pcy, pw, ph = prev
                step_gap = step_cursor - last_step
                diag = max(20.0, math.hypot(pw, ph))
                jump = math.hypot(rcx - pcx, rcy - pcy)
                max_jump = max(75.0, 0.50 * diag) * max(1, min(step_gap, 3))
                if step_gap <= 0 or step_gap > max_gap or jump > max_jump:
                    scx, scy, sw, sh = rcx, rcy, rw, rh
                else:
                    pos_speed = jump / (diag * max(1, step_gap))
                    size_delta = (abs(rw - pw) + abs(rh - ph)) / (diag * max(1, step_gap))
                    alpha_pos = min(0.85, max(0.30, 0.30 + 3.2 * pos_speed))
                    alpha_wh = min(0.70, max(0.22, 0.22 + 2.2 * max(pos_speed, size_delta * 0.5)))
                    scx = alpha_pos * rcx + (1.0 - alpha_pos) * pcx
                    scy = alpha_pos * rcy + (1.0 - alpha_pos) * pcy
                    sw = alpha_wh * rw + (1.0 - alpha_wh) * pw
                    sh = alpha_wh * rh + (1.0 - alpha_wh) * ph

            self._state[trk.track_id] = (step_cursor, scx, scy, sw, sh)
            x1 = max(0.0, min(float(max(0, width - 2)), scx - 0.5 * sw))
            y1 = max(0.0, min(float(max(0, height - 2)), scy - 0.5 * sh))
            x2 = max(x1 + 1.0, min(float(max(1, width - 1)), scx + 0.5 * sw))
            y2 = max(y1 + 1.0, min(float(max(1, height - 1)), scy + 0.5 * sh))
            smooth_areas[trk.track_id] = (x2 - x1) * (y2 - y1)
            smoothed.append(
                Track(
                    frame_id=trk.frame_id,
                    track_id=trk.track_id,
                    bbox=BoundingBox(x1, y1, x2, y2),
                    confidence=trk.confidence,
                    class_id=trk.class_id,
                    metadata_source=trk.metadata_source,
                    source_detection_index=trk.source_detection_index,
                )
            )

        stale_ids = [
            tid for tid, (last_step, *_rest) in self._state.items()
            if (step_cursor - last_step) > max_prune_age
        ]
        for tid in stale_ids:
            del self._state[tid]

        return smoothed, smooth_areas


class _LabelPlacementStabilizer:
    """Hysteresis state machine preventing label size and up/down slot ping-pong."""

    def __init__(self) -> None:
        self._is_small: dict[int, bool] = {}
        self._slots: dict[int, dict[str, int | None]] = {}

    def resolve_is_small(
        self, tid: int, bw: float, bh: float, res_scale: float
    ) -> bool:
        prev = self._is_small.get(tid)
        if prev is None:
            state = bw < 48.0 * res_scale or bh < 32.0 * res_scale
        elif prev:
            state = not (bw > 54.0 * res_scale and bh > 36.0 * res_scale)
        else:
            state = bw < 44.0 * res_scale or bh < 29.0 * res_scale
        self._is_small[tid] = state
        return state

    def choose_slot(
        self,
        tid: int,
        step_cursor: int,
        candidates: list[tuple[int, int, int, int]],
        occupied_rects: list[tuple[int, int, int, int]],
        *,
        y1: int,
        y2: int,
        pill_h: int,
        height: int,
        stride: int,
    ) -> tuple[int, int, int, int]:
        overlaps: list[float] = []
        for s_idx, cand in enumerate(candidates):
            ov = max((_overlap_fraction(cand, occ) for occ in occupied_rects), default=0.0)
            if s_idx == 0 and y1 < pill_h:
                ov += 1.0
            elif s_idx == 2 and (y2 + pill_h) > height:
                ov += 1.0
            overlaps.append(ov)

        max_gap = max(4, int(round(8.0 / max(1, stride))))
        max_prune_age = max(60, int(round(120.0 / max(1, stride))))
        state = self._slots.get(tid)
        if state is None or (step_cursor - int(state["last_step"] or 0)) > max_gap:
            init_slot = next((s for s in (0, 1, 2) if overlaps[s] <= 0.35), None)
            if init_slot is None:
                init_slot = min((0, 1, 2), key=lambda s: (overlaps[s], s))
            state = {
                "slot": init_slot,
                "pending_slot": None,
                "pending_count": 0,
                "hold_left": 6,
                "last_step": step_cursor,
            }
            self._slots[tid] = state
        else:
            cur = int(state["slot"] or 0)
            best = min((0, 1, 2), key=lambda s: (overlaps[s], s))
            desired = cur
            if overlaps[cur] > 0.50 and (overlaps[best] + 0.20) < overlaps[cur]:
                desired = best
            elif cur != 0 and overlaps[0] < 0.12 and y1 >= pill_h:
                desired = 0

            hold_left = int(state["hold_left"] or 0)
            if hold_left > 0:
                state["hold_left"] = hold_left - 1
                state["pending_slot"] = None
                state["pending_count"] = 0
            elif desired != cur:
                if state["pending_slot"] == desired:
                    state["pending_count"] = int(state["pending_count"] or 0) + 1
                else:
                    state["pending_slot"] = desired
                    state["pending_count"] = 1
                if int(state["pending_count"] or 0) >= 5:
                    state["slot"] = desired
                    state["hold_left"] = 8
                    state["pending_slot"] = None
                    state["pending_count"] = 0
            else:
                state["pending_slot"] = None
                state["pending_count"] = 0
            state["last_step"] = step_cursor

        chosen_idx = int(state["slot"] or 0)
        if len(self._slots) > 500:
            stale = [
                k for k, st in self._slots.items()
                if (step_cursor - int(st["last_step"] or 0)) > max_prune_age
            ]
            for k in stale:
                self._slots.pop(k, None)
                self._is_small.pop(k, None)

        return candidates[chosen_idx]


def _update_and_draw_trajectories(
    canvas: np.ndarray,
    tracks: list[Track],
    track_history: dict[int, deque[tuple[int, float, float]]],
    dominant_class_by_tid: dict[int, int],
    *,
    step_cursor: int,
    stride: int,
    res_scale: float,
) -> None:
    """Update smoothed trails with jump/gap protection and render tapered curves."""
    height, width = canvas.shape[:2]
    max_gap = max(3, int(round(6.0 / max(1, stride))))
    fade_polylines: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    bright_polylines: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    head_dots: list[tuple[tuple[int, int], tuple[int, int, int]]] = []

    for track in tracks:
        box = track.bbox
        cx = max(0.0, min(float(width - 1), (box.x1 + box.x2) * 0.5))
        cy = max(0.0, min(float(height - 1), box.y2))
        box_diag = math.hypot(max(1.0, box.x2 - box.x1), max(1.0, box.y2 - box.y1))

        history = track_history[track.track_id]
        if history:
            prev_step, prev_x, prev_y = history[-1]
            step_gap = step_cursor - prev_step
            jump = math.hypot(cx - prev_x, cy - prev_y)
            max_jump = max(75.0, 0.45 * box_diag) * max(1, min(step_gap, 3))
            if step_gap > max_gap or jump > max_jump:
                history.clear()
                sx, sy = cx, cy
            else:
                sx = 0.65 * cx + 0.35 * prev_x
                sy = 0.65 * cy + 0.35 * prev_y
        else:
            sx, sy = cx, cy

        history.append((step_cursor, sx, sy))
        cls_id = _resolve_track_class_id(track, dominant_class_by_tid)
        color = _class_color_bgr(cls_id)

        if len(history) < 2:
            head_dots.append(((round(sx), round(sy)), color))
            continue

        xs = [pt[1] for pt in history]
        ys = [pt[2] for pt in history]
        span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        if span < max(10.0, 0.08 * box_diag):
            head_dots.append(((round(sx), round(sy)), color))
            continue

        pts = np.asarray([(round(x), round(y)) for _, x, y in history], dtype=np.int32).reshape(
            -1, 1, 2
        )
        if len(pts) >= 5:
            split = max(2, int(len(pts) * 0.60))
            fade_polylines.append((pts[:split], color))
            bright_polylines.append((pts[split - 1 :], color))
        else:
            bright_polylines.append((pts, color))
        head_dots.append(((round(sx), round(sy)), color))

    if fade_polylines:
        overlay = canvas.copy()
        fade_thick = max(1, round(1.5 * res_scale))
        for pts, color in fade_polylines:
            cv2.polylines(overlay, [pts], isClosed=False, color=color, thickness=fade_thick, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.48, canvas, 0.52, 0.0, canvas)

    recent_thick = max(2, round(2.2 * res_scale))
    for pts, color in bright_polylines:
        cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=recent_thick, lineType=cv2.LINE_AA)

    dot_r = max(2, round(2.5 * res_scale))
    for center, color in head_dots:
        cv2.circle(canvas, center, dot_r, color, -1, cv2.LINE_AA)


def _draw_tracks_and_hud(
    canvas: np.ndarray,
    tracks: list[Track],
    orig_fid: int,
    effective_frames: int,
    tracker_label: str,
    class_names: dict[int, str],
    dominant_class_by_tid: dict[int, int],
    *,
    step_cursor: int = 1,
    show_track_id: bool,
    show_conf: bool = False,
    conf: float | None = None,
    stride: int = 1,
    tracking_meta: dict[str, object] | None = None,
    line_counter: _LineCrossingCounter | None = None,
    hud_font_boost: float = 1.0,
    smooth_areas: dict[int, float] | None = None,
    label_stabilizer: _LabelPlacementStabilizer | None = None,
) -> np.ndarray:
    """Render high-contrast class bboxes, stabilized label pills, and translucent HUD."""
    height, width = canvas.shape[:2]
    res_scale = max(0.65, min(1.8, height / 540.0))

    # Pre-compute HUD rectangle (ASCII-only for cv2.putText compatibility).
    active_counts: Counter[int] = Counter()
    for trk in tracks:
        cid = _resolve_track_class_id(trk, dominant_class_by_tid)
        if cid is not None:
            active_counts[cid] += 1

    line1_parts = [
        tracker_label,
        f"Frame {orig_fid}/{effective_frames}",
        f"Active: {len(tracks)}",
    ]
    if conf is not None:
        line1_parts.append(f"Conf: {conf:.2f}")
    if stride > 1:
        line1_parts.append(f"Stride: {stride}")
    hud_line1 = " | ".join(line1_parts)

    counts_str = "  ".join(
        f"{class_names[cid]}:{active_counts[cid]}" for cid in sorted(class_names)
    )
    line2_parts = [counts_str]
    short_calib = str((tracking_meta or {}).get("short_label") or "")
    if short_calib:
        line2_parts.append(f"Calib:{short_calib}")
    if line_counter is not None:
        line2_parts.append(
            f"Line:{line_counter.total} (DN:{line_counter.down_total} UP:{line_counter.up_total})"
        )
    hud_line2 = " | ".join(line2_parts)

    hud_scale_1 = 0.50 * res_scale * hud_font_boost
    hud_scale_2 = 0.42 * res_scale * hud_font_boost
    hud_thick_1 = max(1, round(1.5 * res_scale * hud_font_boost))
    hud_thick_2 = max(1, round(1.2 * res_scale * hud_font_boost))

    (w1, h1), _ = cv2.getTextSize(hud_line1, cv2.FONT_HERSHEY_SIMPLEX, hud_scale_1, hud_thick_1)
    (w2, h2), _ = cv2.getTextSize(hud_line2, cv2.FONT_HERSHEY_SIMPLEX, hud_scale_2, hud_thick_2)
    hud_pad_x = max(8, round(10 * res_scale))
    hud_pad_y = max(6, round(7 * res_scale))
    hud_gap = max(5, round(6 * res_scale))
    hx1, hy1 = 8, 8
    hx2 = min(width - 8, hx1 + max(w1, w2) + 2 * hud_pad_x)
    hy2 = min(height - 8, hy1 + h1 + h2 + hud_gap + 2 * hud_pad_y)

    occupied_rects: list[tuple[int, int, int, int]] = [(hx1, hy1, hx2, hy2)]

    def _track_sort_key(trk: Track) -> tuple[int, int, int]:
        bw = trk.bbox.width
        bh = trk.bbox.height
        small_flag = (
            label_stabilizer.resolve_is_small(trk.track_id, bw, bh, res_scale)
            if label_stabilizer is not None
            else (bw < 48.0 * res_scale or bh < 32.0 * res_scale)
        )
        area = (smooth_areas or {}).get(trk.track_id, bw * bh)
        return (int(small_flag), -int(round(area / 2000.0)), trk.track_id)

    ordered_tracks = sorted(tracks, key=_track_sort_key)
    prepared: list[tuple[Track, int, int, int, int, tuple[int, int, int], str, float, int]] = []
    for track in ordered_tracks:
        box = track.bbox
        x1 = max(0, min(width - 1, round(box.x1)))
        y1 = max(0, min(height - 1, round(box.y1)))
        x2 = max(0, min(width - 1, round(box.x2)))
        y2 = max(0, min(height - 1, round(box.y2)))
        if x2 <= x1 or y2 <= y1:
            continue

        bw, bh = x2 - x1, y2 - y1
        is_small = (
            label_stabilizer.resolve_is_small(track.track_id, bw, bh, res_scale)
            if label_stabilizer is not None
            else (bw < 48.0 * res_scale or bh < 32.0 * res_scale)
        )
        cls_id = _resolve_track_class_id(track, dominant_class_by_tid)
        color = _class_color_bgr(cls_id)
        cls_name = class_names.get(cls_id, "others") if cls_id is not None else "vehicle"

        if is_small:
            label = f"#{track.track_id}" if show_track_id else cls_name
            font_scale = 0.36 * res_scale * hud_font_boost
            font_thick = max(1, round(1.0 * res_scale))
            box_thick = max(1, round(1.2 * res_scale))
        else:
            label = f"{cls_name} #{track.track_id}" if show_track_id else cls_name
            font_scale = 0.45 * res_scale * hud_font_boost
            font_thick = max(1, round(1.3 * res_scale))
            box_thick = max(2, round(2.0 * res_scale))

        if show_conf and track.confidence is not None:
            label = f"{label} {track.confidence:.2f}"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick)
        prepared.append((track, x1, y1, x2, y2, color, label, font_scale, font_thick))

    for track, x1, y1, x2, y2, color, label, font_scale, font_thick in prepared:
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        pad_x = max(3, round(4 * res_scale))
        pad_y = max(2, round(3 * res_scale))
        pill_w = min(width - 2, tw + 2 * pad_x)
        pill_h = th + 2 * pad_y + max(0, baseline // 2)

        def _clamp_pill(px: int, py: int) -> tuple[int, int, int, int]:
            rx1 = max(0, min(max(0, width - pill_w), px))
            ry1 = max(0, min(max(0, height - pill_h), py))
            return (rx1, ry1, rx1 + pill_w, ry1 + pill_h)

        # Keep fixed semantic slot indices: 0=above, 1=inside top-left, 2=below.
        candidates = [
            _clamp_pill(x1, y1 - pill_h),
            _clamp_pill(x1 + 2, y1 + 2),
            _clamp_pill(x1, y2),
        ]
        if label_stabilizer is not None:
            chosen = label_stabilizer.choose_slot(
                track.track_id,
                step_cursor,
                candidates,
                occupied_rects,
                y1=y1,
                y2=y2,
                pill_h=pill_h,
                height=height,
                stride=stride,
            )
        else:
            fallback_order = candidates[1:] + [candidates[0]] if y1 - pill_h < 0 else candidates
            chosen = next(
                (cand for cand in fallback_order if not any(_overlap_fraction(cand, occ) > 0.35 for occ in occupied_rects)),
                fallback_order[0],
            )

        lx1, ly1, lx2, ly2 = chosen
        occupied_rects.append(chosen)
        cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), color, -1)
        text_color = _contrast_text_bgr(color)
        text_y = min(height - 2, ly2 - pad_y - max(0, baseline // 2))
        cv2.putText(
            canvas,
            label,
            (lx1 + pad_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thick,
            cv2.LINE_AA,
        )

    # Render translucent HUD banner last so it remains sharp and readable.
    _draw_translucent_rect(
        canvas,
        hx1,
        hy1,
        hx2,
        hy2,
        fill_bgr=(15, 18, 24),
        alpha=0.62,
        border_bgr=(95, 115, 145),
        border_thick=1,
    )
    cv2.putText(
        canvas,
        hud_line1,
        (hx1 + hud_pad_x, hy1 + hud_pad_y + h1),
        cv2.FONT_HERSHEY_SIMPLEX,
        hud_scale_1,
        (248, 250, 252),
        hud_thick_1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        hud_line2,
        (hx1 + hud_pad_x, hy1 + hud_pad_y + h1 + hud_gap + h2),
        cv2.FONT_HERSHEY_SIMPLEX,
        hud_scale_2,
        (203, 213, 225),
        hud_thick_2,
        cv2.LINE_AA,
    )
    return canvas


def _render_annotated_frame(
    frame_bgr: np.ndarray,
    raw_tracks: list[Track],
    *,
    orig_fid: int,
    effective_frames: int,
    step_cursor: int,
    stride: int,
    output_fps: float,
    tracker_label: str,
    class_names: dict[int, str],
    dominant_class_by_tid: dict[int, int],
    track_history: dict[int, deque[tuple[int, float, float]]],
    show_trajectories: bool,
    show_track_id: bool,
    show_conf: bool,
    conf: float | None,
    tracking_meta: dict[str, object] | None,
    show_ground_plane: bool,
    line_counter: _LineCrossingCounter | None,
    hud_font_boost: float = 1.0,
    ignored_regions: list[tuple[float, float, float, float]] | None = None,
    bbox_smoother: _DisplayBBoxSmoother | None = None,
    label_stabilizer: _LabelPlacementStabilizer | None = None,
) -> np.ndarray:
    """Shared frame compositor with ignore shading, display-only smoothing & hysteresis."""
    del output_fps
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]
    res_scale = max(0.65, min(1.8, height / 540.0))

    if ignored_regions:
        _draw_ignored_regions_overlay(canvas, ignored_regions, res_scale)
    if show_ground_plane:
        _draw_ground_plane_overlay(canvas, tracking_meta, res_scale)

    # Line-crossing counter always consumes unsmoothed track coordinates.
    if line_counter is not None:
        line_counter.update(raw_tracks, dominant_class_by_tid)

    if bbox_smoother is not None:
        display_tracks, smooth_areas = bbox_smoother.smooth_tracks(
            raw_tracks,
            step_cursor=step_cursor,
            stride=stride,
            width=width,
            height=height,
        )
    else:
        display_tracks = raw_tracks
        smooth_areas = None

    if show_trajectories:
        _update_and_draw_trajectories(
            canvas,
            display_tracks,
            track_history,
            dominant_class_by_tid,
            step_cursor=step_cursor,
            stride=stride,
            res_scale=res_scale,
        )
    if line_counter is not None:
        line_counter.draw(canvas, res_scale)

    return _draw_tracks_and_hud(
        canvas,
        display_tracks,
        orig_fid,
        effective_frames,
        tracker_label,
        class_names,
        dominant_class_by_tid,
        step_cursor=step_cursor,
        show_track_id=show_track_id,
        show_conf=show_conf,
        conf=conf,
        stride=stride,
        tracking_meta=tracking_meta,
        line_counter=line_counter,
        hud_font_boost=hud_font_boost,
        smooth_areas=smooth_areas,
        label_stabilizer=label_stabilizer,
    )


def _compute_track_health(
    tracks_per_step: list[list[Track]],
    orig_frame_ids: list[int],
    class_names: dict[int, str],
    output_fps: float,
) -> dict[str, object]:
    """Compute track stability, lifespan, fragmentation, and per-frame counts."""
    all_track_ids, dominant = _compute_dominant_classes(tracks_per_step)
    per_class_unique: Counter[int] = Counter(dominant.values())
    unknown_count = len(all_track_ids) - len(dominant)

    track_lengths: Counter[int] = Counter()
    total_timeline: list[int] = []
    per_class_timeline: dict[int, list[int]] = {cid: [] for cid in sorted(class_names)}

    peak_count = 0
    peak_fid = orig_frame_ids[0] if orig_frame_ids else 1

    for step_idx, tracks in enumerate(tracks_per_step):
        step_counts: Counter[int] = Counter()
        for trk in tracks:
            track_lengths[trk.track_id] += 1
            cid = _resolve_track_class_id(trk, dominant)
            if cid is not None:
                step_counts[cid] += 1
        active_now = len(tracks)
        total_timeline.append(active_now)
        if active_now > peak_count:
            peak_count = active_now
            peak_fid = orig_frame_ids[step_idx] if step_idx < len(orig_frame_ids) else step_idx + 1
        for cid in per_class_timeline:
            per_class_timeline[cid].append(step_counts[cid])

    num_tracks = len(all_track_ids)
    short_tracks = sum(1 for tid in all_track_ids if track_lengths[tid] < 5)
    short_pct = (100.0 * short_tracks / num_tracks) if num_tracks > 0 else 0.0
    avg_frames = (sum(track_lengths.values()) / num_tracks) if num_tracks > 0 else 0.0
    avg_sec = avg_frames / max(output_fps, 1e-6)

    return {
        "all_track_ids": all_track_ids,
        "dominant": dominant,
        "per_class_unique": per_class_unique,
        "unknown_count": unknown_count,
        "num_tracks": num_tracks,
        "short_tracks": short_tracks,
        "short_pct": short_pct,
        "avg_frames": avg_frames,
        "avg_sec": avg_sec,
        "peak_count": peak_count,
        "peak_fid": peak_fid,
        "total_timeline": total_timeline,
        "per_class_timeline": per_class_timeline,
    }


def _compute_stats_rows(
    *,
    tracker_choice: str,
    orig_frame_ids: list[int],
    tracks_per_step: list[list[Track]],
    class_names: dict[int, str],
    total_frames: int,
    frame_stride: int,
    orig_fps: float,
    output_fps: float,
    gpu_seconds: float,
    total_seconds: float,
    tracking_meta: dict[str, object] | None = None,
    line_counter: _LineCrossingCounter | None = None,
    health: dict[str, object] | None = None,
    ignored_summary: str | None = None,
) -> list[list[str]]:
    """Build summary statistics rows for ``gr.Dataframe``."""
    num_sampled = len(orig_frame_ids)
    gpu_fps = num_sampled / max(gpu_seconds, 1e-6)
    overall_fps = num_sampled / max(total_seconds, 1e-6)

    if health is None:
        health = _compute_track_health(tracks_per_step, orig_frame_ids, class_names, output_fps)

    per_class_unique: Counter[int] = health["per_class_unique"]  # type: ignore[assignment]
    unknown_count = int(health["unknown_count"])  # type: ignore[arg-type]
    num_tracks = int(health["num_tracks"])  # type: ignore[arg-type]
    short_tracks = int(health["short_tracks"])  # type: ignore[arg-type]
    short_pct = float(health["short_pct"])  # type: ignore[arg-type]
    avg_frames = float(health["avg_frames"])  # type: ignore[arg-type]
    avg_sec = float(health["avg_sec"])  # type: ignore[arg-type]
    peak_count = int(health["peak_count"])  # type: ignore[arg-type]
    peak_fid = int(health["peak_fid"])  # type: ignore[arg-type]

    processed_text = (
        f"{num_sampled} / {total_frames} frames (stride={frame_stride})"
        if frame_stride > 1
        else f"{num_sampled} frames"
    )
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
    if ignored_summary:
        rows.append(["Ignored Regions (UA-DETRAC)", ignored_summary])
    rows.extend(
        [
            ["Processed Frames", processed_text],
            ["Video Output FPS", fps_text],
            ["Avg GPU Inference Speed", f"{gpu_fps:.2f} FPS ({gpu_seconds:.2f}s GPU)"],
            ["Avg End-to-End Speed", f"{overall_fps:.2f} FPS ({total_seconds:.2f}s total)"],
            ["Total Unique Track IDs", str(num_tracks)],
            ["Avg Track Lifespan", f"{avg_frames:.1f} frames ({avg_sec:.2f}s)"],
            ["Short Fragment Tracks (< 5 frames)", f"{short_tracks} ({short_pct:.1f}%)"],
            ["Peak Simultaneous Vehicles", f"{peak_count} (at Frame {peak_fid})"],
        ]
    )
    for cls_id in sorted(class_names):
        rows.append([f"Unique Track IDs — {class_names[cls_id]}", str(per_class_unique[cls_id])])
    if unknown_count > 0:
        rows.append(["Unique Track IDs — unknown", str(unknown_count)])

    if line_counter is not None:
        rows.append(["Line Crossings (Total)", str(line_counter.total)])
        rows.append(
            [
                "Line Crossings (↓ Down / ↑ Up)",
                f"↓ {line_counter.down_total}  |  ↑ {line_counter.up_total}",
            ]
        )
        for cls_id in sorted(class_names):
            rows.append(
                [f"Crossed — {class_names[cls_id]}", str(line_counter.per_class[cls_id])]
            )
    return rows


def build_traffic_analytics_figure(
    orig_frame_ids: list[int],
    orig_fps: float,
    class_names: dict[int, str],
    health: dict[str, object],
    tracker_label: str,
) -> Figure:
    """Build thread-safe OOP Matplotlib analytics chart (timeline + class bar chart)."""
    fig = Figure(figsize=(10.5, 3.6), dpi=120)
    FigureCanvasAgg(fig)
    ax_time, ax_bar = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.85, 1.0]})

    times_sec = [fid / max(orig_fps, 1e-6) for fid in orig_frame_ids]
    total_timeline: list[int] = health["total_timeline"]  # type: ignore[assignment]
    per_class_timeline: dict[int, list[int]] = health["per_class_timeline"]  # type: ignore[assignment]
    per_class_unique: Counter[int] = health["per_class_unique"]  # type: ignore[assignment]

    if times_sec:
        ax_time.plot(
            times_sec,
            total_timeline,
            label="Tổng đang theo dõi",
            color="#0f172a",
            linewidth=2.0,
        )
        for cid in sorted(class_names):
            ax_time.plot(
                times_sec,
                per_class_timeline[cid],
                label=class_names[cid],
                color=_bgr_to_mpl_rgb(_class_color_bgr(cid)),
                linewidth=1.35,
                alpha=0.90,
            )
        max_active = max(total_timeline) if total_timeline else 1
        ax_time.set_ylim(0, max(2, max_active * 1.24))
        ax_time.legend(loc="upper right", fontsize=8, ncol=3, frameon=True, framealpha=0.85, edgecolor="none")
    ax_time.set_title(f"Lưu lượng phương tiện theo thời gian ({tracker_label})", fontsize=10, fontweight="bold")
    ax_time.set_xlabel("Thời gian (giây)", fontsize=9)
    ax_time.set_ylabel("Số xe / frame", fontsize=9)
    ax_time.grid(True, linestyle="--", alpha=0.25)
    ax_time.spines["top"].set_visible(False)
    ax_time.spines["right"].set_visible(False)

    cls_ids = sorted(class_names)
    labels = [class_names[cid] for cid in cls_ids]
    values = [int(per_class_unique[cid]) for cid in cls_ids]
    colors = [_bgr_to_mpl_rgb(_class_color_bgr(cid)) for cid in cls_ids]

    y_pos = np.arange(len(labels))
    bars = ax_bar.barh(y_pos, values, color=colors, height=0.55)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=9)
    ax_bar.invert_yaxis()
    max_val = max(values) if values else 1
    ax_bar.set_xlim(0, max(1, max_val * 1.22))
    for bar, val in zip(bars, values):
        ax_bar.text(
            val + max(0.15, max_val * 0.03),
            bar.get_y() + bar.get_height() * 0.5,
            str(val),
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#1e293b",
        )
    ax_bar.set_title("Phân bố Track ID duy nhất", fontsize=10, fontweight="bold")
    ax_bar.set_xlabel("Số Track ID", fontsize=9)
    ax_bar.grid(True, axis="x", linestyle="--", alpha=0.25)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def build_comparison_analytics_figure(
    orig_frame_ids: list[int],
    orig_fps: float,
    label_a: str,
    label_b: str,
    health_a: dict[str, object],
    health_b: dict[str, object],
) -> Figure:
    """Build thread-safe OOP Matplotlib chart comparing two trackers."""
    fig = Figure(figsize=(10.5, 3.6), dpi=120)
    FigureCanvasAgg(fig)
    ax_time, ax_bar = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.75, 1.0]})

    times_sec = [fid / max(orig_fps, 1e-6) for fid in orig_frame_ids]
    if times_sec:
        vals_time_a = list(health_a["total_timeline"])  # type: ignore[arg-type]
        vals_time_b = list(health_b["total_timeline"])  # type: ignore[arg-type]
        ax_time.plot(
            times_sec,
            vals_time_a,
            label=label_a,
            color="#2563eb",
            linewidth=2.0,
        )
        ax_time.plot(
            times_sec,
            vals_time_b,
            label=label_b,
            color="#ea580c",
            linewidth=1.8,
            linestyle="--",
        )
        max_t = max(vals_time_a + vals_time_b + [1])
        ax_time.set_ylim(bottom=max(0, min(vals_time_a + vals_time_b + [0]) - 2), top=max_t * 1.18)
        ax_time.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none")
    ax_time.set_title("Số phương tiện đang theo dõi theo thời gian", fontsize=10, fontweight="bold")
    ax_time.set_xlabel("Thời gian (giây)", fontsize=9)
    ax_time.set_ylabel("Active Tracks", fontsize=9)
    ax_time.grid(True, linestyle="--", alpha=0.25)
    ax_time.spines["top"].set_visible(False)
    ax_time.spines["right"].set_visible(False)

    categories = ["Tổng Track ID", "Track ngắn (<5f)"]
    vals_a = [int(health_a["num_tracks"]), int(health_a["short_tracks"])]  # type: ignore[arg-type]
    vals_b = [int(health_b["num_tracks"]), int(health_b["short_tracks"])]  # type: ignore[arg-type]
    x = np.arange(len(categories))
    bar_w = 0.34
    bars_a = ax_bar.bar(x - bar_w * 0.5, vals_a, width=bar_w, label=label_a, color="#2563eb")
    bars_b = ax_bar.bar(x + bar_w * 0.5, vals_b, width=bar_w, label=label_b, color="#ea580c")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(categories, fontsize=9)
    max_v = max(vals_a + vals_b + [1])
    ax_bar.set_ylim(0, max_v * 1.24)
    for bar in list(bars_a) + list(bars_b):
        h_val = int(bar.get_height())
        ax_bar.text(
            bar.get_x() + bar.get_width() * 0.5,
            h_val + max(0.2, max_v * 0.025),
            str(h_val),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1e293b",
        )
    ax_bar.set_title("Độ phân mảnh ID (thấp = ổn định)", fontsize=10, fontweight="bold")
    ax_bar.legend(loc="upper right", fontsize=8, frameon=False)
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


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
    show_conf: bool = False,
    conf: float | None = None,
    show_ground_plane: bool = False,
    enable_line_counter: bool = False,
    line_position: float = 0.60,
    ignored_regions_registry: dict[str, list[tuple[float, float, float, float]]] | None = None,
    mask_ignored_regions: bool = True,
    total_started_at: float,
    tracking_meta: dict[str, object] | None = None,
    progress_cb=None,
) -> tuple[str, list[list[str]], str, str, Figure]:
    """Render annotated H.264 MP4, MOT ``.txt``, detailed ``.csv``, and analytics chart."""
    orig_frame_ids: list[int] = infer_payload["orig_frame_ids"]  # type: ignore[assignment]
    width = int(infer_payload["width"])  # type: ignore[arg-type]
    height = int(infer_payload["height"])  # type: ignore[arg-type]
    orig_fps = float(infer_payload["fps"])  # type: ignore[arg-type]
    total_frames = int(infer_payload["total_frames"])  # type: ignore[arg-type]
    effective_frames = int(infer_payload.get("effective_frames", total_frames))  # type: ignore[arg-type]
    gpu_seconds = float(infer_payload["gpu_seconds"])  # type: ignore[arg-type]
    resolved_conf = float(conf if conf is not None else infer_payload.get("conf", DEFAULT_CONF))  # type: ignore[arg-type]

    stride = max(1, int(frame_stride))
    output_fps = max(1.0, orig_fps / stride)

    ignored_regions: list[tuple[float, float, float, float]] = []
    ignored_summary: str | None = None
    if mask_ignored_regions:
        reg = (
            ignored_regions_registry
            if ignored_regions_registry is not None
            else load_ignored_regions_registry()
        )
        seq_ignore, ignored_regions = resolve_video_ignored_regions(
            video_path, width, height, reg
        )
        if ignored_regions:
            tracks_per_step, dropped_ignored = filter_tracks_by_ignored_regions(
                tracks_per_step, ignored_regions, width, height, threshold=0.5
            )
            ignored_summary = (
                f"{seq_ignore} ({len(ignored_regions)} vùng · lọc {dropped_ignored} box)"
            )

    _cleanup_old_temp_runs()
    out_dir = _DEMO_TEMP_ROOT / uuid.uuid4().hex
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem or "tracked"
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem)[:48]
    output_video_path = out_dir / f"{safe_stem}_tracked_h264.mp4"
    output_mot_path = out_dir / f"{safe_stem}_mot.txt"
    output_csv_path = out_dir / f"{safe_stem}_details.csv"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot reopen video for rendering: {video_path}")

    proc = _open_ffmpeg_h264_writer(output_video_path, width, height, output_fps)
    traj_maxlen = max(8, min(36, int(round(output_fps * 1.2))))
    track_history: dict[int, deque[tuple[int, float, float]]] = defaultdict(
        lambda: deque(maxlen=traj_maxlen)
    )
    bbox_smoother = _DisplayBBoxSmoother()
    label_stabilizer = _LabelPlacementStabilizer()
    _, dominant_class_by_tid = _compute_dominant_classes(tracks_per_step)
    tracker_label = normalize_tracker_key(tracker_choice)
    line_counter = _LineCrossingCounter(height, line_position) if enable_line_counter else None
    total_steps = max(1, len(orig_frame_ids))

    try:
        target_set = set(orig_frame_ids)
        step_cursor = 0

        with (
            output_mot_path.open("w", encoding="utf-8", newline="") as mot_file,
            output_csv_path.open("w", encoding="utf-8", newline="") as csv_file,
        ):
            mot_writer = csv.writer(mot_file, lineterminator="\n")
            csv_writer = csv.writer(csv_file, lineterminator="\n")
            csv_writer.writerow(
                [
                    "frame_id",
                    "track_id",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "confidence",
                    "class_id",
                    "class_name",
                    "metadata_source",
                ]
            )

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

                # Write unsmoothed MOT + detailed CSV rows mapped back to 1-based video frame index.
                for trk in sorted(tracks, key=lambda item: item.track_id):
                    resolved_cls = _resolve_track_class_id(trk, dominant_class_by_tid)
                    mapped = Track(
                        frame_id=orig_fid,
                        track_id=trk.track_id,
                        bbox=trk.bbox,
                        confidence=trk.confidence,
                        class_id=resolved_cls,
                        metadata_source=trk.metadata_source,
                        source_detection_index=trk.source_detection_index,
                    )
                    mot_writer.writerow(mot_row(mapped))
                    cls_name = (
                        class_names.get(resolved_cls, "others")
                        if resolved_cls is not None
                        else "unknown"
                    )
                    csv_writer.writerow(
                        [
                            orig_fid,
                            trk.track_id,
                            round(trk.bbox.x1, 2),
                            round(trk.bbox.y1, 2),
                            round(trk.bbox.x2, 2),
                            round(trk.bbox.y2, 2),
                            round(float(trk.confidence), 4)
                            if trk.confidence is not None
                            else "",
                            resolved_cls if resolved_cls is not None else "",
                            cls_name,
                            trk.metadata_source,
                        ]
                    )

                annotated = _render_annotated_frame(
                    frame_bgr,
                    tracks,
                    orig_fid=orig_fid,
                    effective_frames=effective_frames,
                    step_cursor=step_cursor,
                    stride=stride,
                    output_fps=output_fps,
                    tracker_label=tracker_label,
                    class_names=class_names,
                    dominant_class_by_tid=dominant_class_by_tid,
                    track_history=track_history,
                    show_trajectories=show_trajectories,
                    show_track_id=show_track_id,
                    show_conf=show_conf,
                    conf=resolved_conf,
                    tracking_meta=tracking_meta,
                    show_ground_plane=show_ground_plane,
                    line_counter=line_counter,
                    ignored_regions=ignored_regions,
                    bbox_smoother=bbox_smoother,
                    label_stabilizer=label_stabilizer,
                )

                assert proc.stdin is not None
                proc.stdin.write(np.ascontiguousarray(annotated).tobytes())

                if progress_cb is not None and (step_cursor % 10 == 0 or step_cursor == total_steps):
                    progress_cb(step_cursor, total_steps)

        _finalize_ffmpeg_writer(proc)
    except BaseException:
        _abort_ffmpeg_writer(proc)
        raise
    finally:
        cap.release()

    total_seconds = time.perf_counter() - total_started_at
    health = _compute_track_health(tracks_per_step, orig_frame_ids, class_names, output_fps)
    stats_rows = _compute_stats_rows(
        tracker_choice=tracker_choice,
        orig_frame_ids=orig_frame_ids,
        tracks_per_step=tracks_per_step,
        class_names=class_names,
        total_frames=total_frames,
        frame_stride=stride,
        orig_fps=orig_fps,
        output_fps=output_fps,
        gpu_seconds=gpu_seconds,
        total_seconds=total_seconds,
        tracking_meta=tracking_meta,
        line_counter=line_counter,
        health=health,
        ignored_summary=ignored_summary,
    )
    analytics_fig = build_traffic_analytics_figure(
        orig_frame_ids,
        orig_fps,
        class_names,
        health,
        tracker_label,
    )
    return (
        str(output_video_path),
        stats_rows,
        str(output_mot_path),
        str(output_csv_path),
        analytics_fig,
    )


def render_side_by_side_comparison(
    video_path: str | Path,
    infer_payload: dict[str, object],
    tracks_a: list[list[Track]],
    tracks_b: list[list[Track]],
    class_names: dict[int, str],
    *,
    tracker_choice_a: str,
    tracker_choice_b: str,
    tracking_meta_a: dict[str, object] | None,
    tracking_meta_b: dict[str, object] | None,
    tracking_sec_a: float,
    tracking_sec_b: float,
    frame_stride: int,
    show_trajectories: bool,
    conf: float | None = None,
    ignored_regions_registry: dict[str, list[tuple[float, float, float, float]]] | None = None,
    mask_ignored_regions: bool = True,
    total_started_at: float,
    progress_cb=None,
) -> tuple[str, list[list[str]], Figure]:
    """Render synchronized side-by-side H.264 comparison video, table, and plot."""
    orig_frame_ids: list[int] = infer_payload["orig_frame_ids"]  # type: ignore[assignment]
    width = int(infer_payload["width"])  # type: ignore[arg-type]
    height = int(infer_payload["height"])  # type: ignore[arg-type]
    orig_fps = float(infer_payload["fps"])  # type: ignore[arg-type]
    effective_frames = int(infer_payload["effective_frames"])  # type: ignore[arg-type]
    gpu_seconds = float(infer_payload["gpu_seconds"])  # type: ignore[arg-type]
    resolved_conf = float(conf if conf is not None else infer_payload.get("conf", DEFAULT_CONF))  # type: ignore[arg-type]

    stride = max(1, int(frame_stride))
    output_fps = max(1.0, orig_fps / stride)

    ignored_regions: list[tuple[float, float, float, float]] = []
    seq_ignore: str | None = None
    dropped_a = 0
    dropped_b = 0
    if mask_ignored_regions:
        reg = (
            ignored_regions_registry
            if ignored_regions_registry is not None
            else load_ignored_regions_registry()
        )
        seq_ignore, ignored_regions = resolve_video_ignored_regions(
            video_path, width, height, reg
        )
        if ignored_regions:
            tracks_a, dropped_a = filter_tracks_by_ignored_regions(
                tracks_a, ignored_regions, width, height, threshold=0.5
            )
            tracks_b, dropped_b = filter_tracks_by_ignored_regions(
                tracks_b, ignored_regions, width, height, threshold=0.5
            )

    panel_w = max(2, (min(width, 640) // 2) * 2)
    panel_h = max(2, (int(round(height * panel_w / max(1, width))) // 2) * 2)
    divider_w = 4
    total_w = panel_w * 2 + divider_w

    _cleanup_old_temp_runs()
    out_dir = _DEMO_TEMP_ROOT / uuid.uuid4().hex
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem or "compare"
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem)[:40]
    label_a = normalize_tracker_key(tracker_choice_a)
    label_b = normalize_tracker_key(tracker_choice_b)
    output_video_path = out_dir / f"{safe_stem}_compare_{label_a}_vs_{label_b}_h264.mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot reopen video for comparison rendering: {video_path}")

    proc = _open_ffmpeg_h264_writer(output_video_path, total_w, panel_h, output_fps)
    traj_maxlen = max(8, min(36, int(round(output_fps * 1.2))))
    history_a: dict[int, deque[tuple[int, float, float]]] = defaultdict(
        lambda: deque(maxlen=traj_maxlen)
    )
    history_b: dict[int, deque[tuple[int, float, float]]] = defaultdict(
        lambda: deque(maxlen=traj_maxlen)
    )
    smoother_a = _DisplayBBoxSmoother()
    smoother_b = _DisplayBBoxSmoother()
    stab_a = _LabelPlacementStabilizer()
    stab_b = _LabelPlacementStabilizer()
    _, dom_a = _compute_dominant_classes(tracks_a)
    _, dom_b = _compute_dominant_classes(tracks_b)
    divider = np.full((panel_h, divider_w, 3), (20, 24, 32), dtype=np.uint8)
    total_steps = max(1, len(orig_frame_ids))

    try:
        target_set = set(orig_frame_ids)
        step_cursor = 0

        for idx in range(effective_frames):
            orig_fid = idx + 1
            if orig_fid not in target_set:
                if not cap.grab():
                    break
                continue

            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            if step_cursor >= len(tracks_a) or step_cursor >= len(tracks_b):
                break

            step_tracks_a = tracks_a[step_cursor]
            step_tracks_b = tracks_b[step_cursor]
            step_cursor += 1

            panel_a_full = _render_annotated_frame(
                frame_bgr,
                step_tracks_a,
                orig_fid=orig_fid,
                effective_frames=effective_frames,
                step_cursor=step_cursor,
                stride=stride,
                output_fps=output_fps,
                tracker_label=label_a,
                class_names=class_names,
                dominant_class_by_tid=dom_a,
                track_history=history_a,
                show_trajectories=show_trajectories,
                show_track_id=True,
                show_conf=False,
                conf=resolved_conf,
                tracking_meta=tracking_meta_a,
                show_ground_plane=False,
                line_counter=None,
                hud_font_boost=1.15,
                ignored_regions=ignored_regions,
                bbox_smoother=smoother_a,
                label_stabilizer=stab_a,
            )
            panel_b_full = _render_annotated_frame(
                frame_bgr,
                step_tracks_b,
                orig_fid=orig_fid,
                effective_frames=effective_frames,
                step_cursor=step_cursor,
                stride=stride,
                output_fps=output_fps,
                tracker_label=label_b,
                class_names=class_names,
                dominant_class_by_tid=dom_b,
                track_history=history_b,
                show_trajectories=show_trajectories,
                show_track_id=True,
                show_conf=False,
                conf=resolved_conf,
                tracking_meta=tracking_meta_b,
                show_ground_plane=False,
                line_counter=None,
                hud_font_boost=1.15,
                ignored_regions=ignored_regions,
                bbox_smoother=smoother_b,
                label_stabilizer=stab_b,
            )

            if panel_w != width or panel_h != height:
                panel_a = cv2.resize(panel_a_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
                panel_b = cv2.resize(panel_b_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            else:
                panel_a, panel_b = panel_a_full, panel_b_full

            combined = np.hstack((panel_a, divider, panel_b))
            assert proc.stdin is not None
            proc.stdin.write(np.ascontiguousarray(combined).tobytes())

            if progress_cb is not None and (step_cursor % 10 == 0 or step_cursor == total_steps):
                progress_cb(step_cursor, total_steps)

        _finalize_ffmpeg_writer(proc)
    except BaseException:
        _abort_ffmpeg_writer(proc)
        raise
    finally:
        cap.release()

    total_seconds = time.perf_counter() - total_started_at
    health_a = _compute_track_health(tracks_a, orig_frame_ids, class_names, output_fps)
    health_b = _compute_track_health(tracks_b, orig_frame_ids, class_names, output_fps)

    num_sampled = max(1, len(orig_frame_ids))
    fps_a = num_sampled / max(tracking_sec_a, 1e-6)
    fps_b = num_sampled / max(tracking_sec_b, 1e-6)
    gpu_fps = num_sampled / max(gpu_seconds, 1e-6)

    n_a = int(health_a["num_tracks"])  # type: ignore[arg-type]
    n_b = int(health_b["num_tracks"])  # type: ignore[arg-type]
    s_a = int(health_a["short_tracks"])  # type: ignore[arg-type]
    s_b = int(health_b["short_tracks"])  # type: ignore[arg-type]
    avg_a = float(health_a["avg_frames"])  # type: ignore[arg-type]
    avg_b = float(health_b["avg_frames"])  # type: ignore[arg-type]
    pk_a = int(health_a["peak_count"])  # type: ignore[arg-type]
    pk_b = int(health_b["peak_count"])  # type: ignore[arg-type]
    uniq_a: Counter[int] = health_a["per_class_unique"]  # type: ignore[assignment]
    uniq_b: Counter[int] = health_b["per_class_unique"]  # type: ignore[assignment]

    cmp_rows: list[list[str]] = [
        ["Thuật toán Tracking", label_a, label_b, "A - B"],
        ["Shared YOLO26-L GPU Pass", f"{gpu_fps:.2f} FPS ({gpu_seconds:.2f}s)", f"{gpu_fps:.2f} FPS (reused)", f"1 pass ({total_seconds:.1f}s E2E)"],
        ["Tracker CPU Speed", f"{fps_a:.1f} FPS ({tracking_sec_a:.2f}s)", f"{fps_b:.1f} FPS ({tracking_sec_b:.2f}s)", f"{fps_a - fps_b:+.1f} FPS"],
        ["Total Unique Track IDs", str(n_a), str(n_b), f"{n_a - n_b:+d}"],
        [
            "Short Fragment Tracks (< 5f)",
            f"{s_a} ({float(health_a['short_pct']):.1f}%)",  # type: ignore[arg-type]
            f"{s_b} ({float(health_b['short_pct']):.1f}%)",  # type: ignore[arg-type]
            f"{s_a - s_b:+d}",
        ],
        [
            "Avg Track Lifespan",
            f"{avg_a:.1f}f ({float(health_a['avg_sec']):.2f}s)",  # type: ignore[arg-type]
            f"{avg_b:.1f}f ({float(health_b['avg_sec']):.2f}s)",  # type: ignore[arg-type]
            f"{avg_a - avg_b:+.1f}f",
        ],
        ["Peak Simultaneous Vehicles", str(pk_a), str(pk_b), f"{pk_a - pk_b:+d}"],
    ]
    if ignored_regions:
        cmp_rows.append(
            [
                "Ignored Regions (UA-DETRAC)",
                f"{seq_ignore}: lọc {dropped_a} box",
                f"{seq_ignore}: lọc {dropped_b} box",
                f"{dropped_a - dropped_b:+d}",
            ]
        )
    for cid in sorted(class_names):
        va, vb = int(uniq_a[cid]), int(uniq_b[cid])
        cmp_rows.append([f"Unique IDs — {class_names[cid]}", str(va), str(vb), f"{va - vb:+d}"])

    cmp_fig = build_comparison_analytics_figure(
        orig_frame_ids,
        orig_fps,
        label_a,
        label_b,
        health_a,
        health_b,
    )
    return str(output_video_path), cmp_rows, cmp_fig
