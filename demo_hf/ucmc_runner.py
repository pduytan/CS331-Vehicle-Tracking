"""CPU-isolated UCMCTrack (E10 Tuned) runner and homography resolver for demo_hf.

Ports the exact GroundMapper, background LK+RANSAC GMC estimator, lifecycle
coasting fix, and isolated upstream UCMCTrack execution from the E10 codebase
without touching CUDA or creating any external dependency beyond ``demo_hf/``.
"""

from __future__ import annotations

from collections import defaultdict
import importlib
import json
from pathlib import Path
import re
import sys
import threading
import time
import types

import cv2
import numpy as np
import yaml

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for _path_str in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from tracking.types import BoundingBox, Track  # noqa: E402

DEFAULT_UCMC_CALIB_CHOICE = "Auto (theo tên video UA-DETRAC / Mặc định)"
GENERIC_UCMC_CALIB_CHOICE = "Generic Perspective (Video ngoài UA-DETRAC)"
UCMC_CALIB_CHOICES = [
    DEFAULT_UCMC_CALIB_CHOICE,
    GENERIC_UCMC_CALIB_CHOICE,
    "UA-DETRAC: MVI_40761 (Reviewed)",
    "UA-DETRAC: MVI_40762 (Reviewed)",
    "UA-DETRAC: MVI_40792 (Reviewed)",
    "UA-DETRAC: MVI_40853 (Reviewed)",
    "UA-DETRAC: MVI_40864 (Reviewed)",
    "UA-DETRAC: MVI_40905 (Reviewed)",
    "UA-DETRAC: MVI_39271 (Reviewed)",
    "UA-DETRAC: MVI_40701 (Reviewed)",
]

GENERIC_GROUND_POINTS: list[list[float]] = [
    [0.0, 0.0],
    [3.5, 0.0],
    [3.5, 12.0],
    [0.0, 12.0],
]

DEFAULT_UCMC_PARAMS: dict[str, object] = {
    "conf": 0.4,
    "high_score": 0.6,
    "a1": 40.0,
    "a2": 40.0,
    "wx": 10.0,
    "wy": 10.0,
    "vmax": 15.0,
    "max_age": 30,
    "fps": 25,
    "hp": True,
    "interpolation": False,
    "cmc": True,
    "stabilize": False,
    "preview_frames": 0,
    "boundary_sigma": 10.0,
    "horizon_margin_px": 0.0,
    "class_mode": "shared_vote",
    "fix_coasting": True,
}

IDENTITY_AFFINE = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)

# Upstream KalmanTracker uses a class-level ID counter (`KalmanTracker.count`).
_UCMC_LOCK = threading.Lock()
_UPSTREAM_PKG_NAME = "_demo_hf_vendor_ucmctrack"


def _load_upstream_ucmc():
    """Import vendored upstream UCMCTrack and KalmanTracker in an isolated pkg."""
    tracker_dir = (DEMO_DIR / "vendor" / "ucmctrack" / "tracker").resolve()
    if not tracker_dir.is_dir():
        raise FileNotFoundError(
            f"Missing vendored UCMCTrack tracker directory: {tracker_dir}"
        )
    if _UPSTREAM_PKG_NAME not in sys.modules:
        pkg = types.ModuleType(_UPSTREAM_PKG_NAME)
        pkg.__path__ = [str(tracker_dir)]
        sys.modules[_UPSTREAM_PKG_NAME] = pkg
    ucmc_mod = importlib.import_module(f"{_UPSTREAM_PKG_NAME}.ucmc")
    kalman_mod = importlib.import_module(f"{_UPSTREAM_PKG_NAME}.kalman")
    return ucmc_mod.UCMCTrack, kalman_mod.KalmanTracker


def load_default_ucmc_config(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Load E10 frozen UCMCTrack parameters with safe built-in defaults."""
    cfg = dict(DEFAULT_UCMC_PARAMS)
    frozen_path = (
        repo_root
        / "configs"
        / "frozen"
        / "ucmctrack"
        / "ucmctrack_frozen_for_test.yaml"
    )
    if frozen_path.is_file():
        doc = yaml.safe_load(frozen_path.read_text(encoding="utf-8-sig")) or {}
        params = (doc.get("tracking") or {}).get("parameters") or {}
        if isinstance(params, dict):
            cfg.update(params)
    return cfg


def load_ucmc_calibration_registry(
    demo_dir: Path = DEMO_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """Load the bundled 100/100 reviewed UA-DETRAC homography registry."""
    candidates = (
        demo_dir / "calibration" / "registry_reviewed_h100_4f0dde18.json",
        repo_root
        / "configs"
        / "calibration"
        / "ucmctrack"
        / "registry_reviewed_h100_4f0dde18.json",
    )
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {"schema_version": 1, "sequences": {}}


class GroundMapper:
    """Map bbox bottom centers with the E10 ground-plane & uncertainty model."""

    def __init__(self, ground_to_image, road_points=None):
        self.A = np.asarray(ground_to_image, dtype=float)
        if self.A.shape != (3, 3) or not np.isfinite(self.A).all():
            raise ValueError("A_ground_to_image must be finite 3x3")
        try:
            self.H = np.linalg.inv(self.A)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular A_ground_to_image") from exc

        line = self.H[2].copy()
        norm = np.hypot(line[0], line[1])
        if road_points is not None and len(road_points):
            reference = np.r_[np.mean(road_points, axis=0), 1.0]
        elif abs(self.A[2, 2]) > 1e-12:
            reference = self.A[:, 2] / self.A[2, 2]
        else:
            reference = np.zeros(3)
        side = np.sign(line @ reference)
        if norm < 1e-12 or side == 0:
            self.horizon = None
        else:
            self.horizon = line * side / norm

    def horizon_distance(self, u: float, v: float) -> float:
        """Signed pixel distance to the horizon; inf for an affine map."""
        if self.horizon is None:
            return float(np.inf)
        return float(self.horizon @ [u, v, 1.0])

    def uv2xy(self, uv, covariance):
        """Propagate image covariance with the inverse-homography Jacobian."""
        projected = self.H @ np.r_[np.asarray(uv, dtype=float).reshape(2), 1.0]
        if not np.isfinite(projected).all() or abs(projected[2]) < 1e-12:
            raise ValueError("Ground projection is at infinity")
        position = projected[:2] / projected[2]
        jacobian = (
            self.H[:2, :2] - position[:, None] * self.H[2, :2]
        ) / projected[2]
        propagated = jacobian @ covariance @ jacobian.T
        if not np.isfinite(propagated).all():
            raise ValueError("Nonfinite mapped covariance")
        return position.reshape(2, 1), propagated

    def xy2uv(self, x: float, y: float) -> tuple[float, float]:
        """Project a ground point to the source image."""
        point = self.A @ [x, y, 1.0]
        if not np.isfinite(point).all() or abs(point[2]) < 1e-12:
            raise ValueError("Image projection is at infinity")
        return float(point[0] / point[2]), float(point[1] / point[2])

    def mapto(
        self,
        bbox,
        image_size=None,
        boundary_sigma: float = 0.0,
        horizon_margin: float = 0.0,
    ):
        """Convert image xywh box + covariance to ground-plane measurement."""
        x, y, w, h = bbox
        covariance = np.diag(
            [np.clip(0.05 * h, 2, 13) ** 2, np.clip(0.05 * h, 2, 10) ** 2]
        )
        if boundary_sigma:
            if not np.isfinite(boundary_sigma) or boundary_sigma < 0:
                raise ValueError(
                    "boundary_sigma must be finite and nonnegative"
                )
            if image_size is None:
                raise ValueError("Boundary noise requires image_size")
            width, height = image_size
            if x <= 2 or x + w >= width - 2:
                covariance[0, 0] = max(covariance[0, 0], boundary_sigma**2)
            if y + h >= height - 2:
                covariance[1, 1] = max(covariance[1, 1], boundary_sigma**2)
        foot = np.array([x + w / 2.0, y + h], dtype=float)
        if horizon_margin:
            if not np.isfinite(horizon_margin) or horizon_margin < 0:
                raise ValueError(
                    "horizon_margin must be finite and nonnegative"
                )
            shortfall = horizon_margin - self.horizon_distance(*foot)
            if shortfall > 0:
                normal = self.horizon[:2]
                foot = foot + shortfall * normal
                covariance = covariance + shortfall**2 * np.outer(
                    normal, normal
                )
        return self.uv2xy(foot, covariance)


def foreground_mask(shape, boxes):
    """Exclude all detected vehicle boxes from background feature extraction."""
    height, width = shape[:2]
    mask = np.full((height, width), 255, np.uint8)
    for x, y, w, h in boxes:
        left = max(0, min(width, int(np.floor(x))))
        top = max(0, min(height, int(np.floor(y))))
        right = max(0, min(width, int(np.ceil(x + w))))
        bottom = max(0, min(height, int(np.ceil(y + h))))
        mask[top:bottom, left:right] = 0
    return mask


def estimate_affine(previous, current, previous_boxes=(), current_boxes=()):
    """Estimate partial affine previous->current motion on background pixels."""
    if previous.shape != current.shape:
        raise ValueError("Camera motion images have different dimensions")
    previous_gray = (
        previous
        if previous.ndim == 2
        else cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    )
    current_gray = (
        current
        if current.ndim == 2
        else cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    )
    points = cv2.goodFeaturesToTrack(
        previous_gray,
        1500,
        0.01,
        8,
        mask=foreground_mask(previous_gray.shape, previous_boxes),
    )
    if points is None or len(points) < 4:
        return IDENTITY_AFFINE.copy(), "insufficient_background_features"
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray, current_gray, points, None, winSize=(21, 21), maxLevel=3
    )
    if moved is None or status is None:
        return IDENTITY_AFFINE.copy(), "optical_flow_failed"
    source, target = points.reshape(-1, 2), moved.reshape(-1, 2)
    height, width = current_gray.shape
    keep = status.ravel().astype(bool) & np.isfinite(target).all(axis=1)
    keep &= (
        (target[:, 0] >= 0)
        & (target[:, 0] < width)
        & (target[:, 1] >= 0)
        & (target[:, 1] < height)
    )
    indices = np.flatnonzero(keep)
    xy = np.floor(target[indices]).astype(int)
    keep[indices] &= (
        foreground_mask(current_gray.shape, current_boxes)[xy[:, 1], xy[:, 0]] > 0
    )
    if keep.sum() < 4:
        return IDENTITY_AFFINE.copy(), "insufficient_tracked_features"
    affine, inliers = cv2.estimateAffinePartial2D(
        source[keep],
        target[keep],
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
    )
    if (
        affine is None
        or not np.isfinite(affine).all()
        or inliers is None
        or inliers.sum() < 3
    ):
        return IDENTITY_AFFINE.copy(), "ransac_failed"
    return affine, None


def _update_tracker(tracker, detections, frame_id: int, fix_coasting: bool = False):
    """Preserve upstream matching; expire unmatched confirmed tracks on empty frames."""
    tracker.update(detections, frame_id)
    if not fix_coasting:
        return
    for track in tracker.trackers:
        if track.detidx < 0 and track.status.name == "Confirmed":
            track.status = type(track.status).Coasted
    tracker.trackers = [
        track
        for track in tracker.trackers
        if not (track.status.name == "Coasted" and track.death_count >= tracker.max_age)
    ]
    tracker.update_status(detections)


class _CMCProvider:
    def __init__(
        self,
        mapper: GroundMapper,
        transforms: np.ndarray | None,
        *,
        safe_fallback: bool = False,
    ):
        self.mapper = mapper
        self.transforms = transforms
        self.safe_fallback = safe_fallback

    def cmc(self, x: float, y: float, w: float, h: float, frame_id: int) -> tuple[float, float]:
        """Forward image-box camera motion compensation on the ground plane."""
        if self.transforms is None or frame_id >= len(self.transforms):
            return float(x), float(y)
        try:
            u, v = self.mapper.xy2uv(x, y)
            affine = self.transforms[frame_id]
            center = affine[:, :2] @ [u, v - h / 2.0] + affine[:, 2]
            wh = affine[:, :2] @ [w, h]
            position, _ = self.mapper.uv2xy(
                [center[0], center[1] + wh[1] / 2.0], np.eye(2)
            )
            return float(position[0, 0]), float(position[1, 0])
        except ValueError:
            if self.safe_fallback:
                return float(x), float(y)
            raise


def _build_generic_homography(width: int, height: int) -> tuple[np.ndarray, list[list[float]]]:
    """Construct a well-conditioned perspective trapezoid with horizon at y=-0.20*H."""
    w_f, h_f = float(width), float(height)
    img_pts = np.array(
        [
            [0.40 * w_f, 0.35 * h_f],
            [0.60 * w_f, 0.35 * h_f],
            [0.70 * w_f, 0.90 * h_f],
            [0.30 * w_f, 0.90 * h_f],
        ],
        dtype=np.float32,
    )
    gnd_pts = np.array(GENERIC_GROUND_POINTS, dtype=np.float32)
    mat_a = cv2.getPerspectiveTransform(gnd_pts, img_pts).astype(float)
    return mat_a, img_pts.astype(float).tolist()


def resolve_demo_homography(
    video_path: str | Path | None,
    width: int,
    height: int,
    calib_choice: str,
    registry: dict,
) -> tuple[np.ndarray, list[list[float]] | None, dict[str, object]]:
    """Resolve exact reviewed UA-DETRAC calibration or a safe generic fallback."""
    sequences = registry.get("sequences") or {}
    matched_seq: str | None = None
    source_mode = "auto"

    if calib_choice.startswith("UA-DETRAC:"):
        m = re.search(r"(MVI_\d+)", calib_choice, flags=re.IGNORECASE)
        if m:
            matched_seq = m.group(1).upper()
            source_mode = "preset"
    elif calib_choice == DEFAULT_UCMC_CALIB_CHOICE and video_path is not None:
        m = re.search(r"(MVI_\d+)", Path(video_path).stem, flags=re.IGNORECASE)
        if m:
            matched_seq = m.group(1).upper()
            source_mode = "auto"

    if matched_seq and matched_seq in sequences:
        entry = (
            (sequences[matched_seq].get("methods") or {}).get("homography") or {}
        )
        if entry.get("status") == "reviewed" and "A_ground_to_image" in entry:
            mat_a = np.asarray(entry["A_ground_to_image"], dtype=float)
            orig_size = entry.get("image_size") or [width, height]
            orig_w, orig_h = int(orig_size[0]), int(orig_size[1])
            raw_img_pts = entry.get("image_points")
            img_pts = (
                [[float(px), float(py)] for px, py in raw_img_pts]
                if raw_img_pts is not None
                else None
            )
            raw_gnd_pts = entry.get("ground_points")
            gnd_pts = (
                [[float(gx), float(gy)] for gx, gy in raw_gnd_pts]
                if raw_gnd_pts is not None
                else None
            )

            is_exact_res = orig_w == int(width) and orig_h == int(height)
            if not is_exact_res and orig_w > 0 and orig_h > 0:
                sx = float(width) / float(orig_w)
                sy = float(height) / float(orig_h)
                mat_a = np.diag([sx, sy, 1.0]) @ mat_a
                if img_pts is not None:
                    img_pts = [[float(px) * sx, float(py) * sy] for px, py in img_pts]

            is_exact_match = source_mode == "auto" and is_exact_res
            warning = None
            if not is_exact_res:
                warning = (
                    f"Video kích thước {width}x{height} khác chuẩn {orig_w}x{orig_h} của "
                    f"{matched_seq}; ma trận homography đã được scale tự động theo tỷ lệ khung hình."
                )
            elif source_mode == "preset":
                filename_m = (
                    re.search(r"(MVI_\d+)", Path(video_path).stem, flags=re.IGNORECASE)
                    if video_path is not None
                    else None
                )
                if not filename_m or filename_m.group(1).upper() != matched_seq:
                    warning = (
                        f"Đang áp dụng thủ công camera UA-DETRAC {matched_seq} lên video "
                        "có tên khác. Hãy đảm bảo góc máy tương đồng để UCMCTrack đạt độ chính xác tốt nhất."
                    )
            return (
                mat_a,
                img_pts,
                {
                    "sequence": matched_seq,
                    "source": source_mode,
                    "is_fallback": False,
                    "is_exact_match": is_exact_match,
                    "warning": warning,
                    "A_ground_to_image": [[float(v) for v in row] for row in mat_a.tolist()],
                    "image_points": img_pts,
                    "ground_points": gnd_pts,
                    "short_label": str(matched_seq),
                },
            )

    mat_a, img_pts = _build_generic_homography(width, height)
    warning = (
        "Video không khớp tên sequence UA-DETRAC trong bộ calibration 100 camera; "
        "UCMCTrack đang dùng ma trận homography phối cảnh mặc định (generic fallback). "
        "Kết quả trên video ngoài UA-DETRAC có thể kém ổn định hơn so với camera đã hiệu chỉnh."
    )
    return (
        mat_a,
        img_pts,
        {
            "sequence": None,
            "source": "generic_fallback",
            "is_fallback": True,
            "is_exact_match": False,
            "warning": warning,
            "A_ground_to_image": [[float(v) for v in row] for row in mat_a.tolist()],
            "image_points": img_pts,
            "ground_points": [list(pt) for pt in GENERIC_GROUND_POINTS],
            "short_label": "Generic",
        },
    )


def _estimate_demo_gmc_transforms(
    video_path: str | Path,
    orig_frame_ids: list[int],
    detections_per_frame: list[list[tuple[float, float, float, float, float, int]]],
    effective_frames: int,
) -> np.ndarray:
    """Compute sequential background LK+RANSAC affine transforms on CPU."""
    transforms = np.repeat(IDENTITY_AFFINE[None], len(orig_frame_ids) + 1, axis=0)
    if len(orig_frame_ids) <= 1:
        return transforms

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return transforms

    target_set = set(orig_frame_ids)
    step_cursor = 0
    prev_gray = None
    prev_boxes: list[tuple[float, float, float, float]] = []

    try:
        cv2.setRNGSeed(42)
        for idx in range(effective_frames):
            orig_fid = idx + 1
            if orig_fid not in target_set:
                if not cap.grab():
                    break
                continue

            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            if step_cursor >= len(detections_per_frame):
                break

            step_cursor += 1
            cur_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            raw_boxes = detections_per_frame[step_cursor - 1]
            cur_boxes = [
                (x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2, _, _ in raw_boxes
            ]
            if prev_gray is not None:
                affine, _ = estimate_affine(
                    prev_gray, cur_gray, prev_boxes, cur_boxes
                )
                transforms[step_cursor] = affine
            prev_gray = cur_gray
            prev_boxes = cur_boxes
    finally:
        cap.release()

    return transforms


def run_ucmc_tracking_cpu(
    video_path: str | Path | None,
    infer_payload: dict[str, object],
    conf: float,
    base_ucmc_config: dict[str, object] | None = None,
    *,
    use_cmc: bool = True,
    calib_choice: str = DEFAULT_UCMC_CALIB_CHOICE,
    registry: dict | None = None,
) -> tuple[list[list[Track]], float, dict[str, object]]:
    """Run UCMCTrack E10 on CPU with request-isolated state and homography."""
    cfg = dict(DEFAULT_UCMC_PARAMS)
    if base_ucmc_config:
        cfg.update(base_ucmc_config)
    if registry is None:
        registry = load_ucmc_calibration_registry()

    detections_per_frame: list[
        list[tuple[float, float, float, float, float, int]]
    ] = infer_payload["detections_per_frame"]  # type: ignore[assignment]
    orig_frame_ids: list[int] = infer_payload["orig_frame_ids"]  # type: ignore[assignment]
    width = int(infer_payload["width"])  # type: ignore[arg-type]
    height = int(infer_payload["height"])  # type: ignore[arg-type]
    orig_fps = float(infer_payload["fps"])  # type: ignore[arg-type]
    effective_frames = int(infer_payload["effective_frames"])  # type: ignore[arg-type]

    stride = int(infer_payload.get("frame_stride") or 0)
    if stride <= 0:
        stride = (
            max(1, int(orig_frame_ids[1]) - int(orig_frame_ids[0]))
            if len(orig_frame_ids) >= 2
            else 1
        )
    effective_fps = max(1.0, orig_fps / stride)
    base_max_age = int(cfg["max_age"])
    max_age = (
        base_max_age
        if stride == 1
        else max(5, int(round(base_max_age / stride)))
    )

    t0 = time.perf_counter()

    mat_a, img_pts, calib_info = resolve_demo_homography(
        video_path, width, height, calib_choice, registry
    )
    mapper = GroundMapper(mat_a, img_pts)

    effective_use_cmc = bool(
        use_cmc and video_path is not None and Path(video_path).is_file()
    )
    transforms = (
        _estimate_demo_gmc_transforms(
            video_path,  # type: ignore[arg-type]
            orig_frame_ids,
            detections_per_frame,
            effective_frames,
        )
        if effective_use_cmc
        else None
    )

    ucmc_cls, kalman_cls = _load_upstream_ucmc()
    provider = _CMCProvider(
        mapper,
        transforms,
        safe_fallback=not bool(calib_info["is_exact_match"]),
    )

    boundary_sigma = float(cfg["boundary_sigma"])
    horizon_margin_px = float(cfg["horizon_margin_px"])
    fix_coasting = bool(cfg["fix_coasting"])
    hp_enabled = bool(cfg["hp"])
    conf_floor = max(0.0, float(conf) - 1e-9)

    raw_records: list[tuple[int, int, int, float, float, float, float, float]] = []
    histories: dict[
        int, dict[int, tuple[int, int, int, float, float, float, float, float]]
    ] = {}
    activated: set[int] = set()
    class_votes: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

    with _UCMC_LOCK:
        kalman_cls.count = 1
        tracker = ucmc_cls(
            float(cfg["a1"]),
            float(cfg["a2"]),
            float(cfg["wx"]),
            float(cfg["wy"]),
            float(cfg["vmax"]),
            max_age,
            effective_fps,
            "UA-DETRAC",
            float(cfg["high_score"]),
            effective_use_cmc,
            provider,
        )

        for step_id, raw_boxes in enumerate(detections_per_frame, start=1):
            dets = []
            for det_idx, (x1, y1, x2, y2, d_conf, cls_id) in enumerate(raw_boxes, start=1):
                if float(d_conf) < conf_floor:
                    continue
                bw, bh = float(x2 - x1), float(y2 - y1)
                if bw <= 0.0 or bh <= 0.0:
                    continue
                xywh = (float(x1), float(y1), bw, bh)
                try:
                    y_gnd, r_gnd = mapper.mapto(
                        xywh,
                        (width, height),
                        boundary_sigma,
                        horizon_margin_px,
                    )
                except ValueError:
                    if calib_info["is_exact_match"]:
                        raise
                    try:
                        y_gnd, r_gnd = mapper.mapto(
                            xywh,
                            (width, height),
                            boundary_sigma,
                            max(horizon_margin_px, 10.0),
                        )
                    except ValueError:
                        continue

                det_obj = types.SimpleNamespace(
                    id=det_idx,
                    conf=max(0.0, min(1.0, float(d_conf))),
                    bb_left=float(x1),
                    bb_top=float(y1),
                    bb_width=bw,
                    bb_height=bh,
                    track_id=0,
                    class_id=int(cls_id),
                    y=y_gnd,
                    R=r_gnd,
                )
                dets.append(det_obj)

            _update_tracker(tracker, dets, step_id, fix_coasting=fix_coasting)

            for trk in tracker.trackers:
                if 0 <= trk.detidx < len(dets):
                    d = dets[trk.detidx]
                    class_votes[int(trk.id)][int(d.class_id)] += float(d.conf)

            for tidx in tracker.confirmed_idx:
                trk = tracker.trackers[tidx]
                if not 0 <= trk.detidx < len(dets):
                    continue
                d = dets[trk.detidx]
                tid = int(trk.id)
                activated.add(tid)
                if not hp_enabled:
                    raw_records.append(
                        (
                            step_id,
                            tid,
                            int(d.class_id),
                            d.bb_left,
                            d.bb_top,
                            d.bb_width,
                            d.bb_height,
                            d.conf,
                        )
                    )

            if hp_enabled:
                for tidx in tracker.tentative_idx + tracker.confirmed_idx:
                    trk = tracker.trackers[tidx]
                    if 0 <= trk.detidx < len(dets):
                        d = dets[trk.detidx]
                        tid = int(trk.id)
                        histories.setdefault(tid, {})[step_id] = (
                            step_id,
                            tid,
                            int(d.class_id),
                            d.bb_left,
                            d.bb_top,
                            d.bb_width,
                            d.bb_height,
                            d.conf,
                        )

    voted_classes: dict[int, int] = {
        tid: min(votes.items(), key=lambda item: (-item[1], item[0]))[0]
        for tid, votes in class_votes.items()
        if votes
    }

    records = (
        [
            rec
            for tid in sorted(activated)
            for rec in histories.get(tid, {}).values()
        ]
        if hp_enabled
        else raw_records
    )

    tracks_per_step: list[list[Track]] = [[] for _ in range(len(detections_per_frame))]
    for step_id, tid, cls_id, x, y, w, h, d_conf in records:
        resolved_cls = voted_classes.get(tid, cls_id)
        tracks_per_step[step_id - 1].append(
            Track(
                frame_id=step_id,
                track_id=tid,
                bbox=BoundingBox(x, y, x + w, y + h),
                confidence=d_conf,
                class_id=resolved_cls,
                metadata_source="matched_detection",
            )
        )
    for step_tracks in tracks_per_step:
        step_tracks.sort(key=lambda trk: trk.track_id)

    tracking_seconds = time.perf_counter() - t0
    cmc_tag = "CMC: ON" if effective_use_cmc else "CMC: OFF"
    if calib_info["is_fallback"]:
        display_label = f"Generic Perspective Fallback ({cmc_tag})"
    else:
        display_label = f"Reviewed UA-DETRAC: {calib_info['sequence']} ({cmc_tag})"

    calib_info["use_cmc"] = effective_use_cmc
    calib_info["display"] = display_label
    return tracks_per_step, tracking_seconds, calib_info
