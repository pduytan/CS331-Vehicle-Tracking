"""Chọn tracker qua cấu hình; không khởi tạo backend khi chỉ đọc YAML."""

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .deepsort_adapter import DeepSortAdapter, DeepSortConfig, load_deepsort_config
from .ocsort_adapter import OCSortAdapter, OCSortConfig, UPSTREAM_COMMIT, load_ocsort_config


@dataclass(frozen=True)
class TrackerSpec:
    """Thông tin đã validate, tách bước đọc cấu hình khỏi bước tạo backend."""

    algorithm: str
    config: DeepSortConfig | OCSortConfig

    @property
    def output_policy(self) -> str:
        return "confirmed_matched_detection" if self.algorithm == "DeepSORT" else "native_ocsort"

    @property
    def score_source(self) -> str:
        return ("matched_detection_confidence_not_calibrated_track_probability"
                if self.algorithm == "DeepSORT"
                else "verified_detection_observation_confidence_else_unknown")


def load_tracker_spec(config_path: str | Path, project_root: str | Path | None = None) -> TrackerSpec:
    """Tên thuật toán phải khớp chính xác; không âm thầm fallback sang DeepSORT."""
    import yaml

    root = (Path(project_root) if project_root is not None
            else Path(__file__).resolve().parents[2]).resolve()
    path = Path(config_path).expanduser()
    path = (path if path.is_absolute() else root / path).resolve()
    document = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    section = document.get("tracking") if isinstance(document, dict) else None
    if not isinstance(section, dict):
        raise ValueError("tracking must be a mapping")
    algorithm = section.get("algorithm")
    if algorithm == "DeepSORT":
        return TrackerSpec(algorithm, load_deepsort_config(path, root))
    if algorithm == "OC-SORT":
        return TrackerSpec(algorithm, load_ocsort_config(path, root))
    raise ValueError(f"Unsupported tracking.algorithm: {algorithm!r}; choose DeepSORT or OC-SORT")


def create_tracker(spec: TrackerSpec) -> DeepSortAdapter | OCSortAdapter:
    """Một lần gọi tạo một adapter mới; sequence chạy tuần tự, không chia sẻ ID."""
    if spec.algorithm == "DeepSORT" and isinstance(spec.config, DeepSortConfig):
        return DeepSortAdapter(spec.config)
    if spec.algorithm == "OC-SORT" and isinstance(spec.config, OCSortConfig):
        return OCSortAdapter(spec.config)
    raise ValueError("TrackerSpec algorithm/config mismatch")


def tracker_runtime_info(spec: TrackerSpec) -> tuple[dict, dict]:
    """Ghi nhận backend và package đang dùng, không yêu cầu package tracker khác.

    OC-SORT chọn LAP khi import được, SciPy nếu không. Solver có thể không cần
    gọi trên frame ghép được ngay bằng IoU; đây là nhánh runtime, không phải log
    từng phép matching. Không thay hàm association trong code upstream.
    """
    packages = ["numpy", "scipy", "opencv-python", "PyYAML"]
    info = {"algorithm": spec.algorithm, "class_mode": "class_agnostic"}
    if spec.algorithm == "DeepSORT":
        info.update(implementation="deep-sort-realtime")
        packages += ["deep-sort-realtime", "torch", "torchvision"]
    else:
        info.update(implementation="noahcao/OC_SORT", upstream_commit=UPSTREAM_COMMIT,
                    backend_module="tracking._vendor.ocsort.ocsort",
                    metadata_extension="tracking.ocsort_metadata.ObservedOCSort",
                    association_solver_selection="upstream_auto_lap_else_scipy",
                    association_solver_reporting="runtime_branch_not_per_match_trace")
        packages += ["filterpy"]
        try:
            import lap
        except ImportError:
            info["association_solver"] = "scipy.optimize.linear_sum_assignment"
        else:
            info["association_solver"] = "lap.lapjv"
            # Cả distribution lap và lapx có thể cung cấp module lap.
            for distribution in ("lap", "lapx"):
                try:
                    version(distribution)
                except PackageNotFoundError:
                    continue
                packages.append(distribution)
                break
            info["lap_module_version"] = getattr(lap, "__version__", None)
    return info, {package: version(package) for package in packages}
