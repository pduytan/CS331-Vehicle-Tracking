"""Bundle ``demo_hf/`` with minimal ``src/tracking/`` and ``configs/`` for HF Spaces."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent

REQUIRED_CONFIGS = (
    Path("configs/data/classes.yaml"),
    Path("configs/deepsort.yaml"),
    Path("configs/ocsort.yaml"),
    Path("configs/frozen/deepsort/deepsort_frozen_for_test.yaml"),
    Path("configs/frozen/ocsort/ocsort_frozen_for_test.yaml"),
    Path("configs/frozen/ucmctrack/ucmctrack_frozen_for_test.yaml"),
)

DEMO_FILES = (
    "app.py",
    "pipeline.py",
    "ucmc_runner.py",
    "requirements.txt",
    "packages.txt",
    "README.md",
)


def create_space_bundle(
    output_dir: Path, *, include_weights: bool = False, force: bool = False
) -> Path:
    """Copy minimal inference-only files into ``output_dir`` ready to push to HF Space."""
    output_dir = output_dir.resolve()
    if output_dir in (DEMO_DIR, REPO_ROOT) or output_dir in REPO_ROOT.parents:
        raise ValueError(f"Refusing to write Space bundle into unsafe path: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not force:
            raise FileExistsError(f"Output directory must be empty or non-existent: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename in DEMO_FILES:
        src = DEMO_DIR / filename
        shutil.copy2(src, output_dir / filename)

    examples_src = DEMO_DIR / "examples"
    if examples_src.is_dir():
        shutil.copytree(examples_src, output_dir / "examples")

    for subdir in ("vendor", "calibration"):
        sub_src = DEMO_DIR / subdir
        if sub_src.is_dir():
            shutil.copytree(
                sub_src,
                output_dir / subdir,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

    if include_weights:
        weights_src = DEMO_DIR / "weights" / "best.pt"
        if not weights_src.is_file():
            raise FileNotFoundError(f"Weights not found: {weights_src}")
        (output_dir / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights_src, output_dir / "weights" / "best.pt")

    tracking_src = REPO_ROOT / "src" / "tracking"
    shutil.copytree(
        tracking_src,
        output_dir / "src" / "tracking",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    for rel_cfg in REQUIRED_CONFIGS:
        src = REPO_ROOT / rel_cfg
        dst = output_dir / rel_cfg
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Target directory to create the standalone Hugging Face Space bundle.",
    )
    parser.add_argument(
        "--include-weights",
        action="store_true",
        help="Also copy demo_hf/weights/best.pt into the Space bundle (requires Git LFS).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output directory if it already exists.",
    )
    args = parser.parse_args()
    bundle = create_space_bundle(
        args.output, include_weights=args.include_weights, force=args.force
    )
    print(f"Created Hugging Face Space bundle at: {bundle}")


if __name__ == "__main__":
    main()
