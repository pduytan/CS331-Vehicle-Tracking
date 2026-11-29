"""Chuẩn bị một sequence, chưa tính metrics hoặc cài TrackEval.

    .venv/Scripts/python.exe scripts/prepare_evaluation.py --config configs/evaluation.yaml --run-name val_001
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from evaluation import prepare_evaluation


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation.yaml"))
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    result = prepare_evaluation(args.config, args.run_name)
    print(f"Prepared evaluation inputs: {result}")
    print("No metrics calculated. Step 6 must use evaluated_frames.csv.")


if __name__ == "__main__":
    main()
