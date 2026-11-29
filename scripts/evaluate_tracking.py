"""Bước 6: tính HOTA/CLEAR/Identity trên bundle đã prepared.

python scripts/evaluate_tracking.py --config configs/metrics.yaml --run-name metrics_001
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evaluate import evaluate_bundle


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/metrics.yaml"))
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    destination = evaluate_bundle(args.config, args.run_name)
    print(f"Metrics saved: {destination}")
    print((destination / "summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
