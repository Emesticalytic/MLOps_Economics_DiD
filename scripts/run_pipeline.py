"""CLI entry point for the World Bank MLOps pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from world_bank_mlops.pipeline import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the World Bank MLOps training pipeline.")
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Download fresh raw data from the World Bank API instead of using local cache.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA artifact generation.",
    )
    parser.add_argument(
        "--enable-mlflow",
        action="store_true",
        help="Enable MLflow tracking for this run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.enable_mlflow:
        import os

        os.environ["ENABLE_MLFLOW"] = "true"
    summary = run_training_pipeline(
        refresh_data=args.refresh_data,
        create_eda=not args.skip_eda,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
