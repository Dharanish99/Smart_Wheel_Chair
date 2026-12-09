"""Extract engineered geometric features from raw hand-landmark CSV data."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from smart_wheelchair.config import Settings
from smart_wheelchair.data import build_engineered_dataset
from smart_wheelchair.features import create_engineered_features

__all__ = ["create_engineered_features", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute 45 wrist/fingertip/angle features from landmark CSV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input raw landmark CSV (default: data_collection/landmark_data.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output engineered CSV path (default: data_collection/engineered_data.csv).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Read from the checked-in synthetic sample dataset (data/sample_landmarks.csv).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
        input_csv = (
            settings.sample_landmarks_path
            if args.demo
            else (args.input if args.input is not None else settings.raw_landmarks_path)
        )
        output_csv = (
            args.output if args.output is not None else settings.engineered_features_path
        )

        print("Engineering advanced features...")
        engineered_df = build_engineered_dataset(input_csv, output_csv)
        print(
            f"Saved {len(engineered_df)} samples ({engineered_df.shape[1] - 1} features) "
            f"to {output_csv}"
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
