"""Experimental CNN tensor preprocessing helper for 21x3 hand landmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from smart_wheelchair.cnn_preprocess import prepare_cnn_dataset
from smart_wheelchair.config import Settings

__all__ = ["prepare_cnn_dataset", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare (samples, 21, 3, 1) tensors and one-hot labels for CNN experiments."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input raw landmark CSV (default: data_collection/landmark_data.csv).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use the checked-in synthetic sample dataset (data/sample_landmarks.csv).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split fraction between 0 and 1 (default: 0.2).",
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
        X_train, X_test, y_train, y_test, encoder = prepare_cnn_dataset(
            csv_path=input_csv,
            test_size=args.test_size,
        )
        print(f"Prepared CNN dataset from {input_csv}:")
        print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
        print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")
        print(f"  Classes: {encoder.classes_.tolist()}")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
