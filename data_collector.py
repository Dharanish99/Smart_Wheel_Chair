"""Collect labeled hand landmark samples from a webcam into a CSV dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from smart_wheelchair.collection import collect_landmarks
from smart_wheelchair.config import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture labeled MediaPipe hand landmarks from a webcam."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination raw landmark CSV path (default: data_collection/landmark_data.csv).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="OpenCV camera index (default: 0).",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Comma-separated gesture labels in cycle order.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.05,
        help="Minimum seconds between saved frames (default: 0.05).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
        output_csv = args.output if args.output is not None else settings.raw_landmarks_path
        camera_index = (
            args.camera_index if args.camera_index is not None else settings.camera_index
        )
        labels = (
            tuple(item.strip() for item in args.labels.split(",") if item.strip())
            if args.labels
            else settings.labels
        )
        collect_landmarks(
            output_csv=output_csv,
            labels=labels,
            camera_index=camera_index,
            min_interval_sec=args.interval,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
