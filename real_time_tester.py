"""Evaluate trained gesture model via webcam preview or offline landmark CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from smart_wheelchair.config import Settings
from smart_wheelchair.features import create_engineered_features
from smart_wheelchair.inference import evaluate_landmark_csv, run_webcam_tester

__all__ = ["create_engineered_features", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run live webcam gesture recognition or offline CSV evaluation."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to trained joblib model (default: trained_model/gesture_model.joblib).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Minimum prediction confidence threshold in [0, 1] (default: 0.7).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="OpenCV camera index for live webcam mode (default: 0).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Run offline evaluation on a raw landmark CSV instead of opening a webcam.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline evaluation on the synthetic sample dataset (data/sample_landmarks.csv).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print offline evaluation summary as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
        model_path = args.model if args.model is not None else settings.model_path
        confidence = (
            args.confidence
            if args.confidence is not None
            else settings.confidence_threshold
        )
        camera_index = (
            args.camera_index if args.camera_index is not None else settings.camera_index
        )

        offline_csv = (
            settings.sample_landmarks_path if args.demo else args.input_csv
        )
        if offline_csv is not None:
            summary = evaluate_landmark_csv(
                model_path=model_path,
                csv_path=offline_csv,
                confidence_threshold=confidence,
            )
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                print(
                    f"Offline evaluation on {summary['csv_path']} "
                    f"({summary['total_samples']} samples):"
                )
                print(
                    f"  Accepted predictions (>= {confidence:.2f}): "
                    f"{summary['accepted_samples']}/{summary['total_samples']}"
                )
                print(f"  Overall accuracy:  {summary['overall_accuracy'] * 100:.2f}%")
                print(f"  Accepted accuracy: {summary['accepted_accuracy'] * 100:.2f}%")
                predictions = summary["predictions"]
                print("\nSample predictions (first 6):")
                for item in predictions[:6]:
                    print(
                        f"  row={item['row_index']:>3} true={item['true_label']:<10} "
                        f"pred={item['predicted_label']:<10} "
                        f"conf={item['confidence']:.3f} intent={item['intent_code']}"
                    )
            return 0

        run_webcam_tester(
            model_path=model_path,
            confidence_threshold=confidence,
            camera_index=camera_index,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
