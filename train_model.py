"""Train and evaluate the RandomForest hand-gesture classifier."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from smart_wheelchair.config import Settings
from smart_wheelchair.training import train_gesture_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a RandomForestClassifier on engineered hand-landmark features."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Engineered feature CSV path (default: data_collection/engineered_data.csv).",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=None,
        help="Destination joblib model path (default: trained_model/gesture_model.joblib).",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=None,
        help="Destination JSON metrics path (default: trained_model/metrics.json).",
    )
    parser.add_argument(
        "--no-metrics",
        action="store_true",
        help="Skip writing the evaluation metrics JSON file.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split fraction between 0 and 1 (default: 0.2).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of RandomForest trees (default: 100).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for split and model training (default: 42).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
        input_csv = (
            args.input if args.input is not None else settings.engineered_features_path
        )
        model_path = args.model_out if args.model_out is not None else settings.model_path
        metrics_path = (
            None
            if args.no_metrics
            else (
                args.metrics_out
                if args.metrics_out is not None
                else model_path.parent / "metrics.json"
            )
        )

        print("Training the RandomForestClassifier model...")
        result = train_gesture_model(
            engineered_csv=input_csv,
            model_path=model_path,
            metrics_path=metrics_path,
            test_size=args.test_size,
            random_state=args.random_state,
            n_estimators=args.n_estimators,
        )
        print(
            f"Training complete ({result.train_samples} train / "
            f"{result.test_samples} test samples)."
        )
        print(f"\nModel Accuracy: {result.accuracy * 100:.2f}%")
        print("\nClassification Report:")
        print(result.classification_report_text)
        print("Classes:", result.classes)
        print("Confusion Matrix:")
        for row in result.confusion_matrix:
            print(row)
        print(f"\nTrained model saved to {result.model_path}")
        if result.metrics_path is not None:
            print(f"Evaluation metrics saved to {result.metrics_path}")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
