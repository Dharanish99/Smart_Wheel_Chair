"""Model training and evaluation for hand gesture classification."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from smart_wheelchair.data import load_engineered_dataset


@dataclass(frozen=True)
class TrainingResult:
    """Summary metrics and artifact paths from a training run."""

    accuracy: float
    classes: list[str]
    confusion_matrix: list[list[int]]
    classification_report_text: str
    classification_report_dict: dict[str, object]
    train_samples: int
    test_samples: int
    model_path: Path
    metrics_path: Path | None


def train_gesture_model(
    engineered_csv: Path,
    model_path: Path,
    metrics_path: Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
) -> TrainingResult:
    """Train a RandomForestClassifier on engineered landmark features and save it."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")
    if n_estimators < 1:
        raise ValueError(f"n_estimators must be at least 1, got {n_estimators}.")

    X, y = load_engineered_dataset(engineered_csv)
    if len(y) < 2:
        raise ValueError(
            f"Need at least 2 samples to split train/test, found {len(y)}."
        )

    class_counts = y.value_counts()
    unique_classes = sorted(class_counts.index.tolist())
    estimated_test_count = max(1, int(round(len(y) * test_size)))
    can_stratify = (
        len(unique_classes) > 1
        and int(class_counts.min()) >= 2
        and estimated_test_count >= len(unique_classes)
        and (len(y) - estimated_test_count) >= len(unique_classes)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    classes = [str(label) for label in model.classes_.tolist()]
    accuracy = float(accuracy_score(y_test, y_pred))
    conf_matrix = confusion_matrix(y_test, y_pred, labels=classes)
    report_text = str(
        classification_report(
            y_test,
            y_pred,
            labels=classes,
            zero_division=0,
        )
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_csv": str(engineered_csv),
            "model_path": str(model_path),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "classes": classes,
            "accuracy": round(accuracy, 6),
            "confusion_matrix": np.asarray(conf_matrix, dtype=int).tolist(),
            "classification_report": report_dict,
        }
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return TrainingResult(
        accuracy=accuracy,
        classes=classes,
        confusion_matrix=np.asarray(conf_matrix, dtype=int).tolist(),
        classification_report_text=report_text,
        classification_report_dict=report_dict,
        train_samples=int(len(X_train)),
        test_samples=int(len(X_test)),
        model_path=model_path,
        metrics_path=metrics_path,
    )
