"""Experimental CNN tensor preprocessing helper for 21x3 landmark datasets."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from smart_wheelchair.data import load_raw_landmarks
from smart_wheelchair.features import NUM_COORDS, NUM_LANDMARKS


def _to_categorical_safe(encoded_labels: np.ndarray, num_classes: int) -> np.ndarray:
    """One-hot encode integer class indices without requiring TensorFlow at import time."""
    try:
        from tensorflow.keras.utils import to_categorical  # type: ignore

        return np.asarray(to_categorical(encoded_labels, num_classes=num_classes))
    except ImportError:
        return np.eye(num_classes, dtype="float32")[encoded_labels]


def prepare_cnn_dataset(
    csv_path: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    """Load raw landmark CSV and prepare 4D tensors (samples, 21, 3, 1) and labels."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    df = load_raw_landmarks(csv_path)
    X = df.drop("label", axis=1).to_numpy(dtype=float)
    X = X.reshape(-1, NUM_LANDMARKS, NUM_COORDS, 1)

    encoder = LabelEncoder()
    y_indices = encoder.fit_transform(df["label"])
    num_classes = len(encoder.classes_)
    y_one_hot = _to_categorical_safe(y_indices, num_classes=num_classes)

    _, counts = np.unique(y_indices, return_counts=True)
    estimated_test = max(1, int(round(len(y_indices) * test_size)))
    can_stratify = (
        num_classes > 1
        and int(counts.min()) >= 2
        and estimated_test >= num_classes
        and (len(y_indices) - estimated_test) >= num_classes
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_one_hot,
        test_size=test_size,
        random_state=random_state,
        stratify=y_indices if can_stratify else None,
    )
    return X_train, X_test, y_train, y_test, encoder
