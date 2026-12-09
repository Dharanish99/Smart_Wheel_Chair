"""Geometric feature extraction from 21 3D hand landmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd

NUM_LANDMARKS = 21
NUM_COORDS = 3
RAW_FEATURE_COUNT = NUM_LANDMARKS * NUM_COORDS  # 63

RAW_LANDMARK_COLUMNS: tuple[str, ...] = tuple(
    f"{axis}{idx}" for idx in range(NUM_LANDMARKS) for axis in ("x", "y", "z")
)

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)

FINGER_SEGMENTS: tuple[tuple[int, int, int, int, int], ...] = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)

_WRIST_DISTANCE_COLUMNS: tuple[str, ...] = tuple(
    f"wrist_dist_{idx}" for idx in range(1, NUM_LANDMARKS)
)
_FINGERTIP_DISTANCE_COLUMNS: tuple[str, ...] = tuple(
    f"tip_dist_{FINGERTIP_INDICES[i]}_{FINGERTIP_INDICES[j]}"
    for i in range(len(FINGERTIP_INDICES))
    for j in range(i + 1, len(FINGERTIP_INDICES))
)
_FINGER_ANGLE_COLUMNS: tuple[str, ...] = tuple(
    f"finger_{finger_idx}_angle_{joint_idx}"
    for finger_idx in range(len(FINGER_SEGMENTS))
    for joint_idx in range(1, 4)
)

ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = (
    _WRIST_DISTANCE_COLUMNS + _FINGERTIP_DISTANCE_COLUMNS + _FINGER_ANGLE_COLUMNS
)
NUM_ENGINEERED_FEATURES = len(ENGINEERED_FEATURE_COLUMNS)  # 45


def extract_feature_vector(landmarks: np.ndarray | list[float]) -> np.ndarray:
    """Extract 45 translation-invariant geometric features from 21 3D hand landmarks.

    Features combine:
    - 20 Euclidean distances from the wrist (landmark 0) to landmarks 1..20.
    - 10 pairwise Euclidean distances between the 5 fingertips.
    - 15 consecutive inter-segment angles (in degrees) across the 5 fingers.
    """
    coords = np.asarray(landmarks, dtype=float)
    if coords.shape == (RAW_FEATURE_COUNT,):
        coords = coords.reshape(NUM_LANDMARKS, NUM_COORDS)
    elif coords.shape != (NUM_LANDMARKS, NUM_COORDS):
        raise ValueError(
            f"Expected landmarks of shape (63,) or (21, 3), got {coords.shape}."
        )

    if not np.all(np.isfinite(coords)):
        raise ValueError("Landmarks contain non-finite (NaN or Inf) values.")

    wrist_coords = coords[0]
    normalized_coords = coords - wrist_coords

    distances_from_wrist = np.linalg.norm(normalized_coords[1:], axis=1)

    distances_fingertips: list[float] = []
    for i, tip_a in enumerate(FINGERTIP_INDICES):
        for tip_b in FINGERTIP_INDICES[i + 1 :]:
            dist = float(
                np.linalg.norm(normalized_coords[tip_a] - normalized_coords[tip_b])
            )
            distances_fingertips.append(dist)

    finger_angles: list[float] = []
    for segment in FINGER_SEGMENTS:
        for idx in range(1, len(segment) - 1):
            v1 = normalized_coords[segment[idx]] - normalized_coords[segment[idx - 1]]
            v2 = normalized_coords[segment[idx + 1]] - normalized_coords[segment[idx]]
            denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
            cosine = float(np.dot(v1, v2)) / denom
            # Clip cosine to [-1, 1] to prevent NaNs from floating-point rounding.
            angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
            finger_angles.append(angle)

    return np.concatenate(
        [
            distances_from_wrist,
            np.asarray(distances_fingertips, dtype=float),
            np.asarray(finger_angles, dtype=float),
        ]
    )


def create_engineered_features(
    features: pd.DataFrame | np.ndarray,
) -> pd.DataFrame | np.ndarray:
    """Compute engineered features for a single landmark vector or a feature DataFrame.

    Returns a ``(1, 45)`` NumPy array when given a 1D/2D single-sample array (matching
    the legacy ``real_time_tester.create_engineered_features`` interface) and returns a
    45-column ``pd.DataFrame`` when given a DataFrame of rows (matching
    ``feature_engineering.create_engineered_features``).
    """
    if isinstance(features, pd.DataFrame):
        if features.empty:
            return pd.DataFrame(columns=list(ENGINEERED_FEATURE_COLUMNS))
        if features.shape[1] != RAW_FEATURE_COUNT:
            raise ValueError(
                f"Expected {RAW_FEATURE_COUNT} landmark columns, got {features.shape[1]}."
            )
        rows = [
            extract_feature_vector(row)
            for row in features.to_numpy(dtype=float, copy=False)
        ]
        return pd.DataFrame(rows, columns=list(ENGINEERED_FEATURE_COLUMNS))

    arr = np.asarray(features, dtype=float)
    if arr.ndim == 1 or arr.shape == (NUM_LANDMARKS, NUM_COORDS):
        return extract_feature_vector(arr).reshape(1, -1)
    if arr.ndim == 2 and arr.shape[1] == RAW_FEATURE_COUNT:
        return np.vstack([extract_feature_vector(row) for row in arr])
    raise ValueError(
        f"Unsupported input shape {arr.shape} for engineered feature extraction."
    )
