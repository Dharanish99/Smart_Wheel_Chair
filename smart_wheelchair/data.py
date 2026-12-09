"""Dataset I/O, sanitization, and synthetic sample generation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from smart_wheelchair.config import DEFAULT_LABELS
from smart_wheelchair.features import (
    ENGINEERED_FEATURE_COLUMNS,
    NUM_ENGINEERED_FEATURES,
    NUM_LANDMARKS,
    RAW_FEATURE_COUNT,
    RAW_LANDMARK_COLUMNS,
    create_engineered_features,
)

RAW_CSV_HEADER: tuple[str, ...] = ("label",) + RAW_LANDMARK_COLUMNS


def ensure_landmark_csv_header(csv_path: Path) -> None:
    """Create parent folders and write the landmark CSV header only if empty/missing."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        csv_path.write_text(",".join(RAW_CSV_HEADER) + "\n", encoding="utf-8")


def append_landmark_row(
    csv_path: Path, label: str, landmarks: list[float] | np.ndarray
) -> None:
    """Append a single labeled 21-landmark observation to a CSV file safely."""
    coords = np.asarray(landmarks, dtype=float).reshape(-1)
    if coords.size != RAW_FEATURE_COUNT:
        raise ValueError(
            f"Expected {RAW_FEATURE_COUNT} landmark coordinates, got {coords.size}."
        )
    ensure_landmark_csv_header(csv_path)
    row_values = [label] + [f"{val:.6f}" for val in coords.tolist()]
    with csv_path.open("a", encoding="utf-8") as handle:
        handle.write(",".join(row_values) + "\n")


def load_raw_landmarks(csv_path: Path) -> pd.DataFrame:
    """Load raw landmark CSV, stripping duplicate headers and non-numeric rows."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Landmark CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError(
            f"Expected a 'label' column in {csv_path}, found {list(df.columns[:5])}..."
        )

    # Remove accidental duplicate header rows appended by older collector runs.
    labels = df["label"].astype(str).str.strip()
    df = df[labels.str.lower() != "label"].copy()

    feature_cols = [col for col in df.columns if col != "label"]
    if len(feature_cols) != RAW_FEATURE_COUNT:
        raise ValueError(
            f"Expected {RAW_FEATURE_COUNT} landmark columns in {csv_path}, "
            f"found {len(feature_cols)}."
        )

    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["label", *feature_cols]).reset_index(drop=True)
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"] != ""].reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No valid landmark samples found in {csv_path}.")
    return df


def build_engineered_dataset(raw_csv: Path, output_csv: Path) -> pd.DataFrame:
    """Read raw landmark CSV, compute 45 engineered features, and write with header."""
    raw_df = load_raw_landmarks(raw_csv)
    feature_df = raw_df.drop(columns=["label"])
    engineered_df = create_engineered_features(feature_df)
    engineered_df["label"] = raw_df["label"].to_numpy()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    engineered_df.to_csv(output_csv, index=False)
    return engineered_df


def load_engineered_dataset(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load engineered features CSV, handling both titled and legacy headerless files."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Engineered data CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        expected_cols = NUM_ENGINEERED_FEATURES + 1
        if df.shape[1] == expected_cols:
            df = pd.read_csv(
                csv_path,
                header=None,
                names=[*ENGINEERED_FEATURE_COLUMNS, "label"],
            )
        else:
            raise ValueError(
                f"Expected a 'label' column (or {expected_cols} legacy headerless "
                f"columns) in {csv_path}, found {df.shape[1]} columns."
            )

    feature_cols = [col for col in df.columns if col != "label"]
    if len(feature_cols) != NUM_ENGINEERED_FEATURES:
        raise ValueError(
            f"Expected {NUM_ENGINEERED_FEATURES} engineered feature columns in "
            f"{csv_path}, found {len(feature_cols)}."
        )

    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["label", *feature_cols]).reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No valid engineered samples found in {csv_path}.")

    X = df[feature_cols]
    y = df["label"].astype(str).str.strip()
    return X, y


def _build_hand_skeleton(
    finger_curls: dict[str, tuple[float, float, float]],
    base_angle_deg: float = 0.0,
    thumb_abduction_deg: float = 35.0,
) -> np.ndarray:
    """Synthesize a clean 21x3 MediaPipe-like hand landmark skeleton in [0, 1] coords."""
    landmarks = np.zeros((NUM_LANDMARKS, 3), dtype=float)
    wrist = np.array([0.5, 0.78, 0.0], dtype=float)
    landmarks[0] = wrist

    rot_rad = np.radians(base_angle_deg)
    rot_2d = np.array(
        [[np.cos(rot_rad), -np.sin(rot_rad)], [np.sin(rot_rad), np.cos(rot_rad)]]
    )

    def place_point(local_xy: tuple[float, float], z: float) -> np.ndarray:
        xy = rot_2d @ np.asarray(local_xy, dtype=float)
        return np.array([wrist[0] + xy[0], wrist[1] + xy[1], z], dtype=float)

    # Thumb chain: landmarks 1..4
    t_rad = np.radians(thumb_abduction_deg)
    t_dir = np.array([-np.sin(t_rad), -np.cos(t_rad)], dtype=float)
    t_lengths = (0.07, 0.06, 0.055, 0.05)
    t_curls = finger_curls["thumb"]
    cur_xy = np.array([0.0, 0.0], dtype=float)
    cum_curl = 0.0
    for step_idx, length in enumerate(t_lengths):
        if step_idx > 0:
            cum_curl += t_curls[step_idx - 1]
        step_angle = np.radians(cum_curl)
        dir_xy = np.array(
            [
                t_dir[0] * np.cos(step_angle) - t_dir[1] * np.sin(step_angle),
                t_dir[0] * np.sin(step_angle) + t_dir[1] * np.cos(step_angle),
            ]
        )
        cur_xy = cur_xy + length * dir_xy
        z_val = -0.02 * np.sin(step_angle)
        landmarks[1 + step_idx] = place_point((cur_xy[0], cur_xy[1]), float(z_val))

    # Finger chains: index (5..8), middle (9..12), ring (13..16), pinky (17..20)
    finger_specs = [
        ("index", 5, (-0.07, -0.18), (0.065, 0.05, 0.04)),
        ("middle", 9, (-0.02, -0.19), (0.072, 0.055, 0.045)),
        ("ring", 13, (0.03, -0.18), (0.068, 0.05, 0.042)),
        ("pinky", 17, (0.08, -0.16), (0.055, 0.04, 0.035)),
    ]

    for name, start_idx, mcp_offset, bone_lengths in finger_specs:
        landmarks[start_idx] = place_point(mcp_offset, 0.0)
        cur_xy = np.asarray(mcp_offset, dtype=float)
        cur_z = 0.0
        cum_bend = 0.0
        for seg_idx, length in enumerate(bone_lengths):
            cum_bend += finger_curls[name][seg_idx]
            bend_rad = np.radians(cum_bend)
            # Curled fingers foreshorten in y and fold inward in z.
            dy = -length * np.cos(bend_rad)
            dz = -length * np.sin(bend_rad)
            dx = 0.004 * (seg_idx + 1) * (1 if mcp_offset[0] >= 0 else -1)
            cur_xy = cur_xy + np.array([dx, dy])
            cur_z = cur_z + dz
            landmarks[start_idx + 1 + seg_idx] = place_point(
                (float(cur_xy[0]), float(cur_xy[1])), float(cur_z)
            )

    return landmarks


_SYNTHETIC_GESTURE_POSES: dict[str, dict[str, object]] = {
    "forward": {
        "base_angle_deg": 0.0,
        "thumb_abduction_deg": 20.0,
        "curls": {
            "thumb": (25.0, 35.0, 30.0),
            "index": (0.0, 2.0, 2.0),
            "middle": (65.0, 75.0, 45.0),
            "ring": (70.0, 75.0, 45.0),
            "pinky": (70.0, 75.0, 45.0),
        },
    },
    "stop": {
        "base_angle_deg": 0.0,
        "thumb_abduction_deg": 48.0,
        "curls": {
            "thumb": (2.0, 3.0, 2.0),
            "index": (2.0, 3.0, 2.0),
            "middle": (2.0, 3.0, 2.0),
            "ring": (3.0, 4.0, 3.0),
            "pinky": (4.0, 5.0, 4.0),
        },
    },
    "help": {
        "base_angle_deg": 12.0,
        "thumb_abduction_deg": 65.0,
        "curls": {
            "thumb": (0.0, 2.0, 2.0),
            "index": (75.0, 75.0, 45.0),
            "middle": (75.0, 75.0, 45.0),
            "ring": (75.0, 75.0, 45.0),
            "pinky": (75.0, 75.0, 45.0),
        },
    },
    "water": {
        "base_angle_deg": -5.0,
        "thumb_abduction_deg": 40.0,
        "curls": {
            "thumb": (10.0, 10.0, 10.0),
            "index": (3.0, 4.0, 3.0),
            "middle": (3.0, 4.0, 3.0),
            "ring": (68.0, 75.0, 45.0),
            "pinky": (72.0, 75.0, 45.0),
        },
    },
    "turn_left": {
        "base_angle_deg": -72.0,
        "thumb_abduction_deg": 58.0,
        "curls": {
            "thumb": (4.0, 6.0, 4.0),
            "index": (2.0, 2.0, 2.0),
            "middle": (65.0, 75.0, 45.0),
            "ring": (68.0, 75.0, 45.0),
            "pinky": (70.0, 75.0, 45.0),
        },
    },
    "turn_right": {
        "base_angle_deg": 72.0,
        "thumb_abduction_deg": 12.0,
        "curls": {
            "thumb": (45.0, 50.0, 45.0),
            "index": (2.0, 2.0, 2.0),
            "middle": (65.0, 75.0, 45.0),
            "ring": (68.0, 75.0, 45.0),
            "pinky": (8.0, 10.0, 8.0),
        },
    },
}


def generate_synthetic_landmarks(
    samples_per_class: int = 30,
    seed: int = 42,
    labels: tuple[str, ...] = DEFAULT_LABELS,
) -> pd.DataFrame:
    """Generate deterministic synthetic 21-landmark samples for offline testing."""
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be at least 1.")

    rng = np.random.default_rng(seed)
    rows: list[list[object]] = []

    for label in labels:
        if label not in _SYNTHETIC_GESTURE_POSES:
            raise ValueError(f"No synthetic pose definition for label {label!r}.")
        pose = _SYNTHETIC_GESTURE_POSES[label]
        base_angle = float(pose["base_angle_deg"])
        thumb_abd = float(pose["thumb_abduction_deg"])
        curls = pose["curls"]  # type: ignore[assignment]

        for _ in range(samples_per_class):
            jittered_angle = base_angle + float(rng.normal(0.0, 4.0))
            skeleton = _build_hand_skeleton(
                finger_curls=curls,  # type: ignore[arg-type]
                base_angle_deg=jittered_angle,
                thumb_abduction_deg=thumb_abd + float(rng.normal(0.0, 2.5)),
            )
            scale = float(rng.uniform(0.92, 1.08))
            wrist = skeleton[0].copy()
            shift = np.array(
                [rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), 0.0],
                dtype=float,
            )
            skeleton = wrist + (skeleton - wrist) * scale + shift
            skeleton += rng.normal(0.0, 0.006, size=skeleton.shape)
            flat = [round(float(v), 6) for v in skeleton.reshape(-1)]
            rows.append([label, *flat])

    return pd.DataFrame(rows, columns=list(RAW_CSV_HEADER))
