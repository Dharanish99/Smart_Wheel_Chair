"""Configuration and path defaults for the Smart Wheelchair gesture prototype."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

DEFAULT_LABELS: tuple[str, ...] = (
    "forward",
    "stop",
    "help",
    "water",
    "turn_left",
    "turn_right",
)

# Maps gesture labels to short single-token intents for display/logging.
# Hardware serial transport is not implemented in this repository.
GESTURE_INTENT_CODES: dict[str, str] = {
    "forward": "F",
    "stop": "S",
    "help": "HELP",
    "water": "WATER",
    "turn_left": "L",
    "turn_right": "R",
}

DEFAULT_DATA_DIR = Path("data_collection")
DEFAULT_RAW_CSV = DEFAULT_DATA_DIR / "landmark_data.csv"
DEFAULT_ENGINEERED_CSV = DEFAULT_DATA_DIR / "engineered_data.csv"
DEFAULT_SAMPLE_CSV = Path("data") / "sample_landmarks.csv"
DEFAULT_MODEL_DIR = Path("trained_model")
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "gesture_model.joblib"
DEFAULT_METRICS_PATH = DEFAULT_MODEL_DIR / "metrics.json"
DEFAULT_CONFIDENCE_THRESHOLD = 0.7
DEFAULT_CAMERA_INDEX = 0


def _parse_env_file(env_path: Path) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from an optional .env file."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


@dataclass(frozen=True)
class Settings:
    """Runtime paths and thresholds resolved from environment and defaults."""

    data_dir: Path = DEFAULT_DATA_DIR
    raw_landmarks_path: Path = DEFAULT_RAW_CSV
    engineered_features_path: Path = DEFAULT_ENGINEERED_CSV
    sample_landmarks_path: Path = DEFAULT_SAMPLE_CSV
    model_path: Path = DEFAULT_MODEL_PATH
    metrics_path: Path = DEFAULT_METRICS_PATH
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    camera_index: int = DEFAULT_CAMERA_INDEX
    labels: tuple[str, ...] = DEFAULT_LABELS

    @classmethod
    def from_env(cls, env_file: Path | None = Path(".env")) -> "Settings":
        """Build settings from process environment variables and optional .env."""
        file_vars = _parse_env_file(env_file) if env_file is not None else {}

        def get_str(name: str, default: str) -> str:
            return os.environ.get(name) or file_vars.get(name) or default

        data_dir = Path(get_str("SMART_WHEELCHAIR_DATA_DIR", str(DEFAULT_DATA_DIR)))
        raw_path = Path(
            get_str("SMART_WHEELCHAIR_RAW_CSV", str(data_dir / "landmark_data.csv"))
        )
        engineered_path = Path(
            get_str(
                "SMART_WHEELCHAIR_ENGINEERED_CSV",
                str(data_dir / "engineered_data.csv"),
            )
        )
        sample_path = Path(
            get_str("SMART_WHEELCHAIR_SAMPLE_CSV", str(DEFAULT_SAMPLE_CSV))
        )
        model_path = Path(
            get_str("SMART_WHEELCHAIR_MODEL_PATH", str(DEFAULT_MODEL_PATH))
        )
        metrics_path = Path(
            get_str(
                "SMART_WHEELCHAIR_METRICS_PATH",
                str(model_path.parent / "metrics.json"),
            )
        )

        threshold_str = get_str(
            "SMART_WHEELCHAIR_CONFIDENCE_THRESHOLD",
            str(DEFAULT_CONFIDENCE_THRESHOLD),
        )
        try:
            confidence_threshold = float(threshold_str)
        except ValueError as exc:
            raise ValueError(
                f"Invalid SMART_WHEELCHAIR_CONFIDENCE_THRESHOLD: {threshold_str!r}"
            ) from exc
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                "SMART_WHEELCHAIR_CONFIDENCE_THRESHOLD must be between 0.0 and 1.0."
            )

        camera_str = get_str(
            "SMART_WHEELCHAIR_CAMERA_INDEX", str(DEFAULT_CAMERA_INDEX)
        )
        try:
            camera_index = int(camera_str)
        except ValueError as exc:
            raise ValueError(
                f"Invalid SMART_WHEELCHAIR_CAMERA_INDEX: {camera_str!r}"
            ) from exc

        labels_raw = get_str("SMART_WHEELCHAIR_LABELS", "")
        labels = (
            tuple(item.strip() for item in labels_raw.split(",") if item.strip())
            if labels_raw
            else DEFAULT_LABELS
        )

        return cls(
            data_dir=data_dir,
            raw_landmarks_path=raw_path,
            engineered_features_path=engineered_path,
            sample_landmarks_path=sample_path,
            model_path=model_path,
            metrics_path=metrics_path,
            confidence_threshold=confidence_threshold,
            camera_index=camera_index,
            labels=labels,
        )
