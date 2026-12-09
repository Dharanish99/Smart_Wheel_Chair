"""Tests for dataset I/O, sanitization, and settings parsing."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from smart_wheelchair.config import Settings
from smart_wheelchair.data import (
    RAW_CSV_HEADER,
    append_landmark_row,
    build_engineered_dataset,
    ensure_landmark_csv_header,
    generate_synthetic_landmarks,
    load_engineered_dataset,
    load_raw_landmarks,
)
from smart_wheelchair.features import NUM_ENGINEERED_FEATURES, RAW_FEATURE_COUNT


def test_ensure_header_does_not_duplicate(tmp_path: Path) -> None:
    csv_path = tmp_path / "landmarks.csv"
    ensure_landmark_csv_header(csv_path)
    ensure_landmark_csv_header(csv_path)
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert lines[0] == ",".join(RAW_CSV_HEADER)


def test_append_and_load_sanitizes_duplicate_headers_and_bad_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "landmarks.csv"
    row_values = np.linspace(0.1, 0.9, RAW_FEATURE_COUNT)
    append_landmark_row(csv_path, "forward", row_values)
    # Simulate an older collector appending a duplicate header and a corrupt row.
    with csv_path.open("a", encoding="utf-8") as handle:
        handle.write(",".join(RAW_CSV_HEADER) + "\n")
        handle.write("stop," + ",".join(["bad"] * RAW_FEATURE_COUNT) + "\n")
    append_landmark_row(csv_path, "stop", row_values * 0.8)

    loaded = load_raw_landmarks(csv_path)
    assert loaded["label"].tolist() == ["forward", "stop"]
    assert loaded.shape == (2, RAW_FEATURE_COUNT + 1)


def test_build_and_load_engineered_dataset_with_header(tmp_path: Path) -> None:
    raw_df = generate_synthetic_landmarks(samples_per_class=4, seed=7)
    raw_csv = tmp_path / "raw.csv"
    eng_csv = tmp_path / "engineered.csv"
    raw_df.to_csv(raw_csv, index=False)

    engineered_df = build_engineered_dataset(raw_csv, eng_csv)
    assert "label" in engineered_df.columns
    assert engineered_df.shape == (24, NUM_ENGINEERED_FEATURES + 1)

    X, y = load_engineered_dataset(eng_csv)
    assert X.shape == (24, NUM_ENGINEERED_FEATURES)
    assert len(y) == 24


def test_load_legacy_headerless_engineered_csv(tmp_path: Path) -> None:
    raw_df = generate_synthetic_landmarks(samples_per_class=3, seed=11)
    raw_csv = tmp_path / "raw.csv"
    eng_csv = tmp_path / "legacy_engineered.csv"
    raw_df.to_csv(raw_csv, index=False)
    engineered_df = build_engineered_dataset(raw_csv, eng_csv)
    engineered_df.to_csv(eng_csv, index=False, header=False)

    X, y = load_engineered_dataset(eng_csv)
    assert X.shape == (18, NUM_ENGINEERED_FEATURES)
    assert set(y.unique()) == {
        "forward",
        "stop",
        "help",
        "water",
        "turn_left",
        "turn_right",
    }


def test_settings_from_env_file_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SMART_WHEELCHAIR_CONFIDENCE_THRESHOLD=0.82\n"
        "SMART_WHEELCHAIR_CAMERA_INDEX=2\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("SMART_WHEELCHAIR_CONFIDENCE_THRESHOLD", raising=False)
    monkeypatch.delenv("SMART_WHEELCHAIR_CAMERA_INDEX", raising=False)

    settings = Settings.from_env(env_file=env_file)
    assert settings.confidence_threshold == pytest.approx(0.82)
    assert settings.camera_index == 2

    monkeypatch.setenv("SMART_WHEELCHAIR_CONFIDENCE_THRESHOLD", "1.5")
    with pytest.raises(ValueError):
        Settings.from_env(env_file=env_file)
