"""CLI smoke and error-handling tests for root entrypoints."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import cnn_data_feature
import data_collector
import feature_engineering
import real_time_tester
import train_model


def test_cli_demo_pipeline_end_to_end(tmp_path: Path) -> None:
    eng_csv = tmp_path / "engineered.csv"
    model_path = tmp_path / "gesture_model.joblib"
    metrics_path = tmp_path / "metrics.json"

    assert feature_engineering.main(["--demo", "--output", str(eng_csv)]) == 0
    assert (
        train_model.main(
            [
                "--input",
                str(eng_csv),
                "--model-out",
                str(model_path),
                "--metrics-out",
                str(metrics_path),
                "--n-estimators",
                "30",
            ]
        )
        == 0
    )
    assert (
        real_time_tester.main(["--demo", "--model", str(model_path), "--json"]) == 0
    )
    assert cnn_data_feature.main(["--demo"]) == 0


def test_missing_files_return_nonzero_exit_codes(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    missing_model = tmp_path / "missing.joblib"

    assert feature_engineering.main(["--input", str(missing)]) == 1
    assert train_model.main(["--input", str(missing)]) == 1
    assert real_time_tester.main(["--demo", "--model", str(missing_model)]) == 1
    assert cnn_data_feature.main(["--input", str(missing)]) == 1


def test_all_cli_help_flags_succeed() -> None:
    scripts = [
        "data_collector.py",
        "feature_engineering.py",
        "train_model.py",
        "real_time_tester.py",
        "cnn_data_feature.py",
    ]
    for script in scripts:
        proc = subprocess.run(
            [sys.executable, script, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
    assert callable(data_collector.main)
