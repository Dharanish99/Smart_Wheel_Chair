"""End-to-end training, evaluation, and CNN tensor preparation tests."""

from __future__ import annotations

from pathlib import Path
import warnings
import pytest

from smart_wheelchair.cnn_preprocess import prepare_cnn_dataset
from smart_wheelchair.data import build_engineered_dataset, load_raw_landmarks
from smart_wheelchair.inference import (
    GesturePredictor,
    evaluate_landmark_csv,
    load_gesture_model,
)
from smart_wheelchair.training import train_gesture_model

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_landmarks.csv"


def test_sample_dataset_exists_and_is_balanced() -> None:
    df = load_raw_landmarks(SAMPLE_CSV)
    counts = df["label"].value_counts().to_dict()
    assert len(df) == 180
    assert counts == {
        "forward": 30,
        "stop": 30,
        "help": 30,
        "water": 30,
        "turn_left": 30,
        "turn_right": 30,
    }


def test_full_random_forest_pipeline_on_sample_data(tmp_path: Path) -> None:
    eng_csv = tmp_path / "engineered.csv"
    model_path = tmp_path / "gesture_model.joblib"
    metrics_path = tmp_path / "metrics.json"

    build_engineered_dataset(SAMPLE_CSV, eng_csv)
    result = train_gesture_model(
        engineered_csv=eng_csv,
        model_path=model_path,
        metrics_path=metrics_path,
        n_estimators=50,
    )

    assert model_path.is_file()
    assert metrics_path.is_file()
    assert result.accuracy >= 0.90
    assert len(result.classes) == 6

    evaluation = evaluate_landmark_csv(
        model_path=model_path,
        csv_path=SAMPLE_CSV,
        confidence_threshold=0.7,
    )
    assert evaluation["total_samples"] == 180
    assert float(evaluation["overall_accuracy"]) >= 0.95


def test_predictor_threshold_and_no_sklearn_warnings(tmp_path: Path) -> None:
    eng_csv = tmp_path / "engineered.csv"
    model_path = tmp_path / "gesture_model.joblib"
    build_engineered_dataset(SAMPLE_CSV, eng_csv)
    train_gesture_model(engineered_csv=eng_csv, model_path=model_path, n_estimators=20)

    model = load_gesture_model(model_path)
    raw_df = load_raw_landmarks(SAMPLE_CSV)
    sample_row = raw_df.drop(columns=["label"]).iloc[0].to_numpy()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        strict_predictor = GesturePredictor(model, confidence_threshold=1.0)
        strict_res = strict_predictor.predict_landmarks(sample_row)

        normal_predictor = GesturePredictor(model, confidence_threshold=0.5)
        normal_res = normal_predictor.predict_landmarks(sample_row)

    sklearn_warnings = [w for w in caught if "feature names" in str(w.message)]
    assert not sklearn_warnings
    assert normal_res.accepted is True
    assert normal_res.label == str(raw_df["label"].iloc[0])
    if strict_res.confidence < 1.0:
        assert strict_res.accepted is False
        assert strict_res.intent_code == "WAIT"


def test_cnn_dataset_preparation_shapes() -> None:
    X_train, X_test, y_train, y_test, encoder = prepare_cnn_dataset(SAMPLE_CSV)
    assert X_train.shape == (144, 21, 3, 1)
    assert X_test.shape == (36, 21, 3, 1)
    assert y_train.shape == (144, 6)
    assert y_test.shape == (36, 6)
    assert len(encoder.classes_) == 6


def test_webcam_error_path_returns_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import real_time_tester
    import smart_wheelchair.inference as inf

    eng_csv = tmp_path / "engineered.csv"
    model_path = tmp_path / "gesture_model.joblib"
    build_engineered_dataset(SAMPLE_CSV, eng_csv)
    train_gesture_model(engineered_csv=eng_csv, model_path=model_path, n_estimators=10)

    class _ClosedCap:
        def isOpened(self) -> bool:
            return False

    class _FakeCV2:
        def VideoCapture(self, index: int) -> _ClosedCap:
            return _ClosedCap()

    class _FakeMP:
        class solutions:
            hands = object()
            drawing_utils = object()

    monkeypatch.setattr(inf, "_import_vision_deps", lambda: (_FakeCV2(), _FakeMP()))
    assert real_time_tester.main(["--model", str(model_path)]) == 1
