"""Offline and live webcam gesture prediction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from smart_wheelchair.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    GESTURE_INTENT_CODES,
)
from smart_wheelchair.data import load_raw_landmarks
from smart_wheelchair.features import create_engineered_features


@dataclass(frozen=True)
class PredictionResult:
    """Single-frame gesture classification outcome."""

    label: str
    confidence: float
    accepted: bool
    intent_code: str
    probabilities: dict[str, float]


def load_gesture_model(model_path: Path):
    """Load a persisted scikit-learn gesture classifier from disk."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model file not found at {model_path}. "
            "Run train_model.py first or pass --model."
        )
    return joblib.load(model_path)


class GesturePredictor:
    """Confidence-filtered gesture predictor wrapping a trained classifier."""

    def __init__(
        self,
        model: object,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0.")
        self.model = model
        self.confidence_threshold = confidence_threshold

    def _prepare_model_input(self, feature_row: np.ndarray) -> np.ndarray | pd.DataFrame:
        feature_names = getattr(self.model, "feature_names_in_", None)
        if feature_names is not None:
            return pd.DataFrame(feature_row, columns=list(feature_names))
        return feature_row

    def predict_landmarks(self, landmarks: np.ndarray | list[float]) -> PredictionResult:
        """Predict a gesture label and confidence from 63 landmark coordinates."""
        engineered = create_engineered_features(np.asarray(landmarks, dtype=float))
        model_input = self._prepare_model_input(np.asarray(engineered, dtype=float))
        probs = np.asarray(self.model.predict_proba(model_input)[0], dtype=float)
        classes = [str(item) for item in self.model.classes_]
        best_idx = int(np.argmax(probs))
        best_label = classes[best_idx]
        confidence = float(probs[best_idx])
        accepted = confidence >= self.confidence_threshold
        intent_code = (
            GESTURE_INTENT_CODES.get(best_label, best_label.upper())
            if accepted
            else "WAIT"
        )
        return PredictionResult(
            label=best_label,
            confidence=confidence,
            accepted=accepted,
            intent_code=intent_code,
            probabilities={
                cls_name: float(prob) for cls_name, prob in zip(classes, probs)
            },
        )


def evaluate_landmark_csv(
    model_path: Path,
    csv_path: Path,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, object]:
    """Run offline predictions on a raw landmark CSV and compute summary metrics."""
    model = load_gesture_model(model_path)
    predictor = GesturePredictor(model, confidence_threshold=confidence_threshold)
    raw_df = load_raw_landmarks(csv_path)

    feature_cols = [col for col in raw_df.columns if col != "label"]
    records: list[dict[str, object]] = []
    correct_all = 0
    correct_accepted = 0
    accepted_count = 0

    for idx, row in raw_df.iterrows():
        true_label = str(row["label"])
        landmarks = row[feature_cols].to_numpy(dtype=float)
        pred = predictor.predict_landmarks(landmarks)
        is_correct = pred.label == true_label
        if is_correct:
            correct_all += 1
        if pred.accepted:
            accepted_count += 1
            if is_correct:
                correct_accepted += 1
        records.append(
            {
                "row_index": int(idx),
                "true_label": true_label,
                "predicted_label": pred.label,
                "confidence": round(pred.confidence, 4),
                "accepted": pred.accepted,
                "intent_code": pred.intent_code,
            }
        )

    total = len(records)
    return {
        "csv_path": str(csv_path),
        "model_path": str(model_path),
        "total_samples": total,
        "accepted_samples": accepted_count,
        "overall_accuracy": round(correct_all / total, 4) if total else 0.0,
        "accepted_accuracy": (
            round(correct_accepted / accepted_count, 4) if accepted_count else 0.0
        ),
        "predictions": records,
    }


def _import_vision_deps():
    """Import OpenCV and MediaPipe lazily so offline workflows do not require them."""
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (opencv-python) is required for webcam testing. "
            "Install it with: pip install -r requirements.txt"
        ) from exc

    try:
        import mediapipe as mp  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is required for webcam landmark detection "
            "(supported on Python 3.10-3.12). Install with: pip install -r requirements.txt"
        ) from exc

    return cv2, mp


def run_webcam_tester(
    model_path: Path,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    camera_index: int = 0,
) -> None:
    """Launch live webcam gesture recognition preview window."""
    model = load_gesture_model(model_path)
    predictor = GesturePredictor(model, confidence_threshold=confidence_threshold)
    cv2, mp = _import_vision_deps()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at camera index {camera_index}. "
            "Check camera permissions or run with --input-csv for offline evaluation."
        )

    print("Live testing is active. Perform a gesture in front of the camera.")
    print("Press 'q' to quit.")

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = hands.process(rgb_frame)
            rgb_frame.flags.writeable = True

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
                    landmarks = np.array(
                        [[lmk.x, lmk.y, lmk.z] for lmk in hand_landmarks.landmark],
                        dtype=float,
                    ).flatten()
                    prediction = predictor.predict_landmarks(landmarks)
                    if prediction.accepted:
                        text = (
                            f"Gesture: {prediction.label} [{prediction.intent_code}] "
                            f"({prediction.confidence * 100:.2f}%)"
                        )
                        color = (0, 255, 0)
                    else:
                        text = "Waiting for a gesture..."
                        color = (255, 0, 0)

                    cv2.putText(
                        frame,
                        text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                    )

            cv2.imshow("Real-Time Gesture Tester", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Live testing finished.")
