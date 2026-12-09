# Architecture & Module Reference

This document describes the implemented Python gesture-recognition pipeline on `main` and where it connects to the proposed wheelchair hardware boundary.

## System Data Flow

```mermaid
flowchart LR
    Cam["Webcam Frame (OpenCV)"] --> MP["MediaPipe Hands (21 x 3D Landmarks)"]
    MP --> Collect["data_collector.py -> data_collection/landmark_data.csv"]
    Sample["data/sample_landmarks.csv (Synthetic 180 samples)"] --> FE["feature_engineering.py (45 Geometric Features)"]
    Collect --> FE
    FE --> Eng["data_collection/engineered_data.csv"]
    Eng --> Train["train_model.py (RandomForestClassifier)"]
    Train --> Model["trained_model/gesture_model.joblib + metrics.json"]
    Model --> Eval["real_time_tester.py (Confidence >= 0.70 Filter)"]
    MP -. "Live mode" .-> Eval
    Sample -. "Offline --demo mode" .-> Eval
    Eval -. "Planned serial interface (not implemented)" .-> HW["Jetson Nano -> Arduino + HC-SR04 -> L298N Motors"]
```

## Module Layout

| Path | Responsibility | Notes |
| --- | --- | --- |
| [`smart_wheelchair/config.py`](../smart_wheelchair/config.py) | `Settings.from_env()`, default paths, `DEFAULT_LABELS`, `GESTURE_INTENT_CODES` | Reads process environment variables and optional `.env` |
| [`smart_wheelchair/features.py`](../smart_wheelchair/features.py) | `extract_feature_vector()` & `create_engineered_features()` | Shared 45-feature math for batch DataFrames and single-frame vectors |
| [`smart_wheelchair/data.py`](../smart_wheelchair/data.py) | CSV sanitization, header management, synthetic pose generator | Strips accidental duplicate header rows and non-numeric rows |
| [`smart_wheelchair/training.py`](../smart_wheelchair/training.py) | `train_gesture_model()` | Stratified `RandomForestClassifier` training, report, and JSON metrics |
| [`smart_wheelchair/inference.py`](../smart_wheelchair/inference.py) | `GesturePredictor`, `evaluate_landmark_csv()`, `run_webcam_tester()` | Lazy `cv2`/`mediapipe` imports; offline CSV evaluation without camera |
| [`smart_wheelchair/collection.py`](../smart_wheelchair/collection.py) | `collect_landmarks()` | Interactive webcam capture with non-duplicating CSV headers |
| [`smart_wheelchair/cnn_preprocess.py`](../smart_wheelchair/cnn_preprocess.py) | `prepare_cnn_dataset()` | Reshapes raw landmarks into `(N, 21, 3, 1)` tensors for CNN experiments |
| [`data_collector.py`](../data_collector.py) | Root CLI wrapper for webcam landmark capture | Preserves default `data_collection/landmark_data.csv` output |
| [`feature_engineering.py`](../feature_engineering.py) | Root CLI wrapper + `create_engineered_features` export | Supports `--demo` and `--input`/`--output` overrides |
| [`train_model.py`](../train_model.py) | Root CLI wrapper for RandomForest training | Writes `trained_model/gesture_model.joblib` and `metrics.json` |
| [`real_time_tester.py`](../real_time_tester.py) | Root CLI wrapper for webcam preview or `--demo` / `--input-csv` | Filters predictions below `--confidence` (default `0.70`) |
| [`cnn_data_feature.py`](../cnn_data_feature.py) | Root CLI wrapper for experimental CNN preprocessing | Uses relative project paths and pure NumPy fallback if TensorFlow is absent |

## Engineered Feature Specification (45 Features)

Each input sample has `63` raw coordinates (`x0, y0, z0, ..., x20, y20, z20`) for the 21 MediaPipe hand landmarks. Before extracting features, all landmarks are translated relative to the wrist (`landmark 0`).

1. **Wrist distances (`20` features, `wrist_dist_1`..`wrist_dist_20`)**: Euclidean distance from the wrist to landmarks `1..20`.
2. **Fingertip pairwise distances (`10` features, `tip_dist_4_8`..`tip_dist_16_20`)**: Euclidean distances across all 10 pairs among fingertips `[4, 8, 12, 16, 20]`.
3. **Finger joint angles (`15` features, `finger_0_angle_1`..`finger_4_angle_3`)**: Interior angle in degrees (`[0, 180]`) between consecutive bone vectors along each of the 5 finger chains `(0,1,2,3,4)` through `(0,17,18,19,20)`, with cosine clipped to `[-1.0, 1.0]` for numerical stability.

### Known Modeling Limitation

All 45 engineered features are translation-invariant and **rotation-invariant** distances and internal joint angles. As a result, two gestures that share identical finger curl geometry and differ only by global hand rotation in the image plane cannot be separated unless thumb/finger articulation also differs or orientation features are added.

## Gesture Labels & Intent Codes

| Label (`DEFAULT_LABELS`) | Intent Code (`GESTURE_INTENT_CODES`) | Purpose |
| --- | --- | --- |
| `forward` | `F` | Move wheelchair forward (planned motor command) |
| `stop` | `S` | Halt motion |
| `help` | `HELP` | Caregiver alert / assistance signal |
| `water` | `WATER` | Assistive water request signal |
| `turn_left` | `L` | Turn left (planned motor command) |
| `turn_right` | `R` | Turn right (planned motor command) |

> **Hardware & Deployment Boundary:** Serial command transmission, Arduino firmware, L298N motor control, and HC-SR04 ultrasonic `< 30 cm` safety overrides are **not** committed in this repository. Do not connect predicted outputs to physical wheelchair actuators without an independent hardware emergency stop and supervised bench testing.

## Branch History Note

- **`main` (active):** Contains the engineered-feature RandomForest pipeline, modular `smart_wheelchair/` package, tests, CI, and documentation.
- **`master` (archived 2025 draft):** Contains an earlier 1D-CNN prototype (`model.py`, `preprocess.py`, `train.py`, `evaluate.py`, `infer.py`, `predict.py`) preserved for reference only.
