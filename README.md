# Smart Wheelchair — Hand Gesture Recognition Prototype

**A Python hand-gesture recognition pipeline using MediaPipe 3D hand landmarks, geometric feature engineering, and a confidence-filtered RandomForest classifier.**

This repository currently implements and verifies the **hand-gesture recognition software prototype** (`main` branch). The broader team architecture proposes running inference on a Jetson Nano wired to an Arduino motor controller and ultrasonic obstacle sensors; those hardware sketches and bench-test integrations are **planned work not yet committed to this repository**.

---

## Problem & Scope

Assistive mobility devices often rely on physical joysticks that can be difficult for users with limited fine-motor control. This project explores camera-based hand gesture classification to map static hand poses into discrete mobility and assistance intents:

| Implemented Gesture Label | Intent Code | Description |
| --- | --- | --- |
| `forward` | `F` | Move forward intent |
| `stop` | `S` | Stop / halt intent |
| `turn_left` | `L` | Turn left intent |
| `turn_right` | `R` | Turn right intent |
| `help` | `HELP` | Caregiver assistance request |
| `water` | `WATER` | Water request signal |

> **Safety Boundary:** Predictions below the confidence threshold (`0.70` by default) are suppressed as `WAIT`. Do not connect model outputs to motorized actuators without a physical emergency stop, ultrasonic obstacle override, and supervised bench verification.

---

## Tech Stack

- **Implemented Software Stack (Verified in This Repo):**
  - Python (`3.10`–`3.12` for live MediaPipe webcam capture; `3.10`–`3.14` for offline feature engineering, training, evaluation, and tests)
  - `numpy`, `pandas`, `scikit-learn`, `joblib` (45 geometric features + `RandomForestClassifier`)
  - `opencv-python` + `mediapipe` (`0.10.x`, optional for live webcam capture/preview)
  - `tensorflow` (optional; only needed if training CNN models from `cnn_data_feature.py` tensors)
  - `pytest` + GitHub Actions CI
- **Proposed Hardware Stack (Planned / Not Yet Committed):**
  - Jetson Nano, USB/CSI camera, Arduino, `HC-SR04` ultrasonic sensors, `L298N` motor driver, DC motors, Arduino C++ serial control

---

## Prerequisites

1. **Git** and **Python 3.10–3.12** (recommended if you want live webcam capture with MediaPipe; offline ML & tests also run on Python 3.13–3.14).
2. **Webcam** (optional — only needed for `data_collector.py` and live mode in `real_time_tester.py`; all training and evaluation steps can run offline using [`data/sample_landmarks.csv`](data/sample_landmarks.csv)).
3. **No live web demo** is hosted; evaluation runs locally via CLI.

---

## Quickstart (Fresh Checkout)

### 1. Clone and create a virtual environment

**Windows (PowerShell):**

```powershell
git clone https://github.com/Dharanish99/Smart_Wheel_Chair.git
cd Smart_Wheel_Chair
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt
```

**Linux / macOS (bash):**

```bash
git clone https://github.com/Dharanish99/Smart_Wheel_Chair.git
cd Smart_Wheel_Chair
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt
```

> **Headless / Offline-Only Setup (No Webcam or MediaPipe):** Use `pip install -r requirements-dev.txt` on Python 3.10–3.14.

### 2. Run the offline end-to-end demo (no webcam required)

```bash
python feature_engineering.py --demo
python train_model.py
python real_time_tester.py --demo
```

This extracts 45 geometric features from the checked-in synthetic sample dataset ([`data/sample_landmarks.csv`](data/sample_landmarks.csv), `180` samples across `6` gestures), trains the `RandomForestClassifier` into `trained_model/gesture_model.joblib`, writes evaluation metrics to `trained_model/metrics.json`, and runs confidence-filtered offline inference.

### 3. Live webcam workflow (requires webcam + `requirements.txt`)

```bash
# 1. Capture labeled hand landmarks ('s' = start/stop saving, 'n' = next gesture, 'q' = quit)
python data_collector.py

# 2. Extract 45 geometric features into data_collection/engineered_data.csv
python feature_engineering.py

# 3. Train RandomForest model into trained_model/gesture_model.joblib
python train_model.py

# 4. Run live webcam gesture preview ('q' = quit)
python real_time_tester.py
```

---

## Usage Example & Observed Output

Running the three `--demo` commands locally produced:

```text
$ python feature_engineering.py --demo
Engineering advanced features...
Saved 180 samples (45 features) to data_collection\engineered_data.csv

$ python train_model.py
Training the RandomForestClassifier model...
Training complete (144 train / 36 test samples).

Model Accuracy: 100.00%

Classification Report:
              precision    recall  f1-score   support

     forward       1.00      1.00      1.00         6
        help       1.00      1.00      1.00         6
        stop       1.00      1.00      1.00         6
   turn_left       1.00      1.00      1.00         6
  turn_right       1.00      1.00      1.00         6
       water       1.00      1.00      1.00         6

    accuracy                           1.00        36
   macro avg       1.00      1.00      1.00        36
weighted avg       1.00      1.00      1.00        36
...
Trained model saved to trained_model\gesture_model.joblib
Evaluation metrics saved to trained_model\metrics.json

$ python real_time_tester.py --demo
Offline evaluation on data\sample_landmarks.csv (180 samples):
  Accepted predictions (>= 0.70): 180/180
  Overall accuracy:  100.00%
  Accepted accuracy: 100.00%

Sample predictions (first 6):
  row=  0 true=forward    pred=forward    conf=0.940 intent=F
  row=  1 true=forward    pred=forward    conf=0.980 intent=F
  row=  2 true=forward    pred=forward    conf=0.990 intent=F
```

Optional CNN tensor preparation (`(samples, 21, 3, 1)`):

```bash
python cnn_data_feature.py --demo
# Prepared CNN dataset from data\sample_landmarks.csv:
#   X_train: (144, 21, 3, 1), y_train: (144, 6)
#   X_test:  (36, 21, 3, 1), y_test:  (36, 6)
#   Classes: ['forward', 'help', 'stop', 'turn_left', 'turn_right', 'water']
```

---

## Sample Outputs & Visual Evidence

### Hardware Prototype Built

![Smart Wheelchair 4-wheel hardware prototype chassis with ultrasonic sensors and motor controller connected to laptop](docs/assets/hardware_prototype.jpg)

> **Prototype Context:** 4-wheel hardware chassis built by the team with front and side `HC-SR04` ultrasonic sensors, motor driver/controller electronics, and USB connection to a laptop running Python gesture landmark data. Note that the embedded Arduino/ultrasonic firmware and serial connection code are not committed in this repository (`main` contains the gesture-recognition ML software pipeline).

### Synthetic Software Pipeline Verification

> **Note:** Both charts below are generated from the **synthetic sample dataset** (`data/sample_landmarks.csv`) for offline pipeline verification. They do not represent real-world human-subject benchmarks or Jetson/Arduino hardware trials.

![Synthetic 21-landmark hand skeletons across the 6 gestures](docs/assets/sample_gestures_landmarks.png)

![Synthetic validation split confusion matrix and confidence summary](docs/assets/synthetic_eval_confusion_matrix.png)

---

## Validation Commands

```bash
# Run unit, data-sanitization, pipeline, and CLI tests
pytest -v

# Syntax-check all Python modules
python -m py_compile cnn_data_feature.py data_collector.py feature_engineering.py real_time_tester.py train_model.py

# Run end-to-end offline demo smoke test
python feature_engineering.py --demo && python train_model.py && python real_time_tester.py --demo
```

---

## Configuration & CLI Options

Copy [`config/example.env`](config/example.env) to `.env` to override default paths, camera index, or confidence threshold without editing source code:

| Environment Variable | Default | Description |
| --- | --- | --- |
| `SMART_WHEELCHAIR_DATA_DIR` | `data_collection` | Directory for captured raw & engineered CSVs |
| `SMART_WHEELCHAIR_RAW_CSV` | `data_collection/landmark_data.csv` | Raw 21-landmark dataset path |
| `SMART_WHEELCHAIR_ENGINEERED_CSV` | `data_collection/engineered_data.csv` | 45-feature CSV path |
| `SMART_WHEELCHAIR_SAMPLE_CSV` | `data/sample_landmarks.csv` | Checked-in synthetic demo dataset |
| `SMART_WHEELCHAIR_MODEL_PATH` | `trained_model/gesture_model.joblib` | Trained scikit-learn model file |
| `SMART_WHEELCHAIR_METRICS_PATH` | `trained_model/metrics.json` | Evaluation summary JSON path |
| `SMART_WHEELCHAIR_CONFIDENCE_THRESHOLD` | `0.70` | Minimum probability required to accept a gesture |
| `SMART_WHEELCHAIR_CAMERA_INDEX` | `0` | OpenCV camera index (`cv2.VideoCapture`) |
| `SMART_WHEELCHAIR_LABELS` | `forward,stop,help,water,turn_left,turn_right` | Comma-separated gesture labels in cycle order |

Pass `--help` to any root script (`data_collector.py`, `feature_engineering.py`, `train_model.py`, `real_time_tester.py`, `cnn_data_feature.py`) to inspect CLI overrides.

---

## Project Layout & Documentation

- [`smart_wheelchair/`](smart_wheelchair/) — Reusable package modules (`config.py`, `features.py`, `data.py`, `training.py`, `inference.py`, `collection.py`, `cnn_preprocess.py`)
- [`data/sample_landmarks.csv`](data/sample_landmarks.csv) — Synthetic 180-sample hand-landmark dataset for offline verification
- [`config/example.env`](config/example.env) — Safe environment variable template
- [`tests/`](tests/) — `pytest` suite covering feature extraction, CSV sanitization, training, inference, and CLI contracts
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — GitHub Actions CI running `py_compile`, `pytest`, and demo smoke checks on Python 3.10 and 3.12
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Pipeline diagram, module API notes, 45-feature math, and hardware boundary
- [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) — Safe demonstration boundary and hardware verification checklist

---

## Team Roles & Repository Status

The table below preserves the team's planned module responsibilities alongside what is currently committed in `main` (repository commits on `main` were pushed under `Dharanish99` / `Dharanish R P`):

| Member | Planned Role | Planned Scope | Current Repo Status (`main`) |
| --- | --- | --- | --- |
| Dharanish R P | **Gesture Module Lead** | MediaPipe + OpenCV gesture pipeline | Implemented in `smart_wheelchair/` and root Python scripts |
| Dhaarani M | **Gesture Module Support** | Confidence filtering, robustness, dependencies | Confidence threshold (`0.70`) & `requirements.txt` present; multi-lighting tests needed |
| Sai | **Motor Control Lead** | Arduino + L298N motor control (`F/B/L/R/S`) | Planned — Arduino sketches & wiring diagrams not yet committed |
| Thrish | **Obstacle Detection Lead** | Ultrasonic `HC-SR04` `< 30 cm` stop override | Planned — sensor firmware & calibration docs not yet committed |
| Sri Ashwanth A | **Integration & Documentation Lead** | Jetson-to-Arduino serial integration & docs | Prototype docs in `docs/`; serial integration script not yet committed |

---

## Missing Evidence & Owner Follow-Ups

If you want to add real-world validation artifacts before showcasing the complete hardware system, add these items at the paths below:

1. **Live webcam MediaPipe screenshot or short GIF** showing real hand landmarks and predicted overlay -> save to `docs/assets/live_webcam_demo.png` (or `.gif`) and embed under **Sample Outputs & Visual Evidence** in [`README.md`](README.md).
2. **Real human-subject dataset metrics** (sample counts, lighting/distance conditions, validation accuracy, and latency) -> document in [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) and update the benchmark note in [`README.md`](README.md).
3. **Arduino + L298N + HC-SR04 wiring diagram and firmware sketches** -> commit under `hardware/motor-control/` and `hardware/obstacle-detection/` (or link from [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).
4. **Bench-test stop-latency measurements / demo clip** (`< 30 cm` ultrasonic override verification alongside [`docs/assets/hardware_prototype.jpg`](docs/assets/hardware_prototype.jpg)) -> document results in [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md).
