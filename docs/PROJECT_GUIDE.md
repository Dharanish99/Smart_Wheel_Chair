# Smart Wheelchair Prototype & Demo Guide

This guide explains how to demonstrate and verify the implemented gesture-recognition software safely without physical wheelchair hardware.

## What Is Implemented vs. Planned

- **Implemented in `main`:**
  - Webcam landmark capture ([`data_collector.py`](../data_collector.py))
  - Wrist-normalized 45-feature extraction ([`feature_engineering.py`](../feature_engineering.py))
  - RandomForest training and metrics export ([`train_model.py`](../train_model.py))
  - Confidence-filtered live webcam preview and offline CSV evaluation ([`real_time_tester.py`](../real_time_tester.py))
  - Experimental CNN tensor preparation ([`cnn_data_feature.py`](../cnn_data_feature.py))
  - Checked-in synthetic sample dataset ([`data/sample_landmarks.csv`](../data/sample_landmarks.csv)) and environment config template ([`config/example.env`](../config/example.env))
- **Hardware Prototype & Planned Firmware Integration (Firmware Not Committed in `main`):**
  - 4-wheel hardware prototype chassis with ultrasonic (`HC-SR04`) sensors and motor controller electronics (photo: [`docs/assets/hardware_prototype.jpg`](assets/hardware_prototype.jpg))
  - Jetson Nano deployment and FPS benchmarking
  - Serial link to Arduino motor controller (`L298N` + DC motors)
  - Ultrasonic (`HC-SR04`) `< 30 cm` obstacle-override emergency stop firmware

## Safe Offline Demonstration Workflow

Run the complete pipeline from a fresh checkout using the synthetic `data/sample_landmarks.csv` dataset (`180` samples across `forward`, `stop`, `help`, `water`, `turn_left`, `turn_right`):

```bash
python feature_engineering.py --demo
python train_model.py
python real_time_tester.py --demo
python cnn_data_feature.py --demo
```

See [Architecture & Module Reference](ARCHITECTURE.md) for module responsibilities, feature definitions, and [README.md](../README.md) for prerequisite versions and live webcam capture steps.

## Hardware Verification Checklist (Required Before Field Use)

1. Collect and document real human-subject hand landmark recordings under varied lighting and distances (recording dataset provenance and class balance).
2. Verify serial protocol framing and fail-safe timeout behavior between Jetson Nano and Arduino on an elevated test bench (wheels off the ground).
3. Validate ultrasonic obstacle-override stop latency (`< 30 cm`) and a physical hardware emergency-stop switch before any occupied test.
