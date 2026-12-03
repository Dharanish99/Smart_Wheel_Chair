# 🦾 Smart Wheelchair (Gesture + Obstacle Detection)

[**Placement and demo guide**](docs/PLACEMENT_GUIDE.md)

## 🚀 Overview
This project is a **gesture-controlled smart wheelchair** powered by **Jetson Nano** for hand gesture recognition and **Arduino** for motor + obstacle detection.  
Users control the wheelchair with **hand gestures**. Built-in **ultrasonic sensors** ensure safety by preventing collisions.  

---

## 🛠 Features
- 🎮 **Hand Gesture Control** (Forward, Backward, Left, Right, Stop)  
- 🛑 **Obstacle Detection** with ultrasonic sensors  
- ⚡ Real-time Jetson Nano + Arduino integration  
- 🔒 Fail-safe Emergency Stop  



## 👥 Team Roles

| Member | Role | Responsibility |
|--------|------|----------------|
| Dharanish R P | **Gesture Module Lead** | Implement Mediapipe + OpenCV for hand gesture detection |
| Dhaarani M | **Gesture Module Support** | Optimize recognition accuracy & map gestures to commands |
| Sai | **Motor Control Lead** | Arduino + L298N + Motors, movement logic |
| Thrish | **Obstacle Detection Lead** | Ultrasonic sensors + auto-stop safety |
| Sri Ashwanth A | **Integration & Documentation Lead** | Repo management, testing, final integration |

---

## ⚙️ Tech Stack
- **Hardware:** Jetson Nano, Arduino, Camera, Ultrasonic Sensors, L298N Motor Driver, DC Motors  
- **Software:** Python (Mediapipe, OpenCV), Arduino C++  

---
---

## 1. Gesture Module Lead (Dharanish R P)

Main Goal: Build the gesture recognition system on Jetson Nano using Mediapipe.
Responsibilities:

Set up Jetson Nano with Python, OpenCV, and Mediapipe.

Implement hand tracking (detect hand landmarks).

Define gestures → Forward (👆), Left (👈), Right (👉), Stop (✋), Backward (👊).

Map gestures into text commands (F, B, L, R, S).

Ensure real-time detection (<0.5s response).

Save testing scripts + results in gesture-control/.

Document how to run the gesture module in its README.


## 2. Gesture Module Support (Dhaarani M)

Main Goal: Assist Lead to improve accuracy and robustness of gestures.
Responsibilities:

Work on gesture filtering to avoid false positives (e.g., accidental hand waves).

Add confidence threshold (ignore low-confidence predictions).

Optimize code for Jetson Nano (reduce CPU/GPU usage).

Test under different lighting and distances.

Write requirements.txt with dependencies.

Prepare a short guide on adding new gestures if needed.


## 3. Motor Control Lead (Sai)

Main Goal: Build Arduino + Motor Driver system to execute movement.
Responsibilities:

Connect Arduino → L298N Motor Driver → DC motors.

Write Arduino code to accept commands (F, B, L, R, S) from Jetson.

Test manual motor control (before integration).

Ensure smooth turning and safe braking distance.

Add support for PWM speed control (optional).

Document wiring diagrams and Arduino setup in motor-control/.

## 4. Obstacle Detection Lead (Thrishna)

Main Goal: Implement safety system with ultrasonic sensors.
Responsibilities:

Connect ultrasonic sensors (HC-SR04) to Arduino.

Write Arduino code to constantly check for obstacles (front + sides).

Implement logic: If distance < 30cm → override command with Stop.

Test in different environments (wall, person, object).

Combine code with motor control module.

Document sensor setup and calibration in obstacle-detection/.


## 5. Integration & Documentation Lead (Sri Ashwanth A)

Main Goal: Ensure all modules work together + manage repo & presentation.
Responsibilities:

Set up GitHub repo with folder structure.

Manage code merges (from gesture, motor, obstacle teams).

Write integration code: Jetson (Python) sends serial commands → Arduino (motors + obstacle check).

Debug conflicts (gesture vs. obstacle vs. motor).

Prepare final project documentation (docs/ folder).

Design system architecture diagrams + workflow charts.
