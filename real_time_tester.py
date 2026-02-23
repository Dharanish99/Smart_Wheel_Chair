import cv2
import mediapipe as mp
import numpy as np
import joblib
import pandas as pd
import os

# --- Load the trained model and labels ---
MODEL_FILE = os.path.join('trained_model', 'gesture_model.joblib')
if not os.path.exists(MODEL_FILE):
    print(f"Error: The model file was not found at {MODEL_FILE}. Please check the path.")
    exit()

model = joblib.load(MODEL_FILE)

# Define your gestures/labels in the exact same order as you trained them
LABELS = ['forward', 'stop', 'help', 'water', 'turn_left', 'turn_right']
label_map = {i: label for i, label in enumerate(LABELS)}

# --- Feature Engineering Logic (must be the same as the training script) ---
def create_engineered_features(landmarks):
    # Reshape the 63 values (21 landmarks * 3 coords) into a 21x3 array
    landmark_coords = landmarks.reshape(21, 3) 
    
    # Feature 1: Normalize Coordinates to a Reference Point (Wrist)
    wrist_coords = landmark_coords[0]
    normalized_coords = landmark_coords - wrist_coords
    
    # Feature 2: Euclidean Distances from Reference Point
    distances_from_wrist = np.linalg.norm(normalized_coords[1:], axis=1)
    
    # Feature 3: Distances Between Key Fingertips
    distances_fingertips = []
    fingertip_indices = [4, 8, 12, 16, 20]
    for i in range(len(fingertip_indices)):
        for j in range(i + 1, len(fingertip_indices)):
            dist = np.linalg.norm(normalized_coords[fingertip_indices[i]] - normalized_coords[fingertip_indices[j]])
            distances_fingertips.append(dist)

    # Feature 4: Finger Angles (Vector-based)
    finger_angles = []
    finger_segments = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
    
    for segment in finger_segments:
        for i in range(1, len(segment) - 1):
            v1 = normalized_coords[segment[i]] - normalized_coords[segment[i-1]]
            v2 = normalized_coords[segment[i+1]] - normalized_coords[segment[i]]
            angle = np.degrees(np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)))
            finger_angles.append(angle)

    # Combine all features into a single list
    all_features = np.concatenate([
        distances_from_wrist,
        distances_fingertips,
        finger_angles
    ]).tolist()

    return np.array(all_features).reshape(1, -1) # Reshape for the model's prediction

# --- MediaPipe and OpenCV Setup ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Live testing is active. Perform a gesture in front of the camera.")
print("Press 'q' to quit.")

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
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # --- Extract landmarks and predict ---
            landmarks = np.array([[lmk.x, lmk.y, lmk.z] for lmk in hand_landmarks.landmark]).flatten()
            engineered_features = create_engineered_features(landmarks)
            
            prediction_prob = model.predict_proba(engineered_features)[0]
            prediction_label = model.predict(engineered_features)[0]
            
            # --- Display the prediction ---
            confidence = np.max(prediction_prob)
            
            if confidence > 0.7: # Only show prediction if confidence is high
                predicted_label = prediction_label
                cv2.putText(frame, f"Gesture: {predicted_label} ({confidence*100:.2f}%)", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Waiting for a gesture...", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow('Real-Time Gesture Tester', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Live testing finished.")