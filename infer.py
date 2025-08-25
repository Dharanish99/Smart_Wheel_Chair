import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("../models/gesture_cnn.h5")
GESTURES = ["Forward", "Stop", "Help", "Water", "Turn_Left", "Turn_Right"]

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Flip frame for mirror effect
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract landmark data
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                # Preprocess for CNN
                x_input = np.array(landmarks).reshape(1, -1) / np.max(landmarks)
                x_input = x_input.reshape(x_input.shape[0], x_input.shape[1], 1)

                # Predict
                prediction = model.predict(x_input)
                gesture = GESTURES[np.argmax(prediction)]

                cv2.putText(frame, gesture, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                            1, (0, 255, 0), 2, cv2.LINE_AA)

                # Draw landmarks
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
