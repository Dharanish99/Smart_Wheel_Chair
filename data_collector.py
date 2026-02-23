import cv2
import mediapipe as mp
import numpy as np
import os
import time

# --- Setup ---
# Create a folder to store the collected data if it doesn't exist
DATA_FOLDER = 'data_collection'
if not os.path.exists(DATA_FOLDER):
    os.makedirs(DATA_FOLDER)

# Define your gestures/labels
LABELS = ['forward', 'stop', 'help', 'water', 'turn_left', 'turn_right']
label_id = 0  # Start with the first label

# Create the CSV file and write the header
csv_filename = os.path.join(DATA_FOLDER, 'landmark_data.csv')
with open(csv_filename, 'a') as f:
    header = ['label']
    for i in range(21):
        header.extend([f'x{i}', f'y{i}', f'z{i}'])
    f.write(','.join(header) + '\n')

# --- MediaPipe and OpenCV Setup ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0) # '0' for the default webcam
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Camera is ready. Press 's' to start/stop saving data for each gesture.")
print("Current gesture to save:", LABELS[label_id])
print("Press 'n' to switch to the next gesture.")

# --- Main Loop for Data Collection ---
is_saving = False
last_save_time = time.time()
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for a more natural view
    frame = cv2.flip(frame, 1)

    # Convert the frame to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False # To improve performance

    # Process the frame with MediaPipe
    results = hands.process(rgb_frame)
    
    rgb_frame.flags.writeable = True

    # Check for hand landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the landmarks on the frame for visualization
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # --- Data Saving Logic ---
            if is_saving and (time.time() - last_save_time > 0.05): # Save every 50ms
                landmark_data = [LABELS[label_id]]
                for landmark in hand_landmarks.landmark:
                    landmark_data.extend([landmark.x, landmark.y, landmark.z])
                
                with open(csv_filename, 'a') as f:
                    f.write(','.join(map(str, landmark_data)) + '\n')
                
                frame_count += 1
                last_save_time = time.time()
                
                # Show a visual cue that data is being saved
                cv2.putText(frame, f"SAVING: {LABELS[label_id]} ({frame_count})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Display the current gesture to the user
    cv2.putText(frame, f"Gesture: {LABELS[label_id]}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    cv2.imshow('Hand Landmark Data Collector', frame)

    # --- Keyboard Controls ---
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # Press 'q' to quit
        break
    elif key == ord('s'):  # Press 's' to toggle saving
        is_saving = not is_saving
        print(f"Saving toggled to: {is_saving}")
        if is_saving:
            frame_count = 0
            
    elif key == ord('n'):  # Press 'n' to switch to the next gesture
        is_saving = False
        label_id = (label_id + 1) % len(LABELS)
        print("Switched to gesture:", LABELS[label_id])

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
print(f"Data collection finished. Saved to {csv_filename}.")