"""Interactive webcam hand-landmark collector."""

from __future__ import annotations

from pathlib import Path
import time

from smart_wheelchair.config import DEFAULT_LABELS
from smart_wheelchair.data import append_landmark_row, ensure_landmark_csv_header
from smart_wheelchair.inference import _import_vision_deps


def collect_landmarks(
    output_csv: Path,
    labels: tuple[str, ...] = DEFAULT_LABELS,
    camera_index: int = 0,
    min_interval_sec: float = 0.05,
) -> int:
    """Capture labeled MediaPipe hand landmarks from a webcam into a CSV file.

    Returns the total number of saved samples during this session.
    """
    if not labels:
        raise ValueError("At least one gesture label is required.")

    cv2, mp = _import_vision_deps()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at camera index {camera_index}.")

    ensure_landmark_csv_header(output_csv)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    label_id = 0
    is_saving = False
    last_save_time = time.time()
    frame_count = 0
    total_saved = 0

    print("Camera is ready. Press 's' to start/stop saving data for each gesture.")
    print("Current gesture to save:", labels[label_id])
    print("Press 'n' to switch to the next gesture. Press 'q' to quit.")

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
                    if is_saving and (time.time() - last_save_time > min_interval_sec):
                        coords = [
                            value
                            for landmark in hand_landmarks.landmark
                            for value in (landmark.x, landmark.y, landmark.z)
                        ]
                        append_landmark_row(output_csv, labels[label_id], coords)
                        frame_count += 1
                        total_saved += 1
                        last_save_time = time.time()
                        cv2.putText(
                            frame,
                            f"SAVING: {labels[label_id]} ({frame_count})",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )

            cv2.putText(
                frame,
                f"Gesture: {labels[label_id]}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
            )
            cv2.imshow("Hand Landmark Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                is_saving = not is_saving
                print(f"Saving toggled to: {is_saving}")
                if is_saving:
                    frame_count = 0
            elif key == ord("n"):
                is_saving = False
                label_id = (label_id + 1) % len(labels)
                print("Switched to gesture:", labels[label_id])
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"Data collection finished. Saved {total_saved} samples to {output_csv}.")

    return total_saved
