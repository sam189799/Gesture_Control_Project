import cv2
import mediapipe as mp
import os
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ----------------------------
# MODEL PATH
# ----------------------------
model_path = "models/hand_landmarker.task"

print("Model exists:", os.path.exists(model_path))

# ----------------------------
# HAND LANDMARKER SETUP
# ----------------------------
base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3
)

detector = vision.HandLandmarker.create_from_options(options)

# ----------------------------
# FINGER COUNT FUNCTION
# ----------------------------
def count_fingers(hand_landmarks):
    fingers = 0

    # Thumb
    if hand_landmarks[4].x < hand_landmarks[3].x:
        fingers += 1

    # Index
    if hand_landmarks[8].y < hand_landmarks[6].y:
        fingers += 1

    # Middle
    if hand_landmarks[12].y < hand_landmarks[10].y:
        fingers += 1

    # Ring
    if hand_landmarks[16].y < hand_landmarks[14].y:
        fingers += 1

    # Pinky
    if hand_landmarks[20].y < hand_landmarks[18].y:
        fingers += 1

    return fingers

# ----------------------------
# CAMERA SETUP
# ----------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ----------------------------
# MAIN LOOP
# ----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Cannot read frame")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = int(time.time() * 1000)

    result = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    if result.hand_landmarks:

        for hand_landmarks in result.hand_landmarks:

            finger_count = count_fingers(hand_landmarks)

            cv2.putText(
                frame,
                f"Fingers: {finger_count}",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            for landmark in hand_landmarks:

                h, w, _ = frame.shape

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                cv2.circle(
                    frame,
                    (x, y),
                    8,
                    (0, 255, 0),
                    -1
                )

    cv2.imshow("Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ----------------------------
# CLEANUP
# ----------------------------
cap.release()
cv2.destroyAllWindows()