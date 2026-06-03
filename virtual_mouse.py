import cv2
import mediapipe as mp
import pyautogui
import time
import os

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# -----------------------------
# MODEL PATH
# -----------------------------
model_path = "models/hand_landmarker.task"

if not os.path.exists(model_path):
    print("Model file not found!")
    exit()

# -----------------------------
# MEDIAPIPE SETUP
# -----------------------------
base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)

# -----------------------------
# SCREEN SIZE
# -----------------------------
screen_w, screen_h = pyautogui.size()

# -----------------------------
# CAMERA
# -----------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# -----------------------------
# SETTINGS
# -----------------------------
pyautogui.FAILSAFE = False

prev_time = time.time()
last_click_time = 0

# -----------------------------
# HAND CONNECTIONS
# -----------------------------
connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

# -----------------------------
# MAIN LOOP
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Cannot read frame")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int(time.time() * 1000)

    result = detector.detect_for_video(
        mp_image,
        timestamp
    )

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        points = []

        h, w, _ = frame.shape

        # Draw all 21 landmarks
        for landmark in hand:

            x = int(landmark.x * w)
            y = int(landmark.y * h)

            points.append((x, y))

            cv2.circle(
                frame,
                (x, y),
                6,
                (0, 0, 255),   # red dots
                -1
            )

        # Draw skeleton
        for start, end in connections:

            cv2.line(
                frame,
                points[start],
                points[end],
                (255, 255, 255),
                2
            )

        # -----------------------------
        # MOUSE MOVEMENT
        # -----------------------------
        index_tip = hand[8]

        screen_x = int(index_tip.x * screen_w)
        screen_y = int(index_tip.y * screen_h)

        pyautogui.moveTo(screen_x, screen_y)

        # -----------------------------
        # CLICK GESTURE
        # -----------------------------
        thumb_tip = hand[4]

        ix = int(index_tip.x * w)
        iy = int(index_tip.y * h)

        tx = int(thumb_tip.x * w)
        ty = int(thumb_tip.y * h)

        distance = ((ix - tx) ** 2 + (iy - ty) ** 2) ** 0.5

        cv2.line(frame, (ix, iy), (tx, ty), (0, 255, 0), 2)

        cv2.putText(
            frame,
            f"Distance: {int(distance)}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Click when thumb and index come close
        if distance < 50:

            current_time = time.time()

            if current_time - last_click_time > 0.5:

                pyautogui.click()

                cv2.putText(
                    frame,
                    "CLICK",
                    (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                last_click_time = current_time

    # -----------------------------
    # FPS
    # -----------------------------
    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.imshow("Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# CLEANUP
# -----------------------------
cap.release()
cv2.destroyAllWindows()