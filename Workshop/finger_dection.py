import cv2
import mediapipe as mp
import numpy as np

# -----------------------------
# MediaPipe Setup
# -----------------------------
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mpDraw = mp.solutions.drawing_utils

# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

# Get camera resolution
ret, frame = cap.read()

if not ret:
    print("Cannot access webcam!")
    exit()

height, width, _ = frame.shape

# Blank Canvas
canvas = np.zeros((height, width, 3), dtype=np.uint8)

# Previous point
prev_x = None
prev_y = None

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            mpDraw.draw_landmarks(
                frame,
                handLms,
                mpHands.HAND_CONNECTIONS
            )

            lm = handLms.landmark

            # Index Finger Tip
            index_x = int(lm[8].x * width)
            index_y = int(lm[8].y * height)

            # Index Finger PIP Joint
            index_pip_y = int(lm[6].y * height)

            # Middle Finger Tip
            middle_tip_y = int(lm[12].y * height)

            # Middle Finger PIP
            middle_pip_y = int(lm[10].y * height)

            # Draw only when Index finger is UP
            if index_y < index_pip_y and middle_tip_y > middle_pip_y:

                cv2.circle(frame, (index_x, index_y), 8, (0,255,0), -1)

                if prev_x is None:
                    prev_x, prev_y = index_x, index_y

                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (index_x, index_y),
                    (0,255,255),
                    5
                )

                prev_x, prev_y = index_x, index_y

            else:

                prev_x = None
                prev_y = None

    # Merge Drawing with Camera
    output = cv2.add(frame, canvas)

    cv2.putText(
        output,
        "Press C = Clear | Q = Quit",
        (10,30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,0,255),
        2
    )

    cv2.imshow("Air Canvas", output)

    key = cv2.waitKey(1)

    if key == ord('c'):
        canvas[:] = 0

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()