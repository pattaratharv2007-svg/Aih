"""
Register a new face.

Run this once per person you want recognized by name:

    python register_face.py --name "John Smith"

It opens the webcam, waits for you to press SPACE when your face is
clearly visible, and saves the photo into known_faces/<name>.jpg.
"""

import argparse
import os

import cv2

KNOWN_FACES_DIR = "known_faces"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Person's name")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    print("Press SPACE to capture, ESC to cancel.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read from camera.")
            break

        cv2.putText(frame, f"Registering: {args.name}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "SPACE = capture, ESC = cancel", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Register Face", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            print("Cancelled.")
            break
        if key == 32:
            safe_name = args.name.strip().replace(" ", "_")
            out_path = os.path.join(KNOWN_FACES_DIR, f"{safe_name}.jpg")
            cv2.imwrite(out_path, frame)
            print(f"Saved {out_path}")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
