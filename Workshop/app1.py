import cv2
import numpy as np


def detect_color(hsv_pixel):
    """
    Detect color from a single HSV pixel.
    """

    h, s, v = hsv_pixel

    # Ignore very dark or low-saturation pixels
    if v < 50:
        return "Black"

    if s < 50:
        return "White" if v > 200 else "Gray"

    # OpenCV Hue range: 0-179

    # Red
    if h < 10 or h >= 170:
        return "Red"

    # Orange
    elif 10 <= h < 20:
        return "Orange"

    # Yellow
    elif 20 <= h < 35:
        return "Yellow"

    # Green
    elif 35 <= h < 85:
        return "Green"

    # Cyan
    elif 85 <= h < 100:
        return "Cyan"

    # Blue
    elif 100 <= h < 130:
        return "Blue"

    # Purple
    elif 130 <= h < 160:
        return "Purple"

    # Pink/Magenta
    else:
        return "Pink"


# Open laptop webcam
cap = cv2.VideoCapture(0)

# Check whether camera opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()


print("Webcam started.")
print("Press 'q' to quit.")


while True:

    # Read frame
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame.")
        break

    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)

    # Get frame dimensions
    height, width, _ = frame.shape

    # Define center detection area
    box_size = 100

    x1 = width // 2 - box_size // 2
    y1 = height // 2 - box_size // 2

    x2 = x1 + box_size
    y2 = y1 + box_size

    # Draw detection box
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (2551, 255, 255),
        2
    )

    # Extract center region
    roi = frame[y1:y2, x1:x2]

    # Convert BGR to HSV
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Calculate average HSV value
    average_hsv = np.mean(hsv, axis=(0, 1)).astype(np.uint8)

    # Detect color
    color_name = detect_color(average_hsv)

    # Get average BGR color for display
    average_bgr = np.mean(roi, axis=(0, 1)).astype(np.uint8)

    # Convert NumPy array to Python tuple
    display_color = tuple(int(x) for x in average_bgr)

    # Display detected color
    cv2.putText(
        frame,
        f"Detected Color: {color_name}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        display_color,
        2
    )

    # Display HSV values
    cv2.putText(
        frame,
        f"HSV: {average_hsv}",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Show webcam
    cv2.imshow("Color Detection", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Release camera
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()