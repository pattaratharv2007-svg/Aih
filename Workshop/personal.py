import cv2
import matplotlib.pyplot as plt


def opencv_gui_available():
    return "GUI:                           NONE" not in cv2.getBuildInformation()


def setup_matplotlib_window():
    plt.ion()
    fig, ax = plt.subplots(num="Face Demo")
    image = ax.imshow([[0]])
    ax.axis("off")
    state = {"quit": False}

    def on_key(event):
        if event.key == "q":
            state["quit"] = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    return fig, ax, image, state


# IP Camera URL
url = "http://10.177.139.249:8080/video"

cap = cv2.VideoCapture(url)

# Check camera connection
if not cap.isOpened():
    print("Error: Cannot open camera stream!")
    exit()


# Load Haar Cascade
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

print("Cascade path:", cascade_path)

face = cv2.CascadeClassifier(cascade_path)

# IMPORTANT: Check if cascade loaded
if face.empty():
    print("Error: Haar Cascade could not be loaded!")
    print("Path:", cascade_path)
    exit()


use_cv_window = opencv_gui_available()
plot_state = None


if not use_cv_window:
    fig, ax, plot_image, plot_state = setup_matplotlib_window()

    print("OpenCV GUI support is unavailable.")
    print("Using Matplotlib preview window instead.")
    print("Press 'q' in the Matplotlib window to exit.")


while True:

    ret, frame = cap.read()

    if not ret:
        print("Error: Cannot read frame from camera.")
        break


    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


    # Detect faces
    faces = face.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )


    # Draw rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )


    # Display video
    if use_cv_window:

        cv2.imshow("Face Demo", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    else:

        if not plt.fignum_exists(fig.number) or plot_state["quit"]:
            break

        plot_image.set_data(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        ax.set_title("Press 'q' in this window to quit")

        fig.canvas.draw_idle()
        plt.pause(0.001)


# Release camera
cap.release()


if use_cv_window:
    cv2.destroyAllWindows()
else:
    plt.close("all")