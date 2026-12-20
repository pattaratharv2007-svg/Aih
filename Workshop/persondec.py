import cv2
import matplotlib.pyplot as plt


def opencv_gui_available():
    return "GUI:                           NONE" not in cv2.getBuildInformation()


def setup_matplotlib_window():
    plt.ion()
    fig, ax = plt.subplots(num="Smooth Person Detection")
    image = ax.imshow([[0]])
    ax.axis("off")
    state = {"quit": False}

    def on_key(event):
        if event.key == "q":
            state["quit"] = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    return fig, ax, image, state

url = "http://10.177.139.249:8080/video"

cap = cv2.VideoCapture(url)

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

frame_count = 0
boxes = []
use_cv_window = opencv_gui_available()
plot_state = None

if not use_cv_window:
    fig, ax, plot_image, plot_state = setup_matplotlib_window()
    print("OpenCV GUI support is unavailable. Using a Matplotlib preview window instead.")
    print("Press 'q' in the Matplotlib window or close it to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Downscale for speed
    small = cv2.resize(frame, (640, 360))

    # Run detection every 5 frames
    if frame_count % 5 == 0:
        boxes, _ = hog.detectMultiScale(small,
                                        winStride=(8,8),
                                        padding=(8,8),
                                        scale=1.05)

    # Draw boxes
    for (x,y,w,h) in boxes:
        cv2.rectangle(small,(x,y),(x+w,y+h),(255,0,0),2)
        cv2.putText(small,"Person",(x,y-5),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)

    if use_cv_window:
        cv2.imshow("Smooth Person Detection", small)

        if cv2.waitKey(1) == ord('q'):
            break
    else:
        if not plt.fignum_exists(fig.number) or plot_state["quit"]:
            break

        plot_image.set_data(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        ax.set_title("Press 'q' in this window to quit")
        fig.canvas.draw_idle()
        plt.pause(0.001)

cap.release()

if use_cv_window:
    cv2.destroyAllWindows()
else:
    plt.close("all")

