"""
Real-time face recognition (with names) + object detection.

This version uses OpenCV's built-in face detector and local face trainer so it
runs reliably on Windows without requiring a native dlib build.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from torchvision.ops import nms

from video_stream import VideoStream

# ---------------------------------------------------------------------------
# Config — tune these first if you need more speed or more accuracy
# ---------------------------------------------------------------------------
KNOWN_FACES_DIR = "known_faces"
WINDOW_NAME = "Face + Object Detection"

CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

FACE_SCALE = 0.5
FACE_EVERY_N_FRAMES = 4
FACE_MATCH_TOLERANCE = 55.0
FACE_SMOOTHING = 0.65

COCO_MODEL_NAME = "yolov8l.pt"
WORLD_MODEL_NAME = "yolov8l-world.pt"
YOLO_CONF_THRESHOLD = 0.25
YOLO_IOU_THRESHOLD = 0.50
YOLO_EVERY_N_FRAMES = 1
YOLO_IMAGE_SIZE = 1280
USE_TTA = False
COCO_OBJECT_CLASSES = {
    "person", "chair", "bottle", "cup", "book", "backpack", "car", "dog", "cat",
    "keyboard", "laptop", "tv", "mouse",
}
WORLD_PROMPTS = ["computer mouse", "TV remote control", "keyboard", "laptop", "monitor"]
WORLD_DISPLAY_NAMES = {"TV remote control": "remote", "computer mouse": "mouse"}
# Per-class thresholds. Lower values improve recall for small/difficult
# objects; the values below are conservative enough to reduce obvious false positives.
OBJECT_CLASS_CONFIDENCE = {name: 0.30 for name in COCO_OBJECT_CLASSES}
OBJECT_CLASS_CONFIDENCE.update({"computer mouse": 0.40, "TV remote control": 0.40, "monitor": 0.35})
INFERENCE_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

DRAW_FPS = True

CURRENT_FRAME = None
LAST_FACE_BOXES = []
PENDING_FACE_REGISTER = None
REGISTRATION_IN_PROGRESS = False
REGISTRATION_FACE_CROP = None
REGISTRATION_NAME = ""
REGISTRATION_OLD_NAME = ""
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cv2.setUseOptimized(True)


def save_face_crop(face_crop, name, replace_existing=False, sample_count=3):
    """Save a detected face crop to disk under the provided name."""
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    safe_name = "".join(character for character in name.strip().replace(" ", "_") if character not in '<>:"/\\|?*')
    if not safe_name:
        print("Cannot save a face without a valid name.")
        return False
    if replace_existing:
        remove_saved_face(name)
    base_name = safe_name
    counter = 1
    while os.path.exists(os.path.join(KNOWN_FACES_DIR, f"{base_name}.jpg")):
        base_name = f"{safe_name}_{counter}"
        counter += 1

    normalized = cv2.resize(face_crop, (200, 200))
    samples = [
        normalized,
        cv2.convertScaleAbs(normalized, alpha=0.85, beta=0),
        cv2.convertScaleAbs(normalized, alpha=1.15, beta=0),
    ][:max(1, sample_count)]
    for index, sample in enumerate(samples):
        suffix = "" if index == 0 else f"__sample{index}"
        output_path = os.path.join(KNOWN_FACES_DIR, f"{base_name}{suffix}.jpg")
        if not cv2.imwrite(output_path, sample):
            print(f"Failed to save {output_path}")
            return False

    print(f"Saved {len(samples)} face samples — will be recognized as '{name}' from now on.")
    return True


def remove_saved_face(name):
    """Remove the previous image for a renamed person after the new one saves."""
    normalized_name = name.replace(" ", "_").lower()
    for filename in os.listdir(KNOWN_FACES_DIR):
        stem, extension = os.path.splitext(filename)
        if extension.lower() in (".jpg", ".jpeg", ".png") and (
            stem.lower() == normalized_name or stem.lower().startswith(f"{normalized_name}__sample")
        ):
            os.remove(os.path.join(KNOWN_FACES_DIR, filename))


def face_name_from_filename(filename):
    """Convert a face filename to its shared display name."""
    stem = os.path.splitext(filename)[0]
    stem = stem.split("__sample", 1)[0]
    return stem.replace("_", " ")


def on_mouse(event, x, y, flags, param):
    """Register a person by clicking a face box in the live camera feed."""
    global PENDING_FACE_REGISTER
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    for box in LAST_FACE_BOXES:
        top, right, bottom, left, _ = box
        if left <= x <= right and top <= y <= bottom:
            if not REGISTRATION_IN_PROGRESS:
                PENDING_FACE_REGISTER = box
            return


def load_known_faces():
    """Load labeled face images and train an OpenCV LBPH recognizer."""
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

    image_files = [
        f for f in os.listdir(KNOWN_FACES_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if not image_files:
        print("No known faces found yet. Add images to known_faces/ or register one in-app.")
        return None, {}

    if FACE_CASCADE.empty():
        raise RuntimeError("Could not load Haar cascade for face detection.")

    face_images = []
    trained_names = {}
    name_labels = {}
    labels = []

    print("Building face recognizer...")
    for filename in image_files:
        path = os.path.join(KNOWN_FACES_DIR, filename)
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            print(f"  WARNING: could not read {filename}, skipping.")
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detected = FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )
        if len(detected) == 0:
            print(f"  WARNING: no face found in {filename}, skipping.")
            continue

        x, y, w, h = max(detected, key=lambda box: box[2] * box[3])
        face = gray[y:y + h, x:x + w]
        face = cv2.resize(face, (200, 200))
        face_images.append(face)
        name = face_name_from_filename(filename)
        if name not in name_labels:
            name_labels[name] = len(name_labels)
            trained_names[name_labels[name]] = name
        labels.append(name_labels[name])
        print(f"  Loaded: {name}")

    if not face_images:
        print("No usable face images were found in known_faces/.")
        return None, {}

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(face_images, np.array(labels, dtype=np.int32))
    return recognizer, trained_names


def detect_face_boxes(frame):
    small = cv2.resize(frame, (0, 0), fx=FACE_SCALE, fy=FACE_SCALE)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if FACE_CASCADE.empty():
        return []

    detected = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=3,
        minSize=(20, 20),
    )

    scale = 1.0 / FACE_SCALE
    return [(int(y * scale), int((x + w) * scale), int((y + h) * scale), int(x * scale), "Unknown") for (x, y, w, h) in detected]


def detect_face_label(frame, recognizer, names, boxes=None):
    if boxes is None:
        boxes = detect_face_boxes(frame)
    if recognizer is None:
        return boxes

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    results = []
    for (top, right, bottom, left, _) in boxes:
        face = gray[max(0, top):min(frame.shape[0], bottom), max(0, left):min(frame.shape[1], right)]
        if face.size == 0:
            name = "Unknown"
        else:
            face = cv2.resize(face, (200, 200))
            label_id, confidence = recognizer.predict(face)
            name = names.get(int(label_id), "Unknown") if confidence <= FACE_MATCH_TOLERANCE else "Unknown"
        results.append((top, right, bottom, left, name))
    return results


def smooth_face_results(previous, current):
    """Smooth face boxes by matching current detections to recent boxes."""
    if not previous or not current:
        return current

    smoothed = []
    used_previous = set()
    for current_top, current_right, current_bottom, current_left, current_name in current:
        current_center = (
            (current_left + current_right) / 2,
            (current_top + current_bottom) / 2,
        )
        best_index = None
        best_distance = float("inf")
        for index, (top, right, bottom, left, _) in enumerate(previous):
            if index in used_previous:
                continue
            previous_center = ((left + right) / 2, (top + bottom) / 2)
            distance = ((current_center[0] - previous_center[0]) ** 2 + (current_center[1] - previous_center[1]) ** 2) ** 0.5
            if distance < best_distance:
                best_distance = distance
                best_index = index

        if best_index is None:
            smoothed.append((current_top, current_right, current_bottom, current_left, current_name))
            continue

        used_previous.add(best_index)
        previous_top, previous_right, previous_bottom, previous_left, _ = previous[best_index]
        smoothing = FACE_SMOOTHING
        smoothed.append((
            int(previous_top * smoothing + current_top * (1 - smoothing)),
            int(previous_right * smoothing + current_right * (1 - smoothing)),
            int(previous_bottom * smoothing + current_bottom * (1 - smoothing)),
            int(previous_left * smoothing + current_left * (1 - smoothing)),
            current_name,
        ))
    return smoothed


def _to_detection_tuples(results, names, min_conf):
    """Convert an Ultralytics Results object into simple CPU tuples."""
    detections = []

    if results is None or results.boxes is None:
        return detections

    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < min_conf:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        object_name = names[cls_id] if cls_id < len(names) else str(cls_id)

        class_threshold = OBJECT_CLASS_CONFIDENCE.get(
            object_name,
            min_conf,
        )
        if conf < class_threshold:
            continue

        detections.append(
            {
                "box": (x1, y1, x2, y2),
                "name": object_name,
                "conf": conf,
            }
        )

    return detections


def run_object_detection(models, frame):
    """
    Accuracy-first dual-model inference.

    The COCO detector handles common objects with a model trained specifically
    for those categories. YOLO-World is used only for mouse/remote detection.
    TTA is enabled for better robustness.
    """
    coco_model, world_model = models

    coco_result = coco_model(
        frame,
        conf=YOLO_CONF_THRESHOLD,
        iou=YOLO_IOU_THRESHOLD,
        device=INFERENCE_DEVICE,
        imgsz=YOLO_IMAGE_SIZE,
        half=False,
        augment=USE_TTA,
        classes=[i for i, name in coco_model.names.items() if name in COCO_OBJECT_CLASSES],
        verbose=False,
    )[0].cpu()

    world_result = world_model(
        frame,
        conf=YOLO_CONF_THRESHOLD,
        iou=YOLO_IOU_THRESHOLD,
        device=INFERENCE_DEVICE,
        imgsz=YOLO_IMAGE_SIZE,
        half=False,
        augment=USE_TTA,
        verbose=False,
    )[0].cpu()

    detections = []

    # COCO model detections.
    coco_names = coco_model.names
    for det in _to_detection_tuples(
        coco_result,
        coco_names,
        YOLO_CONF_THRESHOLD,
    ):
        # Convert COCO "tv" to our desired display label.
        if det["name"] == "tv":
            det["name"] = "TV"
        detections.append(det)

    # YOLO-World detections.
    world_names = world_model.names
    for det in _to_detection_tuples(
        world_result,
        world_names,
        YOLO_CONF_THRESHOLD,
    ):
        det["name"] = WORLD_DISPLAY_NAMES.get(det["name"], det["name"])
        if det["name"] in ("computer mouse", "TV remote control"):
            detections.append(det)

    return detections


def deduplicate_detections(detections):
    """
    Suppress duplicate boxes of the same displayed class.
    Different classes are intentionally not merged because overlapping
    detections can represent real objects.
    """
    if not detections:
        return []

    final = []
    grouped = {}

    for det in detections:
        grouped.setdefault(det["name"], []).append(det)

    for object_name, group in grouped.items():
        if len(group) == 1:
            final.append(group[0])
            continue

        boxes = []
        scores = []

        for det in group:
            x1, y1, x2, y2 = det["box"]
            boxes.append([x1, y1, x2, y2])
            scores.append(det["conf"])

        keep = nms(
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(scores, dtype=torch.float32),
            YOLO_IOU_THRESHOLD,
        ).tolist()

        for index in keep:
            final.append(group[index])

    return final


def main():
    global CURRENT_FRAME, LAST_FACE_BOXES, PENDING_FACE_REGISTER
    global REGISTRATION_IN_PROGRESS, REGISTRATION_FACE_CROP, REGISTRATION_NAME, REGISTRATION_OLD_NAME

    known_recognizer, known_names = load_known_faces()

    print(f"Loading COCO detector on {INFERENCE_DEVICE}...")
    coco_model = YOLO(COCO_MODEL_NAME)

    # Only keep the COCO classes requested by this application.
    coco_keep_ids = [
        index
        for index, name in coco_model.names.items()
        if name in COCO_OBJECT_CLASSES
    ]
    coco_model_overrides = {"classes": coco_keep_ids}

    print(f"Loading open-vocabulary detector on {INFERENCE_DEVICE}...")
    world_model = YOLO(WORLD_MODEL_NAME)

    # Use descriptive prompts only for the classes that need open-vocabulary
    # detection. An empty background prompt is included as suggested by the
    # official YOLO-World documentation for some scenarios.
    world_model.set_classes(WORLD_PROMPTS + [""])

    detection_models = (coco_model, world_model)

    print(
        f"Accuracy-first mode: imgsz={YOLO_IMAGE_SIZE}, "
        f"conf={YOLO_CONF_THRESHOLD}, FP32, TTA={USE_TTA}, "
        f"detection every frame"
    )

    print("Starting camera...")
    vs = VideoStream(src=CAMERA_INDEX, width=FRAME_WIDTH, height=FRAME_HEIGHT)
    time.sleep(1.0)

    frame_count = 0
    last_face_results = []
    last_object_results = None
    yolo_future = None
    yolo_executor = ThreadPoolExecutor(max_workers=1)
    fps_smoothed = 0.0
    prev_time = time.time()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    print("Running. Press 'q' to quit, 'r' to register the current face, or click a face to add a name.")

    try:
        while True:
            frame = vs.read()
            if frame is None:
                continue
            CURRENT_FRAME = frame
            frame_count += 1

            if frame_count % FACE_EVERY_N_FRAMES == 0:
                detected_boxes = detect_face_boxes(frame)
                if known_recognizer is not None:
                    detected_faces = detect_face_label(frame, known_recognizer, known_names, detected_boxes)
                    last_face_results = smooth_face_results(last_face_results, detected_faces)
                    if not last_face_results and detected_boxes:
                        last_face_results = detected_boxes
                else:
                    last_face_results = smooth_face_results(last_face_results, detected_boxes)
                LAST_FACE_BOXES = last_face_results

            if yolo_future is not None and yolo_future.done():
                try:
                    last_object_results = deduplicate_detections(
                        yolo_future.result()
                    )
                except Exception as error:
                    print(f"Object detection failed: {error}")
                yolo_future = None

            if yolo_future is None and frame_count % YOLO_EVERY_N_FRAMES == 0:
                yolo_future = yolo_executor.submit(
                    run_object_detection,
                    detection_models,
                    frame.copy(),
                )

            if last_object_results is not None:
                for detection in last_object_results:
                    x1, y1, x2, y2 = detection["box"]
                    conf = detection["conf"]
                    object_name = detection["name"]

                    label = f"{object_name} {conf:.2f}"
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (255, 140, 0),
                        2,
                    )
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 140, 0),
                        2,
                    )
            for (top, right, bottom, left, name) in last_face_results:
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                text_size, text_baseline = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                text_width, text_height = text_size
                label_left = max(left, 0)
                label_bottom = max(top - 4, text_height + text_baseline + 4)
                label_top = label_bottom - text_height - text_baseline - 4
                cv2.rectangle(
                    frame,
                    (label_left, label_top),
                    (label_left + text_width + 8, label_bottom),
                    color,
                    cv2.FILLED,
                )
                cv2.putText(frame, name, (label_left + 4, label_bottom - text_baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], 90), (12, 18, 28), cv2.FILLED)
            frame = cv2.addWeighted(overlay, 0.78, frame, 0.22, 0)

            cv2.putText(frame, "VISION", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 190, 255), 2)
            cv2.putText(frame, f"{len(last_face_results)} faces", (18, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2)

            if PENDING_FACE_REGISTER is not None:
                clicked_box = PENDING_FACE_REGISTER
                PENDING_FACE_REGISTER = None
                top, right, bottom, left, clicked_name = clicked_box
                source_frame = CURRENT_FRAME
                face_crop = source_frame[max(top, 0):min(bottom, source_frame.shape[0]), max(left, 0):min(right, source_frame.shape[1])]
                if face_crop.size > 0:
                    REGISTRATION_IN_PROGRESS = True
                    REGISTRATION_FACE_CROP = face_crop.copy()
                    REGISTRATION_OLD_NAME = clicked_name if clicked_name != "Unknown" else ""
                    REGISTRATION_NAME = REGISTRATION_OLD_NAME

            if REGISTRATION_IN_PROGRESS:
                cv2.rectangle(frame, (80, 250), (frame.shape[1] - 80, 360), (30, 30, 30), cv2.FILLED)
                prompt = "Edit name, Enter = save, Esc = cancel" if REGISTRATION_OLD_NAME else "Type name, Enter = save, Esc = cancel"
                cv2.putText(frame, prompt, (110, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, REGISTRATION_NAME + "_", (110, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            if DRAW_FPS:
                now = time.time()
                instant_fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now
                fps_smoothed = fps_smoothed * 0.9 + instant_fps * 0.1
                cv2.putText(frame, f"{fps_smoothed:.1f} FPS", (20, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 2)

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if REGISTRATION_IN_PROGRESS:
                if key == 27:
                    REGISTRATION_IN_PROGRESS = False
                    REGISTRATION_FACE_CROP = None
                    REGISTRATION_NAME = ""
                    REGISTRATION_OLD_NAME = ""
                    print("Registration cancelled.")
                elif key in (8, 127):
                    REGISTRATION_NAME = REGISTRATION_NAME[:-1]
                elif key in (10, 13):
                    if REGISTRATION_NAME.strip() and REGISTRATION_FACE_CROP is not None:
                        try:
                            saved = (
                                REGISTRATION_OLD_NAME == REGISTRATION_NAME
                                or save_face_crop(
                                    REGISTRATION_FACE_CROP,
                                    REGISTRATION_NAME,
                                    replace_existing=bool(REGISTRATION_OLD_NAME),
                                )
                            )
                            if saved:
                                if REGISTRATION_OLD_NAME and REGISTRATION_OLD_NAME != REGISTRATION_NAME:
                                    remove_saved_face(REGISTRATION_OLD_NAME)
                                known_recognizer, known_names = load_known_faces()
                                print(f"Updated name: {REGISTRATION_NAME}")
                        except Exception as error:
                            print(f"Registration failed: {error}")
                    else:
                        print("Registration cancelled: enter a name first.")
                    REGISTRATION_IN_PROGRESS = False
                    REGISTRATION_FACE_CROP = None
                    REGISTRATION_NAME = ""
                    REGISTRATION_OLD_NAME = ""
                elif 32 <= key <= 126 and len(REGISTRATION_NAME) < 40:
                    REGISTRATION_NAME += chr(key)
            elif key == ord("q"):
                break
            elif key == ord("r"):
                if last_face_results and not REGISTRATION_IN_PROGRESS:
                    PENDING_FACE_REGISTER = last_face_results[0]

    finally:
        yolo_executor.shutdown(wait=False, cancel_futures=True)
        vs.stop()
        cv2.destroyAllWindows()
if __name__ == "__main__":
    main()
