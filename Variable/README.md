# Face Recognition + Object Detection

Real-time webcam app that:
- Detects faces and shows the **person's name** (if registered) or "Unknown"
- Detects and labels **objects** in the scene (YOLOv8)
- Is tuned to run smoothly (threaded capture, throttled/downscaled face
  recognition, lightweight YOLO model)

## 1. Install

**System prerequisite for `dlib`:** on Windows/Linux you need CMake and a C++
compiler installed first.

- Windows: install [CMake](https://cmake.org/download/) and "Desktop
  development with C++" via Visual Studio Build Tools.
- macOS: `xcode-select --install` then `brew install cmake`
- Linux (Debian/Ubuntu): `sudo apt install cmake build-essential`

Then, in the project folder:

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

If `dlib` fails to build from source, install a prebuilt wheel instead:
```bash
pip install dlib-binary
```

The first time you run `main.py`, `ultralytics` will auto-download the
`yolov8n.pt` weights (~6 MB).

## 2. Add people to recognize

**Option A — drop in a photo:** put a clear, front-facing photo in
`known_faces/`, named after the person, e.g. `known_faces/Jane_Doe.jpg`.
The filename (underscores → spaces) becomes the displayed name.

**Option B — capture from webcam:**
```bash
python register_face.py --name "Jane Doe"
```
Press SPACE to capture, ESC to cancel.

**Option C — while the app is running:** press `r`, then type the name in
the terminal.

## 3. Run

```bash
python main.py
```
- `q` — quit
- `r` — register the current frame as a new named face

## 4. Tuning for your machine

All in `main.py`, top of file:

| Setting | Effect |
|---|---|
| `YOLO_MODEL_NAME` | `yolov8n.pt` = fastest/least accurate → `yolov8x.pt` = slowest/most accurate. `yolov8s.pt`/`m.pt` are good middle grounds. |
| `FACE_EVERY_N_FRAMES` | Higher = less lag, but face labels update less often. |
| `FACE_SCALE` | Lower (e.g. 0.2) = faster face detection, but may miss small/far faces. |
| `YOLO_CONF_THRESHOLD` | Higher = fewer false positives, may miss faint detections. |

**If you have an NVIDIA GPU:** install the CUDA build of PyTorch
(see https://pytorch.org/get-started/locally/) — both YOLO and face
recognition (via dlib's CUDA support) will speed up dramatically, and you
can afford a bigger, more accurate model with no lag.

## How the accuracy/speed balance works

- **Faces:** `face_recognition` (dlib's ResNet-based face embeddings) is
  quite accurate out of the box; accuracy issues usually come from blurry/
  angled registration photos — use a clear, front-facing, well-lit photo per
  person. Lower `FACE_MATCH_TOLERANCE` (e.g. 0.45) if you're getting mixed-up
  names among similar-looking people; raise it (e.g. 0.55) if known people
  are showing as "Unknown".
- **Objects:** YOLOv8 is a strong accuracy/speed tradeoff and detects the
  80 COCO classes (person, car, dog, phone, chair, etc.) out of the box. For
  custom objects not in COCO, YOLOv8 supports fine-tuning on your own labeled
  images — ask if you want a training script for that.
