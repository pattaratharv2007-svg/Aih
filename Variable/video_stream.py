"""
Threaded video capture.

Reading frames from a webcam with cv2.VideoCapture().read() is blocking and
is the #1 reason webcam apps feel laggy: your processing loop stalls waiting
on I/O. This class reads frames on a background thread so the main loop
always grabs the *latest* frame instantly.
"""

import threading
import time

import cv2


class VideoStream:
    def __init__(self, src=0, width=1280, height=720):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if hasattr(cv2, "CAP_DSHOW") else [cv2.CAP_ANY]
        self.stream = None
        for backend in backends:
            candidate = cv2.VideoCapture(src, backend)
            if candidate.isOpened():
                self.stream = candidate
                break
            candidate.release()

        if self.stream is None:
            raise RuntimeError(
                f"Could not open camera {src}. Close Teams, Zoom, Camera, or another Python process using the webcam."
            )

        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Small buffer = less latency between real world and what you see
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.grabbed, self.frame = self.stream.read()
        if not self.grabbed or self.frame is None:
            self.stream.release()
            raise RuntimeError(
                f"Camera {src} opened but returned no frame. Close other camera apps and try again."
            )

        self.stopped = False
        self.lock = threading.Lock()

        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while not self.stopped:
            grabbed, frame = self.stream.read()
            if not grabbed:
                time.sleep(0.02)
                continue
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=1)
        self.stream.release()
