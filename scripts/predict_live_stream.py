"""
Live stream emotion prediction for Emotions Detector.

Captures video from webcam (or fallback video file), detects faces,
and predicts emotions in real-time (≥1 prediction/sec).

Expected output:
    Reading video stream ...
    Preprocessing ...
    11:11:11s : Happy , 73%
"""

import os
import sys

# Suppress TF/CUDA log spam (must be set before importing tf)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # ERROR only
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU-only, skip CUDA init
os.environ["ABSL_MIN_LOG_LEVEL"] = "2"  # Suppress absl INFO/WARNING
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"  # Suppress OpenCV warnings
os.environ["XLA_FLAGS"] = "--xla_gpu_cuda_data_dir="  # Suppress XLA warnings

import time
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf

tf.get_logger().setLevel("ERROR")
import absl.logging

absl.logging.set_verbosity(absl.logging.ERROR)

# Add scripts dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "results", "model", "final_emotion_model.keras")
FALLBACK_VIDEO = os.path.join(
    PROJECT_ROOT, "results", "preprocessing_test", "input_video.mp4"
)

EMOTION_MAP = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

# BGR colors for OpenCV overlays.
EMOTION_COLORS = {
    "Angry": (0, 0, 255),
    "Disgust": (0, 128, 0),
    "Fear": (128, 0, 128),
    "Happy": (0, 215, 255),
    "Sad": (255, 0, 0),
    "Surprise": (0, 255, 255),
    "Neutral": (192, 192, 192),
}

# Reuse OpenCV's built-in frontal-face detector for drawing bounding boxes.
_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(_cascade_path)


def main():
    # Suppress one-time C++ XLA/absl warnings at the OS file-descriptor level
    # (Python's sys.stderr redirect doesn't catch C++ writes to fd 2)
    _saved_fd = os.dup(2)
    _devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull, 2)

    # Load model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Warm-up prediction to trigger one-time XLA compilation (while stderr suppressed)
    _dummy = np.zeros((1, 48, 48, 1), dtype=np.float32)
    model.predict(_dummy, verbose=0)

    # Restore real stderr
    os.dup2(_saved_fd, 2)
    os.close(_saved_fd)
    os.close(_devnull)

    # Try webcam — attempt multiple backends for WSL2 compatibility
    cap = None
    using_file = False
    for backend in [cv2.CAP_V4L2, cv2.CAP_ANY]:
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            break
        cap.release()

    if cap is None or not cap.isOpened():
        # No webcam available (common in WSL2 without usbipd USB passthrough)
        print(f"Webcam not available (WSL2 tip: use 'usbipd' to attach USB camera)")
        print(f"Using fallback video: {FALLBACK_VIDEO}")
        cap = cv2.VideoCapture(FALLBACK_VIDEO)
        using_file = True
        if not cap.isOpened():
            print("Error: Could not open any video source.")
            sys.exit(1)

    # Get video FPS for file playback pacing (default 30 if unknown)
    video_fps = cap.get(cv2.CAP_PROP_FPS) if using_file else 0
    if video_fps <= 0:
        video_fps = 30.0
    frame_delay = 1.0 / video_fps if using_file else 0

    print("Reading video stream ...")

    last_prediction_time = 0
    prediction_interval = 1.0  # seconds
    current_text = ""
    current_bbox = None  # (x, y, w, h) for the face currently being tracked
    current_color = (0, 255, 0)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Pace video file playback to real-time speed
            if using_file:
                time.sleep(frame_delay)

            current_time = time.time()

            # Throttle predictions to ~1/sec
            if current_time - last_prediction_time >= prediction_interval:
                print("Preprocessing ...")

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = _face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                )

                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
                    face_crop = gray[y : y + h, x : x + w]
                    face_resized = cv2.resize(face_crop, (48, 48))
                    processed = (
                        face_resized.astype(np.float32).reshape(1, 48, 48, 1) / 255.0
                    )

                    # Predict
                    prediction = model.predict(processed, verbose=0)
                    emotion_idx = np.argmax(prediction[0])
                    confidence = prediction[0][emotion_idx] * 100
                    emotion_name = EMOTION_MAP[emotion_idx]

                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"{timestamp}s : {emotion_name} , {int(confidence)}%")

                    current_text = f"{emotion_name} ({int(confidence)}%)"
                    current_bbox = (x, y, w, h)
                    current_color = EMOTION_COLORS.get(emotion_name, (0, 255, 0))
                else:
                    current_bbox = None

                last_prediction_time = current_time

            # Draw persistent box and label on every frame.
            if current_text and current_bbox is not None:
                x, y, w, h = current_bbox
                cv2.rectangle(frame, (x, y), (x + w, y + h), current_color, 2)

                label_y = y - 10 if y - 10 > 10 else y + 20
                cv2.putText(
                    frame,
                    current_text,
                    (x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    current_color,
                    2,
                )

            # Display frame (if display available)
            try:
                cv2.imshow("Emotion Detector", frame)
                key = cv2.waitKey(1) & 0xFF
                # Quit on 'q' or if window was closed (X button)
                if (
                    key == ord("q")
                    or cv2.getWindowProperty("Emotion Detector", cv2.WND_PROP_VISIBLE)
                    < 1
                ):
                    break
            except cv2.error:
                # No display available (headless environment)
                pass

    except KeyboardInterrupt:
        print("\nStopped by user.")

    cap.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


if __name__ == "__main__":
    main()
