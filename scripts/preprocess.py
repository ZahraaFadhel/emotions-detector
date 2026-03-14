"""
Preprocessing module for Emotions Detector.

Provides:
- CSV data loading and splitting (train/val/test)
- Data augmentation via ImageDataGenerator
- Video frame preprocessing (face detection + crop + resize)
- __main__ block for preprocessing test on input_video.mp4
"""

import os
import sys
import json

# Suppress TF/CUDA log spam
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─── Constants ───────────────────────────────────────────────────────────────
NUM_CLASSES = 7
IMG_SIZE = 48
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)
RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
)
MODEL_PATH = os.path.join(RESULTS_DIR, "model", "final_emotion_model.keras")

EMOTION_MAP = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

# ─── 1A: CSV Data Loading ───────────────────────────────────────────────────


def load_csv_data(csv_path):
    """
    Parse a FER2013-format CSV file.

    Returns:
        X: np.ndarray of shape (N, 48, 48, 1), float32, normalized [0, 1]
        y: np.ndarray of shape (N, 7), one-hot encoded
    """
    df = pd.read_csv(csv_path)
    pixels = df["pixels"].values
    emotions = df["emotion"].values

    X = np.zeros((len(pixels), IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    for i, pixel_str in enumerate(pixels):
        pixel_arr = np.fromstring(pixel_str, sep=" ", dtype=np.float32)
        X[i] = pixel_arr.reshape(IMG_SIZE, IMG_SIZE, 1)

    X /= 255.0
    y = to_categorical(emotions, num_classes=NUM_CLASSES)
    return X, y


def get_train_val_data():
    """
    Load train.csv and split into 80/20 train/val.

    Returns:
        X_train, y_train, X_val, y_val
    """
    csv_path = os.path.join(DATA_DIR, "train.csv")
    X, y = load_csv_data(csv_path)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y.argmax(axis=1)
    )
    return X_train, y_train, X_val, y_val


def get_test_data():
    """
    Load test_with_emotions.csv.

    Returns:
        X_test, y_test
    """
    csv_path = os.path.join(DATA_DIR, "test_with_emotions.csv")
    return load_csv_data(csv_path)


# ─── Data Augmentation ──────────────────────────────────────────────────────


def get_datagen():
    """
    Return an ImageDataGenerator for training augmentation.
    """
    return ImageDataGenerator(
        rotation_range=15,
        horizontal_flip=True,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
    )


# ─── 1B: Video Frame Preprocessing ──────────────────────────────────────────

# Load The Haar Cascade (pre-trained face detector from OpenCV)
_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(_cascade_path)


def preprocess_frame(frame):
    """
    Detect a face in a BGR frame and return a preprocessed 48x48 grayscale crop.

    Args:
        frame: BGR image (np.ndarray)

    Returns:
        np.ndarray of shape (1, 48, 48, 1), float32, normalized [0, 1]
        or None if no face is detected.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    if len(faces) == 0:  # Check if the frame contain a face or not
        return None

    # Take the largest face
    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    face_crop = gray[y : y + h, x : x + w]
    face_resized = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))
    face_normalized = face_resized.astype(np.float32) / 255.0
    return face_normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)


# ─── 1C: Preprocessing Test ─────────────────────────────────────────────────

if __name__ == "__main__":
    video_path = os.path.join(RESULTS_DIR, "preprocessing_test", "input_video.mp4")
    output_dir = os.path.join(RESULTS_DIR, "preprocessing_test")
    emotions_json_path = os.path.join(output_dir, "detected_emotions.json")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        sys.exit(1)

    if not os.path.exists(video_path):
        print(f"Error: Video not found at {video_path}")
        sys.exit(1)

    model = tf.keras.models.load_model(MODEL_PATH)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30  # fallback

    frame_interval = int(fps)  # 1 frame per second
    frame_idx = 0
    saved_count = 0
    detected = []

    print(f"Processing video: {video_path} (FPS={fps:.1f})")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            result = preprocess_frame(frame)
            if result is not None:
                prediction = model.predict(result, verbose=0)
                emotion_idx = int(np.argmax(prediction[0]))
                emotion_name = EMOTION_MAP.get(emotion_idx, "Unknown")
                confidence = float(prediction[0][emotion_idx])

                # Convert back to uint8 for saving
                img = (result.squeeze() * 255).astype(np.uint8)
                image_name = f"image{saved_count}.png"
                save_path = os.path.join(output_dir, image_name)
                cv2.imwrite(save_path, img)
                detected.append(
                    {
                        "image_name": image_name,
                        "emotion": emotion_name,
                        "confidence": round(confidence, 4),
                    }
                )
                print(f"  Saved {save_path} -> {emotion_name} ({confidence:.2%})")
                saved_count += 1
            else:
                print(f"  Frame {frame_idx}: no face detected, skipping")

        frame_idx += 1

    cap.release()
    with open(emotions_json_path, "w", encoding="utf-8") as f:
        json.dump(detected, f, indent=2)

    print(f"Done. Saved {saved_count} preprocessed face images.")
    print(f"Emotion labels JSON: {emotions_json_path}")
