"""
Test evaluation script for Emotions Detector.

Loads the trained model, evaluates on test_with_emotions.csv,
and prints the accuracy.

Expected output: Accuracy on test set: 62%
"""

import os
import sys

# Suppress TF/CUDA log spam
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf

tf.get_logger().setLevel("ERROR")

# Add scripts dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import get_test_data

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "results", "model", "final_emotion_model.keras")


def main():
    # Suppress one-time C++ XLA/absl warnings at the OS fd level
    _saved_fd = os.dup(2)
    _devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull, 2)

    # Load model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load test data
    X_test, y_test = get_test_data()

    # Evaluate (triggers XLA compile on first run)
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    # Restore stderr
    os.dup2(_saved_fd, 2)
    os.close(_saved_fd)
    os.close(_devnull)

    print(f"Accuracy on test set: {int(accuracy * 100)}%")


if __name__ == "__main__":
    main()
