"""
Validation analysis script for Emotions Detector.

Loads the trained model, evaluates on test data, and generates:
- Confusion matrix heatmap
- Per-class accuracy bar chart
- Optionally plots val loss/accuracy curves from training history
"""

import os
import sys
import json

# Suppress TF/CUDA log spam
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf

tf.get_logger().setLevel("ERROR")

# Add scripts dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import get_test_data

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "results", "model")
MODEL_PATH = os.path.join(MODEL_DIR, "final_emotion_model.keras")
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.json")

EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(EMOTION_LABELS))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(EMOTION_LABELS, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(EMOTION_LABELS)

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_per_class_accuracy(y_true, y_pred, save_path):
    """Plot and save a per-class accuracy bar chart."""
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(EMOTION_LABELS, per_class_acc, color="steelblue", edgecolor="navy")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-Class Accuracy")
    ax.grid(axis="y", alpha=0.3)

    for bar, acc in zip(bars, per_class_acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{acc:.1%}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Per-class accuracy chart saved to {save_path}")


def plot_training_history(history, save_path):
    """Plot val loss and val accuracy curves from saved training history."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["val_loss"]) + 1)

    ax1.plot(epochs, history["loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, history["accuracy"], label="Train Accuracy")
    ax2.plot(epochs, history["val_accuracy"], label="Val Accuracy")
    ax2.set_title("Accuracy Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training history curves saved to {save_path}")


def main():
    print("=" * 60)
    print("Emotions Detector — Validation Analysis")
    print("=" * 60)

    # Suppress one-time C++ XLA/absl warnings at the OS fd level
    _saved_fd = os.dup(2)
    _devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull, 2)

    # Load model
    print("\nLoading model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load test data
    print("Loading test data...")
    X_test, y_test = get_test_data()

    # Evaluate (triggers XLA compile)
    loss, accuracy = model.evaluate(X_test, y_test, verbose=1)

    # Restore stderr
    os.dup2(_saved_fd, 2)
    os.close(_saved_fd)
    os.close(_devnull)
    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")

    # Predictions
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=EMOTION_LABELS))

    # Plot confusion matrix
    cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, cm_path)

    # Plot per-class accuracy
    acc_path = os.path.join(MODEL_DIR, "per_class_accuracy.png")
    plot_per_class_accuracy(y_true, y_pred, acc_path)

    # Plot training history if available
    if os.path.exists(HISTORY_PATH):
        print("\nLoading training history...")
        with open(HISTORY_PATH, "r") as f:
            history = json.load(f)
        hist_path = os.path.join(MODEL_DIR, "val_loss_accuracy_curves.png")
        plot_training_history(history, hist_path)
    else:
        print(
            f"\nNote: Training history not found at {HISTORY_PATH}, skipping history plots."
        )

    print("\nDone!")


if __name__ == "__main__":
    main()
