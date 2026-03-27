
# ── Set backend BEFORE any keras import ─────────────────────────────────
import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import keras
from keras.utils import to_categorical
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# Paths
ROOT_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")

os.makedirs(PLOTS_DIR, exist_ok=True)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

NUM_CLASSES = 10


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_test_data():
    (_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
    x_test = x_test.astype("float32") / 255.0
    y_test_cat = to_categorical(y_test, NUM_CLASSES)
    return x_test, y_test.flatten(), y_test_cat


def plot_training_history(history: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("AlexNet – CIFAR-10 Training History", fontsize=14, fontweight="bold")

    # Accuracy
    axes[0].plot(history["accuracy"],     label="Train Accuracy", linewidth=2)
    axes[0].plot(history["val_accuracy"], label="Val Accuracy",   linewidth=2, linestyle="--")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history["loss"],     label="Train Loss", linewidth=2)
    axes[1].plot(history["val_loss"], label="Val Loss",   linewidth=2, linestyle="--")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "training_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training history plot: {path}")


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CIFAR10_CLASSES,
        yticklabels=CIFAR10_CLASSES,
        ax=ax,
    )
    ax.set_title("Confusion Matrix – AlexNet CIFAR-10", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def evaluate():
    print("=" * 60)
    print("  AlexNet - CIFAR-10 Evaluation")
    print("=" * 60)

    # Load best model
    model_path = os.path.join(MODELS_DIR, "alexnet_cifar10_best.keras")
    if not os.path.exists(model_path):
        # Fallback to final
        model_path = os.path.join(MODELS_DIR, "alexnet_cifar10_final.keras")
    print(f"Loading model: {model_path}")
    model = keras.models.load_model(model_path)

    # Load test data
    x_test, y_true, y_test_cat = load_test_data()
    print(f"Test samples: {len(x_test):,}")

    # Predictions
    y_prob = model.predict(x_test, batch_size=128, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)

    # ── Metrics ──
    acc       = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted")
    recall    = recall_score(y_true, y_pred, average="weighted")
    f1        = f1_score(y_true, y_pred, average="weighted")
    loss, _   = model.evaluate(x_test, y_test_cat, verbose=0)

    metrics = {
        "test_accuracy":          round(float(acc),       4),
        "test_loss":              round(float(loss),      4),
        "weighted_precision":     round(float(precision), 4),
        "weighted_recall":        round(float(recall),    4),
        "weighted_f1_score":      round(float(f1),        4),
    }
    print("\n-- Global Metrics --")
    for k, v in metrics.items():
        print(f"  {k:<28}: {v}")

    # Save metrics JSON
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved: {metrics_path}")

    # ── Classification Report ──
    report = classification_report(
        y_true, y_pred, target_names=CIFAR10_CLASSES, digits=4
    )
    print("\n-- Classification Report --")
    print(report)

    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("AlexNet – CIFAR-10 Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
    print(f"Classification report saved: {report_path}")

    # ── Plots ──
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        plot_training_history(history)

    plot_confusion_matrix(y_true, y_pred)

    print("\nEvaluation complete!")


if __name__ == "__main__":
    evaluate()
