"""
Training script for AlexNet on CIFAR-10.

Usage:
    python src/train.py

Uses Keras 3 with PyTorch backend for GPU support on Python 3.13.
Requires: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
"""

# ── Set backend BEFORE any keras/tensorflow import ───────────────────────────
import os
os.environ["KERAS_BACKEND"] = "torch"  # Use PyTorch backend for GPU support


import json
import numpy as np
import keras
from keras.utils import to_categorical
from keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger,
)

# Make paths relative to project root regardless of where script is run
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Import model from sibling module
import sys
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
from model import build_alexnet

# ── Hyperparameters ──────────────────────────────────────────────────────────
BATCH_SIZE   = 64
EPOCHS       = 30
NUM_CLASSES  = 10
INPUT_SHAPE  = (32, 32, 3)
RANDOM_SEED  = 42

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# ── Data ─────────────────────────────────────────────────────────────────────

def load_and_preprocess():
    """Load CIFAR-10, normalize and one-hot encode labels."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0

    y_train = to_categorical(y_train, NUM_CLASSES)
    y_test  = to_categorical(y_test,  NUM_CLASSES)

    return (x_train, y_train), (x_test, y_test)


# ── Augmentation & Generator ──────────────────────────────────────────────────

def augment_batch(x):
    """Horizontal flip + random shift on a numpy batch."""
    rng = np.random.default_rng()
    x = x.copy()
    # Horizontal flip
    flip_mask = rng.random(len(x)) > 0.5
    x[flip_mask] = x[flip_mask, :, ::-1, :]
    # Random shift up to 3px
    pad = 3
    x_padded = np.pad(x, ((0,0),(pad,pad),(pad,pad),(0,0)), mode='reflect')
    out = np.empty_like(x)
    for i in range(len(x)):
        dy = rng.integers(0, 2*pad + 1)
        dx = rng.integers(0, 2*pad + 1)
        out[i] = x_padded[i, dy:dy+32, dx:dx+32]
    return out


def batch_generator(x, y, batch_size):
    """Infinite generator yielding augmented batches."""
    n = len(x)
    while True:
        idx = np.random.permutation(n)
        for start in range(0, n - batch_size + 1, batch_size):
            b = idx[start:start + batch_size]
            yield augment_batch(x[b]), y[b]


# ── Callbacks ─────────────────────────────────────────────────────────────────

def get_callbacks():
    return [
        EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=os.path.join(MODELS_DIR, "alexnet_cifar10_best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        CSVLogger(
            filename=os.path.join(RESULTS_DIR, "training_log.csv"),
            append=False,
        ),
    ]

# ── Training ──────────────────────────────────────────────────────────────────

def configure_gpu():
    """Report GPU availability via PyTorch (Keras backend)."""
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU detected: {gpu_name}")
        print(f"CUDA version: {torch.version.cuda}")
    else:
        print("No GPU detected – training on CPU.")


def train():
    configure_gpu()
    keras.utils.set_random_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("=" * 60)
    print("  AlexNet - CIFAR-10 Training")
    print("=" * 60)

    (x_train, y_train), (x_test, y_test) = load_and_preprocess()
    print(f"Train samples : {len(x_train):,}")
    print(f"Test  samples : {len(x_test):,}")

    model = build_alexnet(INPUT_SHAPE, NUM_CLASSES)
    model.summary()

    callbacks = get_callbacks()

    steps = len(x_train) // BATCH_SIZE
    history = model.fit(
        batch_generator(x_train, y_train, BATCH_SIZE),
        steps_per_epoch=steps,
        epochs=EPOCHS,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1,
    )

    # Save final model
    final_path = os.path.join(MODELS_DIR, "alexnet_cifar10_final.keras")
    model.save(final_path)
    print(f"\nModel saved to: {final_path}")

    # Save training history
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history.history, f, indent=2)
    print(f"Training history saved to: {history_path}")

    print("\nTraining complete!")


if __name__ == "__main__":
    train()
