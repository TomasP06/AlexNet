
import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
from keras import layers


def build_alexnet(input_shape=(32, 32, 3), num_classes=10):

    model = keras.Sequential(name="AlexNet_CIFAR10")

    # --- Block 1 ---
    # Original: Conv 11x11, stride 4. Adapted for 32x32 input.
    model.add(layers.Conv2D(96, kernel_size=3, strides=1, padding="same",
                            activation="relu", input_shape=input_shape,
                            name="conv1"))
    model.add(layers.BatchNormalization(name="bn1"))
    model.add(layers.MaxPooling2D(pool_size=2, strides=2, name="pool1"))

    # --- Block 2 ---
    model.add(layers.Conv2D(256, kernel_size=3, strides=1, padding="same",
                            activation="relu", name="conv2"))
    model.add(layers.BatchNormalization(name="bn2"))
    model.add(layers.MaxPooling2D(pool_size=2, strides=2, name="pool2"))

    # --- Block 3 ---
    model.add(layers.Conv2D(384, kernel_size=3, strides=1, padding="same",
                            activation="relu", name="conv3"))

    # --- Block 4 ---
    model.add(layers.Conv2D(384, kernel_size=3, strides=1, padding="same",
                            activation="relu", name="conv4"))

    # --- Block 5 ---
    model.add(layers.Conv2D(256, kernel_size=3, strides=1, padding="same",
                            activation="relu", name="conv5"))
    model.add(layers.MaxPooling2D(pool_size=2, strides=2, name="pool3"))

    # --- Classifier ---
    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(4096, activation="relu", name="fc1"))
    model.add(layers.Dropout(0.5, name="dropout1"))
    model.add(layers.Dense(4096, activation="relu", name="fc2"))
    model.add(layers.Dropout(0.5, name="dropout2"))
    model.add(layers.Dense(num_classes, activation="softmax", name="output"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    model = build_alexnet()
    model.summary()
