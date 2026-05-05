"""Recognize CIFAR-10 images with a convolutional neural network.

Original tutorial and notebook by Joseph Lee / Intuitive Deep Learning:
https://github.com/josephlee94/intuitive-deep-learning

Student: Alexander Klusa
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.transform import resize
from tensorflow import keras
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Sequential


CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def build_model() -> Sequential:
    model = Sequential()
    model.add(Input(shape=(32, 32, 3)))
    model.add(Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Flatten())
    model.add(Dense(512, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(10, activation="softmax"))
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--quick", action="store_true", help="Use a small subset for fast verification.")
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Load the original my_cifar10_model.h5 weights instead of training first.",
    )
    args = parser.parse_args()

    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    if args.quick:
        x_train = x_train[:2000]
        y_train = y_train[:2000]
        x_test = x_test[:500]
        y_test = y_test[:500]

    print("x_train shape:", x_train.shape)
    print("y_train shape:", y_train.shape)
    print("First raw label:", int(y_train[0][0]))

    y_train_one_hot = keras.utils.to_categorical(y_train, 10)
    y_test_one_hot = keras.utils.to_categorical(y_test, 10)
    print("First one-hot label:", y_train_one_hot[0].tolist())

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    model = build_model()
    model.summary()

    if args.pretrained:
        original_model = Path(__file__).with_name("my_cifar10_model.h5")
        model.load_weights(original_model)
        history = None
        print("Loaded original trained weights:", original_model.name)
    else:
        history = model.fit(
            x_train,
            y_train_one_hot,
            batch_size=args.batch_size,
            epochs=args.epochs,
            validation_split=0.2,
            verbose=2,
        )

    loss, accuracy = model.evaluate(x_test, y_test_one_hot, verbose=0)

    if history is not None:
        output_model = Path(__file__).with_name("my_cifar10_model_generated.h5")
        model.save(output_model)
        print("Final training accuracy:", round(history.history["accuracy"][-1], 4))
        print("Final validation accuracy:", round(history.history["val_accuracy"][-1], 4))
        print("Saved model:", output_model.name)

    print("Test loss:", round(loss, 4))
    print("Test accuracy:", round(accuracy, 4))

    cat_path = Path(__file__).with_name("cat.jpg")
    image_array = plt.imread(cat_path)
    image_resized = resize(image_array, (32, 32, 3), anti_aliasing=True)
    probabilities = model.predict(np.array([image_resized]), verbose=0)[0]
    top_indexes = np.argsort(probabilities)[-5:][::-1]

    print("Top predictions for cat.jpg:")
    for rank, index in enumerate(top_indexes, start=1):
        print(f"{rank}. {CLASSES[index]}: {probabilities[index]:.4f}")


if __name__ == "__main__":
    main()
