"""Predict house prices with a Keras neural network.

Original tutorial and notebook by Joseph Lee / Intuitive Deep Learning:
https://github.com/josephlee94/intuitive-deep-learning

Student: Alexander Klusa
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from tensorflow.keras import Input
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential


def build_model() -> Sequential:
    model = Sequential(
        [
            Input(shape=(10,)),
            Dense(32, activation="relu"),
            Dense(32, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="sgd", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    data_path = Path(__file__).with_name("housepricedata.csv")
    df = pd.read_csv(data_path)
    dataset = df.values
    x = dataset[:, 0:10]
    y = dataset[:, 10]

    scaler = preprocessing.MinMaxScaler()
    x_scaled = scaler.fit_transform(x)

    x_train, x_val_and_test, y_train, y_val_and_test = train_test_split(
        x_scaled, y, test_size=0.3, random_state=42
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_val_and_test, y_val_and_test, test_size=0.5, random_state=42
    )

    print("Data shapes:")
    print("x_train:", x_train.shape, "x_val:", x_val.shape, "x_test:", x_test.shape)
    print("y_train:", y_train.shape, "y_val:", y_val.shape, "y_test:", y_test.shape)

    model = build_model()
    history = model.fit(
        x_train,
        y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(x_val, y_val),
        verbose=2,
    )
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

    print("Final training accuracy:", round(history.history["accuracy"][-1], 4))
    print("Final validation accuracy:", round(history.history["val_accuracy"][-1], 4))
    print("Test loss:", round(loss, 4))
    print("Test accuracy:", round(accuracy, 4))


if __name__ == "__main__":
    main()
