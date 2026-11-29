import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras


def blosum_regression_model(seq_len, n_channels, name="sequence_regressor") -> keras.Sequential:
    classifier: keras.Sequential = keras.Sequential(
        [
            keras.Input(shape=(seq_len, n_channels)),
            keras.layers.Flatten(),
            keras.layers.Dense(256, activation="leaky_relu"),
            keras.layers.Dropout(0.1),
            keras.layers.Dense(128, activation="leaky_relu"),
            keras.layers.Dropout(0.1),
            keras.layers.Dense(32, activation="leaky_relu"),
            keras.layers.Dense(8, activation="leaky_relu"),
            keras.layers.Dense(1, activation="linear"),
        ],
        name=name,
    )
    return classifier
