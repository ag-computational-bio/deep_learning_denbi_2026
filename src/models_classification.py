import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
from sklearn.ensemble import RandomForestClassifier


def random_forest(seed=42):
    return RandomForestClassifier(n_jobs=-1, random_state=seed, class_weight="balanced")


def binary_descriptor_classifier(n_features):
    return keras.Sequential(
        [
            keras.Input(shape=(n_features,)),
            keras.layers.Dense(8, activation="leaky_relu"),
            keras.layers.Dense(4, activation="leaky_relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ],
        name="binary_descriptor_classifier",
    )


def binary_sequence_classifier(seq_len, n_channels, name="binary_sequence_classifier"):
    return keras.Sequential(
        [
            keras.Input(shape=(seq_len, n_channels)),
            keras.layers.Flatten(),
            keras.layers.Dense(32, activation="leaky_relu"),
            keras.layers.Dense(8, activation="leaky_relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ],
        name=name,
    )


def multiclass_sequence_classifier(seq_len, n_channels, n_classes, name="multiclass_sequence_classifier"):
    return keras.Sequential(
        [
            keras.Input(shape=(seq_len, n_channels)),
            keras.layers.Flatten(),
            keras.layers.Dense(256, activation="leaky_relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(128, activation="leaky_relu"),
            keras.layers.Dropout(0.1),
            keras.layers.Dense(32, activation="leaky_relu"),
            keras.layers.Dense(n_classes, activation="softmax"),
        ],
        name=name,
    )