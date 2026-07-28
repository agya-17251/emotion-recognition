"""
TensorFlow/Keras emotion classification model.

Builds a CNN architecture compatible with the bundled FER2013 weights and
exposes a simple interface for predicting emotions from face images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential

from utils import EMOTION_LABELS, MODEL_PATH, preprocess_face


def build_emotion_model(
    input_shape: Tuple[int, int, int] = (48, 48, 1),
    num_classes: int = 7,
) -> Sequential:
    """
    Build the CNN architecture used by the bundled pre-trained weights.

    The architecture matches the FER2013 model from GSNCodes/Emotion-Detection-FER2013.
    """
    model = Sequential(
        [
            Conv2D(64, (3, 3), activation="relu", input_shape=input_shape),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            Flatten(),
            Dense(512, activation="relu"),
            Dropout(0.5),
            Dense(256, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ],
        name="emotion_cnn",
    )
    return model


def load_emotion_model(model_path: Path | str | None = None) -> tf.keras.Model:
    """
    Load pre-trained emotion model weights into the expected CNN architecture.

    Weights are loaded with ``load_weights`` for compatibility across TensorFlow
    versions. The full ``.h5`` file from training is supported.
    """
    path = Path(model_path) if model_path else MODEL_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Emotion model not found at {path}. "
            "Run the app once to auto-download, or place emotion_model.h5 "
            "in the models/ directory."
        )

    model = build_emotion_model()

    try:
        model.load_weights(str(path))
        print(f"Loaded emotion model weights from {path}")
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load weights from {path}. The file may be corrupt "
            "or use an incompatible architecture."
        ) from exc

    return model


class EmotionClassifier:
    """Wrapper around the Keras model for single-face emotion prediction."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model = load_emotion_model(model_path)

    def predict(self, face_gray: np.ndarray) -> Tuple[str, float]:
        """
        Predict the emotion for a grayscale face ROI.

        Returns:
            Tuple of (emotion_label, confidence) where confidence is in [0, 1].
        """
        batch = preprocess_face(face_gray)
        probabilities = self.model.predict(batch, verbose=0)[0]
        class_index = int(np.argmax(probabilities))
        confidence = float(probabilities[class_index])
        emotion = EMOTION_LABELS[class_index]
        return emotion, confidence
