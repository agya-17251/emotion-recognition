"""
Face detection and emotion recognition pipeline.

Uses OpenCV Haar cascades for multi-face detection and a Keras CNN for
emotion classification on each detected face region.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from model import EmotionClassifier
from utils import (
    HAAR_CASCADE_PATH,
    clip_roi,
    draw_face_annotation,
    ensure_haar_cascade,
)


@dataclass
class FacePrediction:
    """Prediction result for a single detected face."""

    x: int
    y: int
    w: int
    h: int
    emotion: str
    confidence: float


class FaceEmotionDetector:
    """Detect faces in frames and classify their emotions."""

    def __init__(
        self,
        cascade_path: str | None = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (30, 30),
    ) -> None:
        cascade_file = cascade_path or str(ensure_haar_cascade())
        self.face_cascade = cv2.CascadeClassifier(cascade_file)

        if self.face_cascade.empty():
            raise RuntimeError(
                f"Failed to load Haar cascade from {cascade_file}. "
                "The XML file may be missing or invalid."
            )

        self.classifier = EmotionClassifier()
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect_faces(self, gray_frame: np.ndarray) -> np.ndarray:
        """
        Detect faces in a grayscale frame.

        Returns:
            NumPy array of shape (N, 4) with rows [x, y, w, h].
            Empty array when no faces are found.
        """
        faces = self.face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if faces is None or len(faces) == 0:
            return np.empty((0, 4), dtype=np.int32)

        return faces

    def process_frame(self, frame: np.ndarray) -> List[FacePrediction]:
        """
        Detect all faces in a BGR frame and predict emotions.

        Safe to call when no faces are present; returns an empty list.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(gray)
        predictions: List[FacePrediction] = []

        for (x, y, w, h) in faces:
            x, y, w, h = clip_roi(frame.shape, int(x), int(y), int(w), int(h))
            if w <= 0 or h <= 0:
                continue

            face_roi = gray[y : y + h, x : x + w]
            if face_roi.size == 0:
                continue

            emotion, confidence = self.classifier.predict(face_roi)
            predictions.append(
                FacePrediction(
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    emotion=emotion,
                    confidence=confidence,
                )
            )

        return predictions

    def annotate_frame(
        self,
        frame: np.ndarray,
        predictions: List[FacePrediction],
    ) -> np.ndarray:
        """Draw bounding boxes and labels for all face predictions."""
        annotated = frame.copy()
        for prediction in predictions:
            draw_face_annotation(
                annotated,
                prediction.x,
                prediction.y,
                prediction.w,
                prediction.h,
                prediction.emotion,
                prediction.confidence,
            )
        return annotated
