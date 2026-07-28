"""
Shared utilities for the face emotion recognition application.

Provides project paths, emotion labels, FPS tracking, face preprocessing,
on-screen annotations, and asset validation/download helpers.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Project paths and constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "emotion_model.h5"
HAAR_CASCADE_PATH = PROJECT_ROOT / "haarcascade_frontalface_default.xml"

# Class order used by the bundled GSNCodes FER2013 pre-trained weights.
EMOTION_LABELS: Tuple[str, ...] = (
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
)

MODEL_DOWNLOAD_URL = (
    "https://github.com/GSNCodes/Emotion-Detection-FER2013/raw/master/"
    "emotion_detection_model.h5"
)
HAAR_CASCADE_DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/data/"
    "haarcascades/haarcascade_frontalface_default.xml"
)

# BGR colors for OpenCV drawing.
BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
TEXT_BG_COLOR = (0, 120, 0)
FPS_COLOR = (0, 255, 255)

FACE_INPUT_SIZE = (48, 48)


class FPSCounter:
    """Rolling FPS calculator based on recent frame timestamps."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._timestamps: list[float] = []

    def tick(self) -> float:
        """Record a frame and return the current average FPS."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) > self.window_size:
            self._timestamps.pop(0)

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0

        return (len(self._timestamps) - 1) / elapsed


def preprocess_face(face_gray: np.ndarray) -> np.ndarray:
    """
    Prepare a grayscale face ROI for the CNN.

    Steps: resize to 48x48, cast to float32, add batch and channel dims.

    The bundled model was trained on raw grayscale pixel values (0-255),
    so values are not normalized to [0, 1].
    """
    if face_gray.size == 0:
        raise ValueError("Cannot preprocess an empty face region.")

    resized = cv2.resize(face_gray, FACE_INPUT_SIZE)
    pixels = resized.astype("float32")
    return np.expand_dims(np.expand_dims(pixels, axis=-1), axis=0)


def draw_face_annotation(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    emotion: str,
    confidence: float,
) -> None:
    """Draw a green bounding box and emotion label above the detected face."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), BOX_COLOR, 2)

    label = f"{emotion}: {confidence * 100:.1f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    text_x = x
    text_y = max(y - 10, text_h + baseline + 4)
    box_top = text_y - text_h - baseline - 4
    box_bottom = text_y + baseline

    cv2.rectangle(
        frame,
        (text_x, box_top),
        (text_x + text_w + 6, box_bottom),
        TEXT_BG_COLOR,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (text_x + 3, text_y),
        font,
        font_scale,
        TEXT_COLOR,
        thickness,
        cv2.LINE_AA,
    )


def draw_fps(frame: np.ndarray, fps: float) -> None:
    """Display the current FPS in the top-left corner."""
    label = f"FPS: {fps:.1f}"
    cv2.putText(
        frame,
        label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        FPS_COLOR,
        2,
        cv2.LINE_AA,
    )


def draw_status_message(frame: np.ndarray, message: str) -> None:
    """Display a status message when no faces are detected."""
    cv2.putText(
        frame,
        message,
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )


def _download_file(url: str, destination: Path) -> None:
    """Download a remote file to the given destination path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {destination.name} from {url} ...")

    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except urllib.error.URLError as exc:
        raise FileNotFoundError(
            f"Failed to download {destination.name}: {exc}"
        ) from exc

    destination.write_bytes(data)
    print(f"Saved {destination}")


def ensure_haar_cascade() -> Path:
    """
    Return the Haar cascade path, downloading or copying from OpenCV if needed.
    """
    if HAAR_CASCADE_PATH.exists():
        return HAAR_CASCADE_PATH

    bundled = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if bundled.exists():
        HAAR_CASCADE_PATH.write_bytes(bundled.read_bytes())
        print(f"Copied Haar cascade from OpenCV to {HAAR_CASCADE_PATH}")
        return HAAR_CASCADE_PATH

    _download_file(HAAR_CASCADE_DOWNLOAD_URL, HAAR_CASCADE_PATH)
    return HAAR_CASCADE_PATH


def ensure_emotion_model() -> Path:
    """Return the emotion model path, downloading weights if missing."""
    if MODEL_PATH.exists():
        return MODEL_PATH

    _download_file(MODEL_DOWNLOAD_URL, MODEL_PATH)
    return MODEL_PATH


def validate_required_files(auto_download: bool = True) -> None:
    """
    Verify that required assets exist.

    When auto_download is True, missing files are fetched automatically.
    """
    missing: list[str] = []

    if not HAAR_CASCADE_PATH.exists():
        if auto_download:
            ensure_haar_cascade()
        else:
            missing.append(str(HAAR_CASCADE_PATH))

    if not MODEL_PATH.exists():
        if auto_download:
            ensure_emotion_model()
        else:
            missing.append(str(MODEL_PATH))

    if missing:
        raise FileNotFoundError(
            "Missing required files:\n  - " + "\n  - ".join(missing)
        )


def clip_roi(
    frame_shape: Iterable[int],
    x: int,
    y: int,
    w: int,
    h: int,
) -> Tuple[int, int, int, int]:
    """Clip a bounding box so it stays within frame boundaries."""
    frame_h, frame_w = frame_shape[:2]
    x = max(0, x)
    y = max(0, y)
    w = min(w, frame_w - x)
    h = min(h, frame_h - y)
    return x, y, w, h
