"""
Live webcam face emotion recognition application.

Press 'Q' to quit.
"""

from __future__ import annotations

import sys

import cv2

from detect import FaceEmotionDetector
from utils import (
    FPSCounter,
    draw_fps,
    draw_status_message,
    validate_required_files,
)

WINDOW_NAME = "Face Emotion Recognition"
QUIT_KEYS = {ord("q"), ord("Q")}


def open_webcam(camera_index: int = 0) -> cv2.VideoCapture:
    """
    Open the default webcam with error handling.

    Raises:
        RuntimeError: If the webcam cannot be opened or does not return frames.
    """
    capture = cv2.VideoCapture(camera_index)

    if not capture.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check that a camera is connected "
            "and not in use by another application."
        )

    # Request lower resolution for better real-time performance.
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    return capture


def run(camera_index: int = 0) -> None:
    """Main loop: capture frames, detect faces, and display results."""
    validate_required_files(auto_download=True)

    detector = FaceEmotionDetector()
    capture = open_webcam(camera_index)
    fps_counter = FPSCounter()

    print("Starting webcam emotion recognition.")
    print("Press 'Q' to quit.")

    try:
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                # Skip bad frames instead of crashing.
                continue

            # Mirror the feed for a natural selfie-style view.
            frame = cv2.flip(frame, 1)

            predictions = detector.process_frame(frame)
            output = detector.annotate_frame(frame, predictions)

            if not predictions:
                draw_status_message(output, "No face detected")

            fps = fps_counter.tick()
            draw_fps(output, fps)

            cv2.imshow(WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF
            if key in QUIT_KEYS:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("Application closed.")


def main() -> None:
    """Entry point with top-level error handling."""
    try:
        run()
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
