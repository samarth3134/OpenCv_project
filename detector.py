"""Face detector backends behind one small common interface."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

BoundingBox = tuple[int, int, int, int]


class FaceDetector(Protocol):
    def detect(self, frame: np.ndarray) -> list[BoundingBox]:
        """Return face boxes as x, y, width, height."""


class HaarFaceDetector:
    """CPU-friendly cascade detector used as a heavy detection pass."""

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        # Load OpenCV's bundled cascade once so detection work stays in each pass.
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade: {cascade_path}")

    def detect(self, frame: np.ndarray) -> list[BoundingBox]:
        # Haar cascades operate on intensity, avoiding unnecessary colour features.
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Run the costly face search only on scheduled re-detection frames.
        faces = self.cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5)
        return [tuple(map(int, face)) for face in faces]


class DnnFaceDetector:
    """OpenCV SSD ResNet-10 face detector."""

    def __init__(self, prototxt_path: str | Path, model_path: str | Path) -> None:
        if not Path(prototxt_path).is_file() or not Path(model_path).is_file():
            raise FileNotFoundError("DNN model files are missing; run models/download_models.sh first.")
        # Load the heavier SSD network once so frames only pay inference cost.
        self.net = cv2.dnn.readNetFromCaffe(str(prototxt_path), str(model_path))

    def detect(self, frame: np.ndarray) -> list[BoundingBox]:
        height, width = frame.shape[:2]
        # Build the SSD's expected 300x300, mean-subtracted network input.
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
        # Give this frame to the network immediately before its detection pass.
        self.net.setInput(blob)
        # Execute SSD inference for the scheduled expensive face search.
        detections = self.net.forward()
        return self._boxes_from_detections(detections, width, height)

    @staticmethod
    def _boxes_from_detections(detections: np.ndarray, width: int, height: int) -> list[BoundingBox]:
        boxes: list[BoundingBox] = []
        for index in range(detections.shape[2]):
            confidence = float(detections[0, 0, index, 2])
            if confidence <= 0.5:
                continue
            x1, y1, x2, y2 = (detections[0, 0, index, 3:7] * np.array([width, height, width, height])).astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes


def create_detector(name: str, models_dir: str | Path = "models") -> FaceDetector:
    """Create a detector selected by the command line."""
    if name == "haar":
        return HaarFaceDetector()
    if name == "dnn":
        base = Path(models_dir)
        return DnnFaceDetector(base / "deploy.prototxt", base / "res10_300x300_ssd_iter_140000.caffemodel")
    raise ValueError(f"Unsupported detector: {name}")
