"""Tracker lifecycle and periodic re-detection scheduling."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from detector import BoundingBox

TrackerName = Literal["csrt", "kcf"]


class TrackerManager:
    def __init__(self, tracker_name: TrackerName, redetect_interval: int) -> None:
        if redetect_interval < 1:
            raise ValueError("redetect_interval must be at least 1")
        self.tracker_name = tracker_name
        self.redetect_interval = redetect_interval
        self.trackers: list[cv2.Tracker] = []
        self.frames_since_detection = redetect_interval

    def should_detect(self) -> bool:
        """Detect initially, on schedule, or after a failed tracker update."""
        # An interval of one is the baseline: run the heavy detector on every frame.
        return self.frames_since_detection >= self.redetect_interval - 1

    def initialize(self, frame: np.ndarray, boxes: list[BoundingBox]) -> None:
        """Replace all old tracks with tracks anchored to fresh detections."""
        self.trackers = []
        for box in boxes:
            tracker = self._create_tracker()
            # Anchor each cheap tracker to a detector-confirmed face position.
            tracker.init(frame, box)
            self.trackers.append(tracker)
        self.frames_since_detection = 0

    def update(self, frame: np.ndarray) -> tuple[bool, list[BoundingBox]]:
        """Update every active tracker and request detection if any one is lost."""
        boxes: list[BoundingBox] = []
        all_successful = bool(self.trackers)
        for tracker in self.trackers:
            # Advance the inexpensive tracker because this is not a detection frame.
            success, box = tracker.update(frame)
            if not success:
                all_successful = False
                continue
            boxes.append(tuple(map(int, box)))
        self.frames_since_detection += 1
        if not all_successful:
            self.frames_since_detection = self.redetect_interval
        return all_successful, boxes

    def _create_tracker(self) -> cv2.Tracker:
        if self.tracker_name == "csrt":
            # CSRT prioritizes tracking robustness between expensive detector runs.
            return cv2.TrackerCSRT_create()
        # KCF provides a faster, lower-cost alternative for the benchmark matrix.
        return cv2.TrackerKCF_create()
