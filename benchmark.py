"""Repeatable benchmark runner for detector/tracker tradeoffs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from detector import FaceDetector, create_detector
from tracker_manager import TrackerManager

CSV_COLUMNS = ["detector", "tracker", "redetect_interval", "avg_fps", "avg_detect_ms", "avg_track_ms", "redetect_count"]


def _resize(frame: np.ndarray, width: int) -> np.ndarray:
    height, current_width = frame.shape[:2]
    # Keep processing pixels bounded so benchmarked detector cost is comparable.
    return cv2.resize(frame, (width, round(height * width / current_width))) if current_width != width else frame


def run_one(input_source: str | int, detector_name: str, tracker_name: str, interval: int, resize_width: int) -> dict[str, object]:
    detector = create_detector(detector_name)
    manager = TrackerManager(tracker_name, interval)
    # Reopen the source so every matrix row sees the exact same frames.
    capture = cv2.VideoCapture(input_source)
    # Stop early with a useful error when a video path cannot be decoded.
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input: {input_source}")
    totals = {"detect": 0.0, "track": 0.0, "frames": 0, "detections": 0, "updates": 0, "redetects": 0}
    start = cv2.getTickCount()  # Start OpenCV's high-resolution timer for total throughput.
    while True:
        # Pull the next input frame for this independent benchmark pass.
        ok, frame = capture.read()
        if not ok:
            break
        frame = _resize(frame, resize_width)
        if manager.should_detect():
            _measure_detection(detector, manager, frame, totals)
        else:
            if not _measure_tracking(manager, frame, totals):
                _measure_detection(detector, manager, frame, totals)
        totals["frames"] += 1
    elapsed = (cv2.getTickCount() - start) / cv2.getTickFrequency()  # Convert OpenCV timer ticks to seconds.
    capture.release()  # Release the source before the next matrix combination reopens it.
    return _result_row(detector_name, tracker_name, interval, totals, elapsed)


def _measure_detection(detector: FaceDetector, manager: TrackerManager, frame: np.ndarray, totals: dict[str, float | int]) -> None:
    start = cv2.getTickCount()  # Time only the scheduled heavy detector call.
    boxes = detector.detect(frame)
    totals["detect"] += (cv2.getTickCount() - start) / cv2.getTickFrequency()  # Convert detector ticks for per-call average.
    manager.initialize(frame, boxes)
    totals["detections"] += 1
    totals["redetects"] += 1


def _measure_tracking(manager: TrackerManager, frame: np.ndarray, totals: dict[str, float | int]) -> bool:
    start = cv2.getTickCount()  # Time only cheap tracker updates between detector runs.
    success, _ = manager.update(frame)
    totals["track"] += (cv2.getTickCount() - start) / cv2.getTickFrequency()  # Convert tracker ticks for per-update average.
    totals["updates"] += 1
    return success


def _result_row(detector: str, tracker: str, interval: int, totals: dict[str, float | int], elapsed: float) -> dict[str, object]:
    frames = int(totals["frames"])
    return {"detector": detector, "tracker": tracker, "redetect_interval": interval,
            "avg_fps": frames / elapsed if elapsed else 0.0,
            "avg_detect_ms": 1000 * float(totals["detect"]) / max(1, int(totals["detections"])),
            "avg_track_ms": 1000 * float(totals["track"]) / max(1, int(totals["updates"])),
            "redetect_count": int(totals["redetects"])}


def run_benchmark(input_source: str | int, output_path: str | Path, resize_width: int) -> Path:
    """Run all requested configurations and save their measured results."""
    rows = [run_one(input_source, detector, tracker, interval, resize_width)
            for detector in ("haar", "dnn") for tracker in ("csrt", "kcf") for interval in (1, 5, 15, 30, 60)]
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=CSV_COLUMNS).writeheader()
        csv.DictWriter(file, fieldnames=CSV_COLUMNS).writerows(rows)
    return destination
