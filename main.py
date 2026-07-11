"""CLI entry point for face detection plus low-cost tracking."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from benchmark import run_benchmark
from detector import BoundingBox, FaceDetector, create_detector
from tracker_manager import TrackerManager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect faces periodically and track them between detections.")
    parser.add_argument("--input", required=True, help="Video path, or 0 for webcam")
    parser.add_argument("--detector", choices=("haar", "dnn"), default="haar")
    parser.add_argument("--tracker", choices=("csrt", "kcf"), default="kcf")
    parser.add_argument("--redetect-interval", type=int, default=30)
    parser.add_argument("--resize-width", type=int, default=640)
    parser.add_argument("--output", default="output/annotated_video.mp4")
    parser.add_argument("--benchmark", action="store_true")
    return parser.parse_args()


def resize_frame(frame: np.ndarray, width: int) -> np.ndarray:
    height, current_width = frame.shape[:2]
    if current_width == width:
        return frame
    # Detector cost grows with pixel count, so resize before both detector and trackers.
    return cv2.resize(frame, (width, round(height * width / current_width)))


def draw_boxes(frame: np.ndarray, boxes: list[BoundingBox], detected: bool, fps: float) -> None:
    colour = (0, 0, 255) if detected else (0, 255, 0)
    label = "DETECTED" if detected else "TRACKED"
    for x, y, width, height in boxes:
        # Draw a state-coloured box so detection and tracking frames are visually distinct.
        cv2.rectangle(frame, (x, y), (x + width, y + height), colour, 2)
        # Mark each face with its source so live viewers can inspect scheduling behaviour.
        cv2.putText(frame, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    # Show instantaneous throughput to make the interactive speed tradeoff visible.
    cv2.putText(frame, f"FPS: {fps:.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)


def video_fps(capture: cv2.VideoCapture) -> float:
    # Preserve input timing when possible so the written preview plays naturally.
    fps = capture.get(cv2.CAP_PROP_FPS)
    return fps if fps > 0 else 30.0


def run_live(args: argparse.Namespace) -> None:
    source: str | int = int(args.input) if args.input == "0" else args.input
    # Open the selected camera or video before allocating output resources.
    capture = cv2.VideoCapture(source)
    # Avoid creating a writer when the requested source is unavailable.
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input: {args.input}")
    detector, manager, writer = create_pipeline(args, capture)
    try:
        process_frames(capture, writer, detector, manager, args.resize_width)
    finally:
        capture.release()  # Free the camera/video handle after live processing ends.
        writer.release()  # Finalize the playable MP4 container before exiting.
        cv2.destroyAllWindows()  # Close the live-preview window created by this program.


def create_pipeline(args: argparse.Namespace, capture: cv2.VideoCapture) -> tuple[FaceDetector, TrackerManager, cv2.VideoWriter]:
    detector = create_detector(args.detector)
    manager = TrackerManager(args.tracker, args.redetect_interval)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("Input contains no readable frames")
    frame = resize_frame(frame, args.resize_width)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Rewind so the inspected setup frame is not skipped.
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    # Create an MP4 writer sized to processed frames for a directly viewable annotation video.
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), video_fps(capture), (frame.shape[1], frame.shape[0]))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {args.output}")
    return detector, manager, writer


def process_frames(capture: cv2.VideoCapture, writer: cv2.VideoWriter, detector: FaceDetector, manager: TrackerManager, width: int) -> None:
    while True:
        tick = cv2.getTickCount()  # Start per-frame timing for the live FPS overlay.
        # Fetch the next source frame until EOF or camera failure.
        ok, frame = capture.read()
        if not ok:
            break
        frame = resize_frame(frame, width)
        detected, boxes = run_frame(frame, detector, manager)
        fps = cv2.getTickFrequency() / (cv2.getTickCount() - tick)  # Turn current-frame tick duration into FPS.
        draw_boxes(frame, boxes, detected, fps)
        writer.write(frame)  # Persist the annotated result for later review.
        cv2.imshow("Face detector + tracker (press q to quit)", frame)  # Display annotations during the run.
        if cv2.waitKey(1) & 0xFF == ord("q"):  # Let users terminate the preview without killing the process.
            break


def run_frame(frame: np.ndarray, detector: FaceDetector, manager: TrackerManager) -> tuple[bool, list[BoundingBox]]:
    if manager.should_detect():
        boxes = detector.detect(frame)
        manager.initialize(frame, boxes)
        return True, boxes
    success, boxes = manager.update(frame)
    if success:
        return False, boxes
    # Recover immediately on this frame if a cheap tracker has lost its target.
    boxes = detector.detect(frame)
    manager.initialize(frame, boxes)
    return True, boxes


def main() -> None:
    args = parse_args()
    source: str | int = int(args.input) if args.input == "0" else args.input
    if args.benchmark:
        result = run_benchmark(source, "output/benchmark_results.csv", args.resize_width)
        print(f"Benchmark complete: {result}")
        return
    run_live(args)


if __name__ == "__main__":
    main()
