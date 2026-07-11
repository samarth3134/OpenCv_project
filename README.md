# Detect Expensive, Track Cheap: Face Tracker

This Python project runs a heavier face detector periodically, then uses lower-cost OpenCV trackers for the frames in between. Detection frames are red; tracked frames are green.

## Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate  # Windows
pip install -r requirements.txt
```

For DNN detection, download the SSD model once from the `models` directory:

```bash
cd models
sh download_models.sh
cd ..
```

Put a video at `data/sample_input.mp4` (or pass another path). A webcam can be selected with `--input 0`.

## Run the live annotated pipeline

```bash
python main.py --input data/sample_input.mp4 --detector haar --tracker kcf
python main.py --input data/sample_input.mp4 --detector dnn --tracker csrt --redetect-interval 15
```

Press `q` in the preview window to stop. The annotated result is written to `output/annotated_video.mp4`, unless overridden with `--output`.

## Benchmark and plot

```bash
python main.py --benchmark --input data/sample_input.mp4
python plot_results.py
```

The benchmark tests Haar/DNN × CSRT/KCF × intervals `1, 5, 15, 30, 60`. Interval `1` is the baseline: detection occurs on every frame and tracking is not used. Results are saved in `output/benchmark_results.csv`; the grouped FPS chart is saved in `output/benchmark_plot.png`.
