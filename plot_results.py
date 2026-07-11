"""Render benchmark throughput charts from the generated CSV."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_results(csv_path: str | Path = "output/benchmark_results.csv", output_path: str | Path = "output/benchmark_plot.png") -> Path:
    results = pd.read_csv(csv_path)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for axis, detector in zip(axes, ("haar", "dnn")):
        subset = results[results["detector"] == detector]
        pivot = subset.pivot(index="redetect_interval", columns="tracker", values="avg_fps").sort_index()
        pivot.plot(kind="bar", ax=axis, rot=0)
        axis.set_title(f"{detector.upper()} detector")
        axis.set_xlabel("Re-detect interval (frames)")
        axis.set_ylabel("Average FPS")
        axis.axvspan(-0.5, 0.5, color="gold", alpha=0.22, label="Baseline: detect every frame")
        axis.legend()
    figure.suptitle("Face detection/tracking speed tradeoff (interval 1 = no optimization)")
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination


if __name__ == "__main__":
    print(f"Plot saved: {plot_results()}")
