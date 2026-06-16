"""Benchmarks formais para o capítulo Resultados do TCC2 -- TCC S3.6.

Submódulos:
- `accuracy` -- TP/TN/FP/FN, FAR, FRR, F1 (TCC S3.6.3)
- `performance` -- latência, FPS, CPU/RAM (TCC S3.6.2)
- `report` -- geração de markdown e gráficos PNG
"""

from __future__ import annotations

from .accuracy import (
    AccuracyBenchmark,
    AccuracyReport,
    SamplePrediction,
    classify_prediction,
)
from .performance import (
    PerformanceBenchmark,
    PerformanceReport,
    PerSampleTiming,
    ResourceSampler,
)
from .report import (
    plot_performance_latency_histogram,
    render_accuracy_md,
    render_performance_md,
    write_report,
)

__all__ = [
    "AccuracyBenchmark",
    "AccuracyReport",
    "SamplePrediction",
    "classify_prediction",
    "PerformanceBenchmark",
    "PerformanceReport",
    "PerSampleTiming",
    "ResourceSampler",
    "plot_performance_latency_histogram",
    "render_accuracy_md",
    "render_performance_md",
    "write_report",
]
