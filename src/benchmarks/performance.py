"""Benchmarks de desempenho computacional -- TCC S3.6.2.

Mede:
- Tempo médio/P50/P95/P99 de processamento por quadro (ms)
- Decomposição: detecção / encoding / matching
- FPS de captura vs FPS de processamento (com `frame_skip`)
- Uso de CPU% e RAM (RSS) do processo

A coleta acontece durante uma janela de medição; o relatório é
construído ao final.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import psutil

log = logging.getLogger(__name__)


@dataclass
class PerSampleTiming:
    """Tempo de uma única amostra de pipeline.process()."""

    total_ms: float
    detection_ms: float
    encoding_ms: float
    matching_ms: float
    n_faces: int


@dataclass
class PerformanceReport:
    """Relatório agregado de performance."""

    duration_s: float = 0.0
    frames_received: int = 0
    frames_processed: int = 0
    frames_skipped: int = 0
    frames_with_face: int = 0
    timings: list[PerSampleTiming] = field(default_factory=list)
    cpu_samples_pct: list[float] = field(default_factory=list)
    rss_samples_mb: list[float] = field(default_factory=list)

    # ---------------- derivadas ----------------

    @property
    def fps_capture(self) -> float:
        return self.frames_received / self.duration_s if self.duration_s > 0 else 0.0

    @property
    def fps_processed(self) -> float:
        return self.frames_processed / self.duration_s if self.duration_s > 0 else 0.0

    def latencies_ms(self) -> list[float]:
        return [t.total_ms for t in self.timings]

    def stats_ms(self) -> dict[str, float]:
        """Estatísticas de tempo de processamento total (ms)."""
        lats = sorted(self.latencies_ms())
        if not lats:
            return {"avg": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        n = len(lats)
        return {
            "avg": sum(lats) / n,
            "p50": _percentile(lats, 0.50),
            "p95": _percentile(lats, 0.95),
            "p99": _percentile(lats, 0.99),
            "max": lats[-1],
        }

    def stage_avg_ms(self) -> dict[str, float]:
        if not self.timings:
            return {"detection": 0.0, "encoding": 0.0, "matching": 0.0}
        n = len(self.timings)
        return {
            "detection": sum(t.detection_ms for t in self.timings) / n,
            "encoding": sum(t.encoding_ms for t in self.timings) / n,
            "matching": sum(t.matching_ms for t in self.timings) / n,
        }

    def cpu_avg_pct(self) -> float:
        return (
            sum(self.cpu_samples_pct) / len(self.cpu_samples_pct)
            if self.cpu_samples_pct else 0.0
        )

    def rss_avg_mb(self) -> float:
        return (
            sum(self.rss_samples_mb) / len(self.rss_samples_mb)
            if self.rss_samples_mb else 0.0
        )

    def rss_max_mb(self) -> float:
        return max(self.rss_samples_mb) if self.rss_samples_mb else 0.0

    @property
    def meets_tcc_threshold(self) -> bool:
        """TCC S3.6.6 #1: tempo médio < 500ms/quadro."""
        return self.stats_ms()["avg"] < 500.0


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Percentil simples (interpolação linear). pct  in  [0, 1]."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * pct
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return sorted_values[f]
    d0 = sorted_values[f] * (c - k)
    d1 = sorted_values[c] * (k - f)
    return d0 + d1


class ResourceSampler:
    """Coleta CPU% e RSS do processo atual em intervalos regulares."""

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        # Primeira medida descartável (psutil precisa de baseline)
        self.process.cpu_percent(interval=None)

    def sample(self, report: PerformanceReport) -> None:
        cpu = self.process.cpu_percent(interval=None)
        rss_mb = self.process.memory_info().rss / (1024 * 1024)
        report.cpu_samples_pct.append(cpu)
        report.rss_samples_mb.append(rss_mb)


class PerformanceBenchmark:
    """Roda o pipeline contra uma fonte por N segundos e coleta métricas.

    A captura é feita pelo cliente fornecido (RTSPClient ou wrapper de
    arquivo de vídeo). O pipeline já existente é reaproveitado -- não
    duplicamos lógica.
    """

    def __init__(self, client, pipeline, *, sample_interval_s: float = 1.0):
        self.client = client
        self.pipeline = pipeline
        self.resource_sampler = ResourceSampler(interval_s=sample_interval_s)
        self.sample_interval_s = sample_interval_s

    def run(
        self, *, duration_s: float, first_frame_timeout_s: float = 10.0
    ) -> PerformanceReport:
        """Executa o benchmark por `duration_s` segundos."""
        report = PerformanceReport()
        self.client.start()
        try:
            first = self.client.wait_first_frame(timeout=first_frame_timeout_s)
            if first is None:
                m = self.client.metrics()
                raise RuntimeError(
                    f"sem primeiro frame em {first_frame_timeout_s}s -- {m['last_error']!r}"
                )
            log.info(
                "benchmark iniciando: %dx%d, duração=%.1fs",
                first.image.shape[1], first.image.shape[0], duration_s,
            )

            last_seq = first.sequence
            last_resource_sample = time.monotonic()
            started_at = time.monotonic()

            while True:
                now = time.monotonic()
                elapsed = now - started_at
                if elapsed >= duration_s:
                    break

                # Sampling de recursos
                if now - last_resource_sample >= self.sample_interval_s:
                    self.resource_sampler.sample(report)
                    last_resource_sample = now

                frame = self.client.frames.get_after(last_seq, timeout=1.0)
                if frame is None:
                    continue
                last_seq = frame.sequence
                report.frames_received += 1

                result = self.pipeline.process(frame.image)
                if result.skipped:
                    report.frames_skipped += 1
                    continue
                report.frames_processed += 1
                if result.faces:
                    report.frames_with_face += 1
                report.timings.append(
                    PerSampleTiming(
                        total_ms=result.processing_ms,
                        detection_ms=result.detection_ms,
                        encoding_ms=result.encoding_ms,
                        matching_ms=result.matching_ms,
                        n_faces=len(result.faces),
                    )
                )

            report.duration_s = time.monotonic() - started_at
        finally:
            self.client.stop(timeout=2.0)
        return report
