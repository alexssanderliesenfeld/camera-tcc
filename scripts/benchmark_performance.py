#!/usr/bin/env python3
"""
benchmark_performance.py -- Avaliação de desempenho computacional (TCC S3.6.2).

Mede latência média/P50/P95/P99 do pipeline de reconhecimento, FPS de
captura vs FPS de processamento, uso de CPU% e RAM (RSS) do processo.
Gera relatório markdown + histograma PNG das latências, prontos para
serem colados no capítulo Resultados do TCC2.

Uso:
    # Câmera cadastrada no banco (recomendado)
    python scripts/benchmark_performance.py --camera intelbras-sala --duration 60

    # URL RTSP direta
    python scripts/benchmark_performance.py --url "rtsp://..." --duration 30

    # Saída customizada
    python scripts/benchmark_performance.py --camera intelbras-sala \\
        --output docs/results/perf_demo.md

Códigos de saída:
    0 = sucesso e tempo médio < 500ms
    1 = sucesso mas tempo médio acima do limite TCC
    2 = falha ao abrir a fonte
    3 = FaceStore vazio
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarks import (  # noqa: E402
    PerformanceBenchmark,
    plot_performance_latency_histogram,
    render_performance_md,
    write_report,
)
from src.capture import RTSPClient  # noqa: E402
from src.core.config import CaptureSettings, load_settings  # noqa: E402
from src.core.logging_setup import setup_logging  # noqa: E402
from src.database import (  # noqa: E402
    CameraRepository,
    EntityNotFoundError,
    init_db,
    session_scope,
)
from src.recognition import RecognitionPipeline, load_default_store  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark de performance do pipeline.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=str, help="Nome da câmera no banco.")
    src.add_argument("--url", type=str, help="URL RTSP direta.")

    p.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Duração da medição em segundos (default 60).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Caminho do relatório markdown (default: docs/results/perf_<ts>.md).",
    )
    p.add_argument(
        "--no-plot",
        action="store_true",
        help="Não gera o histograma PNG (só o markdown).",
    )
    p.add_argument("--debug", action="store_true", help="Logs detalhados.")
    return p.parse_args()


def resolve_source(args) -> tuple[str, str]:
    """Retorna (rtsp_url, source_label)."""
    if args.camera:
        init_db()
        with session_scope() as session:
            try:
                cam = CameraRepository(session).get_by_name(args.camera)
            except EntityNotFoundError:
                print(f"[erro] câmera '{args.camera}' não cadastrada")
                sys.exit(2)
            return cam.rtsp_url, f"câmera '{cam.nome}'"
    return args.url, "URL RTSP (CLI)"


def main() -> int:
    args = parse_args()
    setup_logging("DEBUG" if args.debug else "INFO")

    settings = load_settings()
    rtsp_url, source_label = resolve_source(args)

    store = load_default_store()
    if len(store) == 0:
        print("[erro] FaceStore vazio -- cadastre alguém antes")
        return 3

    print(f"[info] fonte: {source_label}")
    print(f"[info] duração: {args.duration:.0f}s")
    print(f"[info] pipeline: threshold={settings.recognition.threshold}, "
          f"frame_skip={settings.recognition.frame_skip}, "
          f"downscale={settings.recognition.downscale}")
    print(f"[info] pessoas cadastradas: {len(store)}")
    print()

    pipeline = RecognitionPipeline(store, settings=settings.recognition)
    client = RTSPClient(
        source=rtsp_url,
        label=args.camera or "perf-bench",
        settings=CaptureSettings(),
    )
    bench = PerformanceBenchmark(client, pipeline)

    try:
        report = bench.run(duration_s=args.duration)
    except RuntimeError as e:
        print(f"[erro] {e}")
        return 2

    s = report.stats_ms()
    stages = report.stage_avg_ms()
    print("-" * 60)
    print(f"Frames:           recebidos={report.frames_received}, "
          f"processados={report.frames_processed}, "
          f"skipped={report.frames_skipped}, com_face={report.frames_with_face}")
    print(f"FPS:              captura={report.fps_capture:.2f}, "
          f"processamento={report.fps_processed:.2f}")
    print(f"Latência (ms):    avg={s['avg']:.1f}  p50={s['p50']:.1f}  "
          f"p95={s['p95']:.1f}  p99={s['p99']:.1f}  max={s['max']:.1f}")
    print(f"Etapas (ms):      detect={stages['detection']:.1f}  "
          f"encode={stages['encoding']:.1f}  match={stages['matching']:.1f}")
    print(f"Recursos:         CPU={report.cpu_avg_pct():.1f}%  "
          f"RAM={report.rss_avg_mb():.0f}MB (pico {report.rss_max_mb():.0f}MB)")
    print(f"Critério TCC:     {'OK [ok]' if report.meets_tcc_threshold else 'FALHOU [x]'} "
          f"(<500ms)")
    print("-" * 60)

    output = args.output
    if output is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output = PROJECT_ROOT / "docs" / "results" / f"performance_{ts}.md"

    md = render_performance_md(report, source_label=source_label)
    saved = write_report(md, output)
    print(f"\n[ok] relatório markdown: {saved}")

    if not args.no_plot:
        plot_path = output.with_suffix(".png")
        result = plot_performance_latency_histogram(report, plot_path)
        if result:
            print(f"[ok] histograma PNG:    {result}")

    return 0 if report.meets_tcc_threshold else 1


if __name__ == "__main__":
    sys.exit(main())
