#!/usr/bin/env python3
"""
benchmark_accuracy.py -- Avaliação de precisão (TCC S3.6.3).

Calcula TP, TN, FP, FN, FAR, FRR, Accuracy, F1-Score sobre um dataset
de imagens organizadas em pastas (uma por pessoa, mais `_unknown` para
rostos que NAO devem ser reconhecidos).

Estrutura esperada do dataset:

    dataset/
    +-- Alexssander/    <- imagens da pessoa cadastrada "Alexssander"
    |   +-- teste1.jpg
    |   +-- teste2.jpg
    +-- Lissandra/
    |   +-- teste1.jpg
    +-- _unknown/       <- pessoas que NAO devem ser reconhecidas
        +-- messi.jpg
        +-- pessoa_x.jpg

Uso:
    python scripts/benchmark_accuracy.py
    python scripts/benchmark_accuracy.py --dataset tests/datasets/accuracy
    python scripts/benchmark_accuracy.py --threshold 0.5 --output docs/results/acc.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarks import AccuracyBenchmark, render_accuracy_md, write_report  # noqa: E402
from src.core.config import load_settings  # noqa: E402
from src.core.logging_setup import setup_logging  # noqa: E402
from src.recognition import load_default_store  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Avalia precisão do reconhecimento facial.")
    p.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "tests" / "datasets" / "accuracy",
        help="Pasta raiz do dataset (default: tests/datasets/accuracy).",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Threshold do matcher (default: do .env, geralmente 0.6).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Onde gravar o relatório markdown (default: docs/results/accuracy_<ts>.md).",
    )
    p.add_argument("--debug", action="store_true", help="Logs detalhados.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging("DEBUG" if args.debug else "INFO")
    settings = load_settings()

    threshold = args.threshold if args.threshold is not None else settings.recognition.threshold

    if not args.dataset.exists():
        print(f"[erro] dataset não encontrado em {args.dataset}")
        print("       crie a estrutura conforme docs/BENCHMARKS.md")
        return 2

    store = load_default_store()
    if len(store) == 0:
        print("[erro] FaceStore vazio -- cadastre pessoas antes:")
        print("       python scripts/enroll_face.py --name 'X' --image foto.jpg")
        return 3

    print(f"[info] dataset: {args.dataset}")
    print(f"[info] threshold: {threshold}")
    print(f"[info] pessoas cadastradas: {len(store)} -- {store.names()}")
    print()

    bench = AccuracyBenchmark(store, threshold=threshold)
    report = bench.run(args.dataset)

    print("-" * 60)
    print(f"Total de imagens:   {report.total_samples}")
    print(f"Sem rosto:          {report.no_face} (descartadas)")
    print(f"Avaliadas:          {report.evaluated}")
    print(f"  TP={report.tp}  TN={report.tn}  FP={report.fp}  FN={report.fn}")
    print()
    print(f"Accuracy:  {report.accuracy:.2%}  (TCC S3.6.6 #2: > 90%)")
    print(f"FAR:       {report.far:.2%}")
    print(f"FRR:       {report.frr:.2%}")
    print(f"Precision: {report.precision:.2%}")
    print(f"Recall:    {report.recall:.2%}")
    print(f"F1-Score:  {report.f1:.3f}")
    print("-" * 60)

    output = args.output
    if output is None:
        from datetime import datetime, timezone

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output = PROJECT_ROOT / "docs" / "results" / f"accuracy_{ts}.md"

    md = render_accuracy_md(report)
    saved = write_report(md, output)
    print(f"\n[ok] relatório markdown salvo em: {saved}")

    return 0 if report.accuracy > 0.90 else 1


if __name__ == "__main__":
    sys.exit(main())
