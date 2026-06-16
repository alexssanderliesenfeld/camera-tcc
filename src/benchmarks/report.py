"""Geração de relatórios markdown + plots PNG para os benchmarks.

Os relatórios são pensados pra serem **colados direto no capítulo de
Resultados do TCC2** -- sem editar.

`matplotlib` é uma dependência opcional: se não estiver instalado,
geramos só o markdown (sem gráficos). Isso permite rodar em servidor
headless sem precisar de Tk/Agg pesado.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .accuracy import AccuracyReport
from .performance import PerformanceReport

log = logging.getLogger(__name__)


def _now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ------------------------ Performance ------------------------


def render_performance_md(report: PerformanceReport, *, source_label: str = "câmera") -> str:
    s = report.stats_ms()
    stages = report.stage_avg_ms()
    lines = [
        f"# Benchmark de Desempenho -- {_now_str()}",
        "",
        f"Fonte: **{source_label}**",
        "",
        "## Resumo",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Duração da medição | {report.duration_s:.1f} s |",
        f"| Frames recebidos | {report.frames_received} |",
        f"| Frames processados | {report.frames_processed} (skipped: {report.frames_skipped}) |",
        f"| Frames com face | {report.frames_with_face} |",
        f"| FPS captura | {report.fps_capture:.2f} |",
        f"| FPS processamento | {report.fps_processed:.2f} |",
        "",
        "## Tempo de processamento por quadro (ms)",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Média | {s['avg']:.1f} ms |",
        f"| P50 (mediana) | {s['p50']:.1f} ms |",
        f"| P95 | {s['p95']:.1f} ms |",
        f"| P99 | {s['p99']:.1f} ms |",
        f"| Máximo | {s['max']:.1f} ms |",
        f"| **Critério TCC S3.6.6 (<500 ms)** | **{'OK [ok]' if report.meets_tcc_threshold else 'FALHA [x]'}** |",
        "",
        "## Decomposição por etapa do pipeline (média)",
        "",
        "| Etapa | Tempo médio (ms) |",
        "|---|---|",
        f"| Detecção (HOG) | {stages['detection']:.1f} |",
        f"| Encoding (dlib/ResNet 128-D) | {stages['encoding']:.1f} |",
        f"| Matching (distância euclidiana) | {stages['matching']:.1f} |",
        "",
        "## Recursos do sistema",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| CPU médio (do processo) | {report.cpu_avg_pct():.1f} % |",
        f"| RAM (RSS) médio | {report.rss_avg_mb():.1f} MB |",
        f"| RAM (RSS) máximo | {report.rss_max_mb():.1f} MB |",
        "",
    ]
    return "\n".join(lines)


def plot_performance_latency_histogram(
    report: PerformanceReport, output_path: Path
) -> Optional[Path]:
    """Histograma de latências por frame. Retorna o caminho ou None se falhar."""
    try:
        import matplotlib

        matplotlib.use("Agg")  # backend headless (sem display)
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib não instalado -- pulando plot")
        return None

    lats = report.latencies_ms()
    if not lats:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lats, bins=30, color="#2563eb", edgecolor="white")
    ax.axvline(500, color="red", linestyle="--", label="Limite TCC (500 ms)")
    ax.axvline(
        sum(lats) / len(lats), color="green", linestyle="-",
        label=f"Média ({sum(lats)/len(lats):.1f} ms)",
    )
    ax.set_xlabel("Tempo de processamento (ms)")
    ax.set_ylabel("Quantidade de frames")
    ax.set_title("Distribuição de latência por frame -- Camera_TCC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    log.info("plot salvo em %s", output_path)
    return output_path


# ------------------------ Accuracy ------------------------


def render_accuracy_md(report: AccuracyReport) -> str:
    lines = [
        f"# Benchmark de Precisão -- {_now_str()}",
        "",
        f"Threshold: **{report.threshold}** (distância euclidiana)",
        "",
        "## Resumo",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Total de imagens | {report.total_samples} |",
        f"| Sem rosto detectado (descartadas) | {report.no_face} |",
        f"| Avaliadas | {report.evaluated} |",
        f"| **TP** (cadastrado identificado certo) | {report.tp} |",
        f"| **TN** (não cadastrado rejeitado certo) | {report.tn} |",
        f"| **FP** (falso aceite) | {report.fp} |",
        f"| **FN** (falsa rejeição) | {report.fn} |",
        "",
        "## Métricas derivadas",
        "",
        "| Métrica | Valor | Critério TCC |",
        "|---|---|---|",
        f"| **Accuracy** | {report.accuracy:.2%} | > 90 % {'[ok]' if report.accuracy > 0.90 else '[x]'} |",
        f"| FAR (False Acceptance Rate) | {report.far:.2%} | quanto menor melhor |",
        f"| FRR (False Rejection Rate) | {report.frr:.2%} | quanto menor melhor |",
        f"| Precision | {report.precision:.2%} | -- |",
        f"| Recall | {report.recall:.2%} | -- |",
        f"| **F1-Score** | {report.f1:.3f} | -- |",
        "",
    ]
    if report.by_person:
        lines.extend([
            "## Por pessoa",
            "",
            "| Pessoa | TP | TN | FP | FN |",
            "|---|---|---|---|---|",
        ])
        for name in sorted(report.by_person):
            b = report.by_person[name]
            lines.append(
                f"| {name} | {b.get('TP', 0)} | {b.get('TN', 0)} | "
                f"{b.get('FP', 0)} | {b.get('FN', 0)} |"
            )
        lines.append("")

    # Imagens classificadas erradas -- útil pro aluno saber o que olhar
    errors = [p for p in report.predictions if p.classification in ("FP", "FN")]
    if errors:
        lines.extend([
            "## Erros (FP/FN) para inspeção visual",
            "",
            "| Imagem | Esperado | Obtido | Distância | Tipo |",
            "|---|---|---|---|---|",
        ])
        for p in errors[:50]:  # limita a 50 pra não inflar relatório
            lines.append(
                f"| `{p.image_path.name}` | {p.expected or '_unknown'} | "
                f"{p.predicted or '_rejected'} | {p.distance:.3f} | {p.classification} |"
            )
        if len(errors) > 50:
            lines.append(f"| ... | ... | ... | ... | (+{len(errors)-50} omitidos) |")
        lines.append("")
    return "\n".join(lines)


def write_report(content: str, output_path: Path) -> Path:
    """Salva o markdown + retorna o caminho absoluto."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    log.info("relatório salvo em %s", output_path)
    return output_path
