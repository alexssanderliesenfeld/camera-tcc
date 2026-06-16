"""Testes da matemática dos benchmarks (não tocam em câmera nem disco)."""

from __future__ import annotations

import pytest

from src.benchmarks import (
    AccuracyReport,
    PerformanceReport,
    PerSampleTiming,
    classify_prediction,
)


# ---------------------------- classify_prediction ----------------------------


def test_classify_tp_correct_known():
    """Cadastrado X identificado como X -> TP."""
    assert classify_prediction(expected="Alice", predicted="Alice") == "TP"


def test_classify_tn_correct_unknown():
    """Não cadastrado, rejeitado -> TN."""
    assert classify_prediction(expected=None, predicted=None) == "TN"


def test_classify_fp_unknown_accepted():
    """Não cadastrado mas o sistema "reconheceu" como Alice -> FP."""
    assert classify_prediction(expected=None, predicted="Alice") == "FP"


def test_classify_fp_wrong_person():
    """Cadastrado X mas reconhecido como Y -> FP (confundiu)."""
    assert classify_prediction(expected="Alice", predicted="Bob") == "FP"


def test_classify_fn_known_rejected():
    """Cadastrado X mas rejeitado como desconhecido -> FN."""
    assert classify_prediction(expected="Alice", predicted=None) == "FN"


# ---------------------------- AccuracyReport ----------------------------


def _make_report(tp=0, tn=0, fp=0, fn=0, threshold=0.6) -> AccuracyReport:
    return AccuracyReport(tp=tp, tn=tn, fp=fp, fn=fn, threshold=threshold)


def test_accuracy_perfect():
    """Sem erros = 100% de accuracy."""
    r = _make_report(tp=10, tn=10, fp=0, fn=0)
    assert r.accuracy == 1.0
    assert r.far == 0.0
    assert r.frr == 0.0
    assert r.f1 == 1.0


def test_accuracy_zero():
    """Sem acertos = 0% de accuracy."""
    r = _make_report(tp=0, tn=0, fp=10, fn=10)
    assert r.accuracy == 0.0


def test_far_calculation():
    """FAR = FP / (FP + TN). Com 5 FP e 95 TN -> 5%."""
    r = _make_report(tp=0, tn=95, fp=5, fn=0)
    assert r.far == pytest.approx(0.05)


def test_frr_calculation():
    """FRR = FN / (FN + TP). Com 3 FN e 97 TP -> 3%."""
    r = _make_report(tp=97, tn=0, fp=0, fn=3)
    assert r.frr == pytest.approx(0.03)


def test_precision_recall_f1_balanced():
    """Caso clássico: 50 TP, 5 FP, 5 FN. Precision=Recall=0.909, F1=0.909."""
    r = _make_report(tp=50, tn=0, fp=5, fn=5)
    assert r.precision == pytest.approx(50 / 55)
    assert r.recall == pytest.approx(50 / 55)
    assert r.f1 == pytest.approx(50 / 55)


def test_zero_division_safe():
    """Sem amostras nenhuma -> tudo 0, sem ZeroDivisionError."""
    r = _make_report()
    assert r.accuracy == 0.0
    assert r.far == 0.0
    assert r.frr == 0.0
    assert r.precision == 0.0
    assert r.recall == 0.0
    assert r.f1 == 0.0


def test_evaluated_excludes_no_face():
    """`evaluated` é só TP+TN+FP+FN (não conta as no_face)."""
    r = _make_report(tp=5, tn=5, fp=1, fn=2)
    r.no_face = 3
    r.total_samples = 16
    assert r.evaluated == 13


# ---------------------------- PerformanceReport ----------------------------


def _t(total, det=0.0, enc=0.0, match=0.0, n=1) -> PerSampleTiming:
    return PerSampleTiming(
        total_ms=total, detection_ms=det, encoding_ms=enc,
        matching_ms=match, n_faces=n,
    )


def test_fps_calculation():
    r = PerformanceReport(duration_s=10.0, frames_received=300, frames_processed=150)
    assert r.fps_capture == 30.0
    assert r.fps_processed == 15.0


def test_stats_empty():
    r = PerformanceReport()
    s = r.stats_ms()
    assert s["avg"] == s["p50"] == s["p95"] == s["p99"] == s["max"] == 0.0


def test_stats_basic():
    r = PerformanceReport(timings=[_t(100), _t(200), _t(300), _t(400), _t(500)])
    s = r.stats_ms()
    assert s["avg"] == 300.0
    assert s["max"] == 500.0


def test_meets_tcc_threshold():
    """Critério S3.6.6 #1: avg < 500ms."""
    fast = PerformanceReport(timings=[_t(200), _t(300), _t(250)])
    slow = PerformanceReport(timings=[_t(550), _t(600)])
    assert fast.meets_tcc_threshold is True
    assert slow.meets_tcc_threshold is False


def test_stage_avg():
    r = PerformanceReport(timings=[
        _t(100, det=50, enc=40, match=10),
        _t(200, det=100, enc=80, match=20),
    ])
    stages = r.stage_avg_ms()
    assert stages["detection"] == 75.0
    assert stages["encoding"] == 60.0
    assert stages["matching"] == 15.0
