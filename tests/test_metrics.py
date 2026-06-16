"""Testes para src/core/metrics.py."""

from __future__ import annotations

import time

import pytest

from src.core.metrics import FpsMeter


def test_fps_zero_with_no_ticks():
    assert FpsMeter().fps() == 0.0


def test_fps_zero_with_one_tick():
    m = FpsMeter()
    m.tick()
    assert m.fps() == 0.0


def test_fps_approximate_after_many_ticks():
    m = FpsMeter(window=20)
    interval = 0.01  # 100 fps teóricos
    for _ in range(20):
        m.tick()
        time.sleep(interval)
    fps = m.fps()
    # Tolerância grande porque sleep não é preciso, mas tem que estar na ordem certa.
    assert 50 < fps < 200, f"esperado ~100 fps, obtido {fps:.1f}"


def test_reset_zeroes_again():
    m = FpsMeter()
    for _ in range(5):
        m.tick()
        time.sleep(0.001)
    assert m.fps() > 0
    m.reset()
    assert m.fps() == 0.0


def test_window_too_small_raises():
    with pytest.raises(ValueError):
        FpsMeter(window=1)
