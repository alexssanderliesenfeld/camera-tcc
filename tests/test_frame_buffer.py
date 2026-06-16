"""Testes para src/capture/frame_buffer.py."""

from __future__ import annotations

import threading
import time

import numpy as np

from src.capture.frame_buffer import FrameBuffer


def _img(value: int = 0) -> np.ndarray:
    """Pequeno frame fake apenas para identificarmos qual está no buffer."""
    return np.full((4, 4, 3), value, dtype=np.uint8)


def test_latest_returns_none_when_empty():
    buf = FrameBuffer()
    assert buf.latest() is None


def test_put_and_latest():
    buf = FrameBuffer()
    buf.put(_img(1))
    frame = buf.latest()
    assert frame is not None
    assert frame.image[0, 0, 0] == 1
    assert frame.sequence == 1


def test_sequence_monotonic_and_overwrites_old_frame():
    buf = FrameBuffer()
    buf.put(_img(1))
    buf.put(_img(2))
    buf.put(_img(3))
    frame = buf.latest()
    assert frame.image[0, 0, 0] == 3
    assert frame.sequence == 3


def test_get_blocks_until_first_frame():
    buf = FrameBuffer()
    result: list = []

    def consumer():
        result.append(buf.get(timeout=2.0))

    t = threading.Thread(target=consumer)
    t.start()
    time.sleep(0.05)
    buf.put(_img(7))
    t.join(timeout=2.0)
    assert len(result) == 1
    assert result[0] is not None
    assert result[0].image[0, 0, 0] == 7


def test_get_returns_none_on_timeout():
    buf = FrameBuffer()
    assert buf.get(timeout=0.1) is None


def test_get_after_waits_for_newer_sequence():
    buf = FrameBuffer()
    buf.put(_img(1))  # sequence=1
    result: list = []

    def consumer():
        result.append(buf.get_after(last_sequence=1, timeout=2.0))

    t = threading.Thread(target=consumer)
    t.start()
    time.sleep(0.05)
    buf.put(_img(2))  # sequence=2 -> deve acordar o consumidor
    t.join(timeout=2.0)
    assert len(result) == 1
    assert result[0].sequence == 2
    assert result[0].image[0, 0, 0] == 2


def test_get_after_returns_immediately_when_already_newer():
    buf = FrameBuffer()
    buf.put(_img(1))
    buf.put(_img(2))  # sequence=2
    frame = buf.get_after(last_sequence=1, timeout=0.5)
    assert frame is not None
    assert frame.sequence == 2


def test_clear_removes_frame_and_bumps_sequence():
    buf = FrameBuffer()
    buf.put(_img(1))
    seq_before = buf.sequence
    buf.clear()
    assert buf.latest() is None
    assert buf.sequence > seq_before
