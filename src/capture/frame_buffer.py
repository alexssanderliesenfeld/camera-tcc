"""Buffer thread-safe de frame único.

A câmera produz frames mais rápido do que o pipeline de reconhecimento
consegue processar. Em vez de enfileirar (e acumular latência), guardamos
SEMPRE só o frame mais recente. Frames velhos são descartados em silêncio.

O consumidor pode bloquear esperando o próximo frame novo (`get_after`),
ou simplesmente pegar o último (`latest`). Cada frame tem um número de
sequência monotônico -- o consumidor usa isso para evitar reprocessar o
mesmo frame duas vezes.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Frame:
    """Frame imutável + metadados."""

    image: np.ndarray
    timestamp: float  # time.monotonic() do momento da captura
    sequence: int     # número monotônico desde o início do buffer


class FrameBuffer:
    """Slot único thread-safe; sempre retorna o frame mais novo."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._frame: Optional[Frame] = None
        self._sequence = 0

    def put(self, image: np.ndarray, timestamp: float | None = None) -> Frame:
        """Substitui o frame atual e acorda quem estiver esperando."""
        ts = timestamp if timestamp is not None else time.monotonic()
        with self._cv:
            self._sequence += 1
            frame = Frame(image=image, timestamp=ts, sequence=self._sequence)
            self._frame = frame
            self._cv.notify_all()
        return frame

    def latest(self) -> Optional[Frame]:
        """Retorna o frame mais recente sem bloquear. None se vazio."""
        with self._lock:
            return self._frame

    def get(self, timeout: float | None = None) -> Optional[Frame]:
        """Bloqueia até existir QUALQUER frame ou estourar o timeout."""
        with self._cv:
            if self._frame is not None:
                return self._frame
            if not self._cv.wait(timeout=timeout):
                return None
            return self._frame

    def get_after(
        self, last_sequence: int, timeout: float | None = None
    ) -> Optional[Frame]:
        """Bloqueia até existir um frame mais novo que `last_sequence`."""
        with self._cv:
            deadline = None if timeout is None else time.monotonic() + timeout
            while self._sequence <= last_sequence:
                remaining = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                if not self._cv.wait(timeout=remaining):
                    return None
            return self._frame

    def clear(self) -> None:
        """Descarta o frame atual (útil ao perder conexão)."""
        with self._cv:
            self._frame = None
            self._sequence += 1
            self._cv.notify_all()

    @property
    def sequence(self) -> int:
        with self._lock:
            return self._sequence
