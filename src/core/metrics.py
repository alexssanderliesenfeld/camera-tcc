"""Métricas de tempo real reutilizáveis (FPS, latência, contadores)."""

from __future__ import annotations

import threading
import time
from collections import deque


class FpsMeter:
    """Média móvel de FPS sobre as últimas `window` leituras.

    Thread-safe: pode ser atualizada por uma thread (a que lê frames) e
    consultada por outra (a que renderiza HUD ou faz log).
    """

    def __init__(self, window: int = 30):
        if window < 2:
            raise ValueError("window deve ser >= 2")
        self._timestamps: deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()

    def tick(self) -> None:
        """Registra um evento (chamado a cada frame lido)."""
        with self._lock:
            self._timestamps.append(time.monotonic())

    def fps(self) -> float:
        """FPS médio na janela. Retorna 0.0 com menos de 2 amostras."""
        with self._lock:
            n = len(self._timestamps)
            if n < 2:
                return 0.0
            elapsed = self._timestamps[-1] - self._timestamps[0]
            return (n - 1) / elapsed if elapsed > 0 else 0.0

    def reset(self) -> None:
        with self._lock:
            self._timestamps.clear()
