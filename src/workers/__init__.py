"""Camada de workers -- orquestração runtime do sistema (Módulo 4).

- `EventRecorder` -- decide se grava evento (throttling) e persiste no DB
- `RecognitionWorker` -- junta RTSPClient + RecognitionPipeline + EventRecorder
"""

from __future__ import annotations

from .event_recorder import EventRecorder
from .recognition_worker import RecognitionWorker, WorkerStats

__all__ = ["EventRecorder", "RecognitionWorker", "WorkerStats"]
