"""Worker autônomo: junta câmera + reconhecimento + gravação de eventos.

Roda no main thread (consome do `RTSPClient`, que tem sua própria thread
de leitura). Encerramento limpo via `stop_event` -- o `run_worker.py` vai
amarrar isso a SIGINT/SIGTERM.

Não é thread em si -- é uma classe que TEM um loop. Esse design facilita
o debugging e o tratamento de signals (que só funcionam no main thread).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from src.capture import RTSPClient
from src.recognition import RecognitionPipeline

from .event_recorder import EventRecorder

log = logging.getLogger(__name__)


@dataclass
class WorkerStats:
    """Estatísticas de uma execução do worker."""

    started_at: float = 0.0
    frames_received: int = 0
    frames_processed: int = 0  # passaram pelo pipeline (skipped não conta)
    frames_skipped: int = 0
    frames_with_face: int = 0
    events_recorded: int = 0
    events_throttled: int = 0
    last_proc_ms: float = 0.0
    proc_times: list[float] = field(default_factory=list)

    @property
    def avg_proc_ms(self) -> float:
        return sum(self.proc_times) / len(self.proc_times) if self.proc_times else 0.0

    @property
    def max_proc_ms(self) -> float:
        return max(self.proc_times) if self.proc_times else 0.0


class RecognitionWorker:
    """Orquestra captura -> reconhecimento -> gravação para uma câmera."""

    def __init__(
        self,
        client: RTSPClient,
        pipeline: RecognitionPipeline,
        recorder: EventRecorder,
        *,
        camera_id: Optional[int] = None,
    ):
        self.client = client
        self.pipeline = pipeline
        self.recorder = recorder
        self.camera_id = camera_id
        self.stats = WorkerStats()

    def run(
        self,
        stop_event: threading.Event,
        *,
        first_frame_timeout: float = 10.0,
        idle_log_seconds: float = 10.0,
    ) -> int:
        """Loop principal. Retorna código de saída (0 = ok).

        Args:
            stop_event: setado por SIGINT/SIGTERM ou pelo --duration.
            first_frame_timeout: máximo para esperar pelo primeiro frame.
            idle_log_seconds: a cada N segundos imprime uma linha de status.
        """
        self.client.start()
        self.stats.started_at = time.monotonic()

        first = self.client.wait_first_frame(timeout=first_frame_timeout)
        if first is None:
            m = self.client.metrics()
            log.error("worker abortando: %s", m["last_error"])
            self.client.stop()
            return 2

        log.info(
            "worker iniciado para camera_id=%s (resolução=%dx%d)",
            self.camera_id, first.image.shape[1], first.image.shape[0],
        )

        last_seq = first.sequence
        last_status_log = time.monotonic()
        last_known_reconnects = 0

        try:
            while not stop_event.is_set():
                frame = self.client.frames.get_after(last_seq, timeout=1.0)
                now = time.monotonic()

                # Detecta reconexões para logar
                cap_metrics = self.client.metrics()
                if cap_metrics["reconnects"] > last_known_reconnects:
                    delta = cap_metrics["reconnects"] - last_known_reconnects
                    last_known_reconnects = cap_metrics["reconnects"]
                    log.warning(
                        "queda de conexão detectada (+%d reconexão(ões), total=%d)",
                        delta, cap_metrics["reconnects"],
                    )

                if frame is None:
                    # Sem frame novo neste ciclo. Loga periodicamente.
                    if now - last_status_log >= idle_log_seconds:
                        self._log_status(cap_metrics)
                        last_status_log = now
                    continue

                last_seq = frame.sequence
                self.stats.frames_received += 1

                # Pipeline + gravação
                result = self.pipeline.process(frame.image)
                if result.skipped:
                    self.stats.frames_skipped += 1
                    continue

                self.stats.frames_processed += 1
                self.stats.last_proc_ms = result.processing_ms
                self.stats.proc_times.append(result.processing_ms)

                if result.faces:
                    self.stats.frames_with_face += 1
                    new_event_ids = self.recorder.maybe_record(
                        result.faces, frame.image, camera_id=self.camera_id
                    )
                    if new_event_ids:
                        names = [
                            f.match.name if f.match.is_known else "Desconhecido"
                            for f in result.faces
                        ]
                        log.info(
                            "evento(s) gravado(s) ids=%s pessoa(s)=%s proc=%.0fms",
                            new_event_ids, names, result.processing_ms,
                        )

                if now - last_status_log >= idle_log_seconds:
                    self._log_status(cap_metrics)
                    last_status_log = now
        finally:
            log.info("encerrando -- liberando câmera (até 2s)...")
            self.client.stop(timeout=2.0)
            # Sincroniza métricas finais do recorder.
            rec = self.recorder.metrics()
            self.stats.events_recorded = rec["events_recorded"]
            self.stats.events_throttled = rec["events_throttled"]
            log.info("worker encerrado")

        return 0

    def _log_status(self, cap_metrics: dict) -> None:
        rec = self.recorder.metrics()
        log.info(
            "status: fps_captura=%.1f frames_proc=%d com_face=%d "
            "eventos=%d throttled=%d proc_medio=%.0fms reconexoes=%d",
            cap_metrics["fps"],
            self.stats.frames_processed,
            self.stats.frames_with_face,
            rec["events_recorded"],
            rec["events_throttled"],
            self.stats.avg_proc_ms,
            cap_metrics["reconnects"],
        )
