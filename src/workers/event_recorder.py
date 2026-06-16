"""Gravador de eventos com throttling -- núcleo do Módulo 4.

Recebe rostos reconhecidos pelo pipeline e decide:

1. Se grava ou não no banco (anti-spam via throttle por (câmera, chave)).
2. Salva snapshot do frame em `data/snapshots/`.
3. Persiste o evento via `EventoRepository`.

Regras de throttle (definidas com o usuário):

- Conhecidos: 30s entre eventos da mesma pessoa na mesma câmera.
- Desconhecidos: 10s entre eventos "Desconhecido" na mesma câmera (ou seja,
  no máximo 1 evento de desconhecido a cada 10s, mesmo que vários rostos
  estranhos estejam no mesmo frame -- relevante = "tem alguém estranho lá").
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.database import (
    EventoRepository,
    PessoaRepository,
    session_scope,
)
from src.recognition.types import RecognizedFace

log = logging.getLogger(__name__)


_UNKNOWN_KEY = "__unknown__"


class EventRecorder:
    """Decide se grava evento, salva snapshot e persiste no banco."""

    def __init__(
        self,
        snapshots_dir: Path,
        *,
        throttle_known_seconds: float = 30.0,
        throttle_unknown_seconds: float = 10.0,
        save_snapshots: bool = True,
    ):
        self.snapshots_dir = snapshots_dir
        self.throttle_known_seconds = throttle_known_seconds
        self.throttle_unknown_seconds = throttle_unknown_seconds
        self.save_snapshots = save_snapshots

        # Estado: (camera_id, chave) -> last_recorded_monotonic
        # chave = nome da pessoa OU _UNKNOWN_KEY
        self._lock = threading.Lock()
        self._last_recorded: dict[tuple[Optional[int], str], float] = {}

        # Métricas
        self._events_recorded = 0
        self._events_throttled = 0
        self._snapshots_saved = 0

    # ------------------------ API pública ------------------------

    def maybe_record(
        self,
        faces: list[RecognizedFace],
        frame_image: np.ndarray,
        *,
        camera_id: Optional[int] = None,
    ) -> list[int]:
        """Avalia throttling e grava eventos pertinentes.

        Retorna lista de IDs dos eventos criados (vazia se todos throttled
        ou se a lista de faces estava vazia).
        """
        if not faces:
            return []

        now = time.monotonic()
        decisions = self._decide_what_to_record(faces, camera_id, now)
        if not decisions:
            return []

        # Salva 1 snapshot por chamada (não 1 por face -- é o mesmo frame).
        snapshot_path = self._save_snapshot_if_enabled(frame_image, decisions, camera_id)

        return self._persist(decisions, camera_id, snapshot_path)

    def metrics(self) -> dict:
        with self._lock:
            return {
                "events_recorded": self._events_recorded,
                "events_throttled": self._events_throttled,
                "snapshots_saved": self._snapshots_saved,
                "tracked_keys": len(self._last_recorded),
            }

    def reset_throttle(self) -> None:
        """Limpa o estado de throttling (útil em testes)."""
        with self._lock:
            self._last_recorded.clear()

    # ------------------------ lógica interna ------------------------

    def _decide_what_to_record(
        self,
        faces: list[RecognizedFace],
        camera_id: Optional[int],
        now: float,
    ) -> list[dict]:
        """Aplica throttling e retorna a lista de eventos a gravar.

        Cada item: {status, name, confidence}. Para 'desconhecido' name=None.
        """
        out: list[dict] = []
        seen_unknown_in_frame = False

        with self._lock:
            for face in faces:
                if face.match.is_known:
                    key = face.match.name  # type: ignore[assignment]
                    throttle = self.throttle_known_seconds
                    status = "reconhecido"
                    confidence = face.match.confidence
                    name = face.match.name
                else:
                    # Agrupa todos os desconhecidos de UM frame em 1 evento.
                    if seen_unknown_in_frame:
                        continue
                    seen_unknown_in_frame = True
                    key = _UNKNOWN_KEY
                    throttle = self.throttle_unknown_seconds
                    status = "desconhecido"
                    confidence = None
                    name = None

                composite = (camera_id, key)
                last = self._last_recorded.get(composite, 0.0)
                elapsed = now - last
                if elapsed < throttle:
                    self._events_throttled += 1
                    log.debug(
                        "throttled: cam=%s key=%s elapsed=%.1fs (limite %.1fs)",
                        camera_id, key, elapsed, throttle,
                    )
                    continue

                self._last_recorded[composite] = now
                out.append({"status": status, "name": name, "confidence": confidence})
        return out

    def _save_snapshot_if_enabled(
        self,
        frame_image: np.ndarray,
        decisions: list[dict],
        camera_id: Optional[int],
    ) -> Optional[Path]:
        if not self.save_snapshots:
            return None
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        # Nome legível: timestamp + camera_id + nomes ou "unknown"
        names = "_".join(
            "".join(c if c.isalnum() else "" for c in (d["name"] or "unknown"))
            for d in decisions
        )[:80]
        cam_part = f"cam{camera_id}" if camera_id is not None else "camNone"
        path = self.snapshots_dir / f"evt_{ts}_{cam_part}_{names}.jpg"
        if cv2.imwrite(str(path), frame_image):
            with self._lock:
                self._snapshots_saved += 1
            log.debug("snapshot salvo: %s", path)
            return path
        log.warning("falha ao gravar snapshot em %s", path)
        return None

    def _persist(
        self,
        decisions: list[dict],
        camera_id: Optional[int],
        snapshot_path: Optional[Path],
    ) -> list[int]:
        """Grava no banco em uma única transação."""
        evento_ids: list[int] = []
        snap_str = str(snapshot_path) if snapshot_path else None

        with session_scope() as session:
            prepo = PessoaRepository(session)
            erepo = EventoRepository(session)
            for d in decisions:
                pessoa_id: Optional[int] = None
                if d["name"]:
                    p = prepo.find_by_name(d["name"])
                    if p is not None:
                        pessoa_id = p.id
                evento = erepo.record(
                    status=d["status"],
                    pessoa_id=pessoa_id,
                    camera_id=camera_id,
                    confidence=d["confidence"],
                    snapshot_path=snap_str,
                )
                evento_ids.append(evento.id)

        with self._lock:
            self._events_recorded += len(evento_ids)
        return evento_ids
