"""Pipeline de reconhecimento ao vivo: orquestra detector -> encoder -> matcher.

Otimizações conforme TCC S3.5.2:

- **Resize antes da detecção**: detectar em 1920x1080 é caro. Reduzimos
  o frame em ``downscale`` (default 0.5 = 960x540) só para rodar o HOG;
  as coordenadas são reescaladas de volta para o frame original.

- **Skip frames**: processar todos os 30 fps gera trabalho redundante
  (rostos não se movem rápido o suficiente). Pulamos ``frame_skip-1``
  frames a cada um processado.

- **Conversão BGR -> RGB** (face_recognition trabalha em RGB).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from src.core.config import RecognitionSettings

from .detector import FaceDetector
from .encoder import FaceEncoder
from .matcher import FaceMatcher
from .store import FaceStore
from .types import FaceLocation, RecognizedFace

log = logging.getLogger(__name__)


@dataclass
class FrameResult:
    """O que o pipeline retorna para cada frame processado."""

    faces: list[RecognizedFace] = field(default_factory=list)
    processing_ms: float = 0.0  # tempo total (detect + encode + match)
    skipped: bool = False        # True se o frame foi pulado por frame_skip
    detection_ms: float = 0.0
    encoding_ms: float = 0.0
    matching_ms: float = 0.0


class RecognitionPipeline:
    """Orquestra o reconhecimento facial em frames vindos da câmera.

    Args:
        store: catálogo de pessoas conhecidas (deve estar carregado).
        settings: parâmetros (threshold, frame_skip, downscale).
        detector_model: ``"hog"`` (CPU) ou ``"cnn"`` (GPU). Default ``"hog"``.

    Uso típico:

        pipeline = RecognitionPipeline(store)
        for frame in camera_frames:
            result = pipeline.process(frame_bgr)
            for face in result.faces:
                if face.match.is_known:
                    print(f"Identificado: {face.match.name}")
    """

    def __init__(
        self,
        store: FaceStore,
        settings: RecognitionSettings | None = None,
        detector_model: str = "hog",
    ):
        self.store = store
        self.settings = settings or RecognitionSettings()
        self.detector = FaceDetector(model=detector_model)
        self.encoder = FaceEncoder()
        self.matcher = FaceMatcher(threshold=self.settings.threshold)
        self._frame_counter = 0
        # Cache do snapshot do store -- evitamos reconstruir a matriz a cada frame.
        # O store é considerado "estável" durante uma sessão; se mudar em runtime,
        # chame `refresh_store()` manualmente.
        self._known_embeddings, self._known_names = self.store.snapshot()

    def refresh_store(self) -> None:
        """Recarrega o snapshot do store (ex.: após cadastro durante sessão)."""
        self._known_embeddings, self._known_names = self.store.snapshot()

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        """Processa um frame BGR e retorna o resultado.

        Aplica frame_skip: 1 a cada N frames passa pelo pipeline pesado;
        os outros retornam ``FrameResult(skipped=True)`` em microssegundos.
        """
        self._frame_counter += 1
        if self._should_skip():
            return FrameResult(skipped=True)

        t_start = time.monotonic()
        # face_recognition espera RGB; OpenCV entrega BGR.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Resize para acelerar a detecção (TCC S3.5.2).
        scale = self.settings.downscale
        if 0 < scale < 1.0:
            small = cv2.resize(frame_rgb, (0, 0), fx=scale, fy=scale)
        else:
            small = frame_rgb
            scale = 1.0

        # 1) Detecção
        t_det = time.monotonic()
        small_locations = self.detector.detect(small)
        det_ms = (time.monotonic() - t_det) * 1000

        if not small_locations:
            return FrameResult(
                processing_ms=(time.monotonic() - t_start) * 1000,
                detection_ms=det_ms,
            )

        # 2) Encoding (sobre o frame original, com bbox reescalado)
        t_enc = time.monotonic()
        if scale != 1.0:
            full_locations = [
                FaceLocation(
                    top=int(loc.top / scale),
                    right=int(loc.right / scale),
                    bottom=int(loc.bottom / scale),
                    left=int(loc.left / scale),
                )
                for loc in small_locations
            ]
        else:
            full_locations = small_locations
        embeddings = self.encoder.encode(frame_rgb, full_locations)
        enc_ms = (time.monotonic() - t_enc) * 1000

        # 3) Matching contra o store
        t_match = time.monotonic()
        recognized: list[RecognizedFace] = []
        for loc, emb in zip(full_locations, embeddings):
            match_result = self.matcher.match(
                emb, self._known_embeddings, self._known_names
            )
            recognized.append(RecognizedFace(location=loc, embedding=emb, match=match_result))
        match_ms = (time.monotonic() - t_match) * 1000

        total_ms = (time.monotonic() - t_start) * 1000
        return FrameResult(
            faces=recognized,
            processing_ms=total_ms,
            detection_ms=det_ms,
            encoding_ms=enc_ms,
            matching_ms=match_ms,
        )

    def _should_skip(self) -> bool:
        skip = self.settings.frame_skip
        if skip <= 1:
            return False
        # frame_counter é 1-based, processa quando counter % skip == 1
        return (self._frame_counter % skip) != 1


def encode_image_file(image_path, *, max_dim: int = 1000) -> Optional[np.ndarray]:
    """Utilitário: lê uma imagem do disco e retorna o embedding do (único)
    rosto mais proeminente. Retorna None se nenhum rosto encontrado.

    max_dim: redimensiona para que o lado maior fique em max_dim pixels antes
    de detectar -- evita lentidão extrema em fotos de celular (12MP+).
    """
    import face_recognition as fr

    img = fr.load_image_file(str(image_path))  # RGB, shape (H, W, 3)

    # Downscale se necessário -- HOG é O(n^2); fotos de celular travam sem isso.
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        import cv2
        img = cv2.resize(img, (new_w, new_h))

    locations = fr.face_locations(img, model="hog", number_of_times_to_upsample=1)
    if not locations:
        return None
    if len(locations) > 1:
        # Pega o rosto maior (mais provável de ser o sujeito principal).
        locations.sort(
            key=lambda loc: (loc[2] - loc[0]) * (loc[1] - loc[3]),
            reverse=True,
        )
        locations = locations[:1]
    encodings = fr.face_encodings(img, known_face_locations=locations, num_jitters=1)
    if not encodings:
        return None
    return np.ascontiguousarray(encodings[0], dtype=np.float64)
