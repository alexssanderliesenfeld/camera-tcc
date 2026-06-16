"""Geração de embeddings faciais (vetores 128-D) -- TCC S3.5.2.

Cada rosto é convertido em um vetor numérico único e comparável que captura
suas características. Internamente usa a CNN ResNet do dlib pré-treinada.
"""

from __future__ import annotations

import face_recognition
import numpy as np

from .types import Embedding, FaceLocation


class FaceEncoder:
    """Extrai embeddings 128-D de rostos já detectados.

    Args:
        num_jitters: quantas variações pequenas (rotação/blur) aplicamos
            antes de gerar o embedding final, fazendo a média. Maior =
            mais robusto mas mais lento. Default 1 (sem jitter).
        model: ``"small"`` (5 landmarks, mais rápido) ou ``"large"`` (68
            landmarks, mais preciso). Default ``"small"`` para tempo real.
    """

    def __init__(self, num_jitters: int = 1, model: str = "small"):
        self.num_jitters = num_jitters
        self.model = model

    def encode(
        self, frame_rgb: np.ndarray, locations: list[FaceLocation]
    ) -> list[Embedding]:
        """Gera embeddings para os rostos nas posições dadas.

        Retorna uma lista paralela à de `locations` (mesmo tamanho/ordem).
        """
        if not locations:
            return []
        raw_locs = [loc.as_tuple() for loc in locations]
        encodings = face_recognition.face_encodings(
            frame_rgb,
            known_face_locations=raw_locs,
            num_jitters=self.num_jitters,
            model=self.model,
        )
        # Garantimos float64 contíguo -- facilita serialização e comparações.
        return [np.ascontiguousarray(e, dtype=np.float64) for e in encodings]
