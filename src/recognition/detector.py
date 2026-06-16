"""Detecção facial -- encontra onde estão os rostos em um frame.

Usa HOG (Histogram of Oriented Gradients) via `face_recognition.face_locations`,
conforme TCC S3.5.2: bom equilíbrio entre velocidade e precisão em CPU.

A CNN do dlib seria mais precisa, mas exige GPU para tempo real.
"""

from __future__ import annotations

from typing import Literal

import face_recognition
import numpy as np

from .types import FaceLocation


DetectorModel = Literal["hog", "cnn"]


class FaceDetector:
    """Localiza rostos em um frame BGR ou RGB.

    Args:
        model: ``"hog"`` (padrão, CPU) ou ``"cnn"`` (mais lento, requer GPU
            via dlib compilado com CUDA -- não é o caso do nosso wheel).
        upsample: quantas vezes amplia a imagem antes de buscar rostos.
            Mais alto = detecta rostos menores, mas mais lento.
    """

    def __init__(self, model: DetectorModel = "hog", upsample: int = 1):
        self.model = model
        self.upsample = upsample

    def detect(self, frame_rgb: np.ndarray) -> list[FaceLocation]:
        """Detecta rostos em um frame RGB. Retorna lista (vazia se nenhum)."""
        raw = face_recognition.face_locations(
            frame_rgb,
            number_of_times_to_upsample=self.upsample,
            model=self.model,
        )
        return [FaceLocation(*loc) for loc in raw]
