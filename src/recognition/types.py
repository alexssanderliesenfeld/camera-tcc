"""Tipos compartilhados pela camada de reconhecimento."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# Embedding facial: vetor float64 com 128 dimensões (saída do dlib/ResNet).
Embedding = np.ndarray  # shape: (128,), dtype=float64


@dataclass(frozen=True)
class FaceLocation:
    """Bounding box de um rosto, no formato (top, right, bottom, left)
    usado pela biblioteca `face_recognition`."""

    top: int
    right: int
    bottom: int
    left: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.top, self.right, self.bottom, self.left)


@dataclass(frozen=True)
class DetectedFace:
    """Rosto detectado em um frame: bbox + embedding (se já calculado)."""

    location: FaceLocation
    embedding: Optional[Embedding] = None


@dataclass(frozen=True)
class Match:
    """Resultado de uma comparação contra o store."""

    name: Optional[str]       # None = desconhecido
    distance: float           # distância euclidiana
    confidence: float         # 1 - distance, clamp [0, 1]

    @property
    def is_known(self) -> bool:
        return self.name is not None


@dataclass(frozen=True)
class RecognizedFace:
    """Rosto detectado + resultado da comparação."""

    location: FaceLocation
    embedding: Embedding
    match: Match
