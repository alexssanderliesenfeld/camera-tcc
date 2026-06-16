"""Comparação de embeddings -- diz se um rosto é alguém conhecido.

Conforme TCC S3.5.2: distância euclidiana com threshold default 0.6
(recomendação da própria documentação do `face_recognition`).
"""

from __future__ import annotations

import numpy as np

from .types import Embedding, Match


class FaceMatcher:
    """Compara um embedding novo contra um catálogo de embeddings conhecidos.

    Args:
        threshold: distância máxima para considerar match (default 0.6).
            Valores menores = mais rigoroso (menos falsos positivos, mais
            falsos negativos).
    """

    def __init__(self, threshold: float = 0.6):
        if not 0 < threshold < 2:
            raise ValueError("threshold típico fica entre 0.3 e 0.7")
        self.threshold = threshold

    def match(
        self,
        query: Embedding,
        known_embeddings: np.ndarray,  # shape (N, 128)
        known_names: list[str],
    ) -> Match:
        """Encontra o melhor match na base. Retorna Match (com name=None se
        nenhum estiver abaixo do threshold)."""
        if known_embeddings.size == 0 or not known_names:
            return Match(name=None, distance=float("inf"), confidence=0.0)
        if known_embeddings.shape[0] != len(known_names):
            raise ValueError(
                "known_embeddings e known_names devem ter o mesmo tamanho"
            )

        # Distância euclidiana de `query` para cada linha de known_embeddings.
        diffs = known_embeddings - query
        distances = np.linalg.norm(diffs, axis=1)
        idx = int(np.argmin(distances))
        best_dist = float(distances[idx])

        if best_dist <= self.threshold:
            confidence = max(0.0, 1.0 - best_dist)
            return Match(name=known_names[idx], distance=best_dist, confidence=confidence)
        return Match(name=None, distance=best_dist, confidence=0.0)
