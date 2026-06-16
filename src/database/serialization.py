"""Serialização de embeddings numpy <-> bytes para armazenamento BLOB no SQLite.

Garantimos float64 contíguo (compatível com `np.frombuffer`). 128 dim x 8
bytes = 1024 bytes por pessoa -- barato.
"""

from __future__ import annotations

import numpy as np

EMBEDDING_DTYPE = np.float64
EMBEDDING_DIM = 128
EMBEDDING_BYTES = EMBEDDING_DIM * 8  # 1024


def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    """Converte um embedding (128,) float64 em bytes para gravar no BLOB."""
    if embedding.shape != (EMBEDDING_DIM,):
        raise ValueError(
            f"embedding deve ter shape ({EMBEDDING_DIM},), tem {embedding.shape}"
        )
    arr = np.ascontiguousarray(embedding, dtype=EMBEDDING_DTYPE)
    return arr.tobytes()


def bytes_to_embedding(blob: bytes) -> np.ndarray:
    """Converte os bytes do BLOB de volta em um embedding numpy."""
    if len(blob) != EMBEDDING_BYTES:
        raise ValueError(
            f"BLOB tem {len(blob)} bytes, esperava {EMBEDDING_BYTES} "
            f"(dim={EMBEDDING_DIM} x 8)"
        )
    arr = np.frombuffer(blob, dtype=EMBEDDING_DTYPE)
    # frombuffer retorna read-only; copia para liberar mutabilidade caso
    # algum cliente precise.
    return np.ascontiguousarray(arr.copy())
