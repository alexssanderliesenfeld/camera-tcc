"""FaceStore -- fachada sobre o `PessoaRepository` (Módulo 3).

Esta classe substituiu a versão antiga em NPZ. **A API pública é a mesma**
(add, remove, has, snapshot, names, info, len), então o código que consome
(enroll_face.py, recognize_live.py, RecognitionPipeline) não muda.

A escolha do backend é controlada por `DATABASE_URL` no `.env`:
- SQLite (default no dev)
- PostgreSQL (prod, futuro)
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from src.database import (
    EntityAlreadyExistsError,
    EntityNotFoundError,
    PessoaRepository,
    init_db,
    session_scope,
)

from .exceptions import PersonAlreadyExistsError, PersonNotFoundError
from .types import Embedding


class FaceStore:
    """Catálogo de pessoas cadastradas, agora persistido em banco relacional.

    Thread-safe: cada operação abre sua própria sessão (via `session_scope`),
    então múltiplas threads podem usar a mesma instância de FaceStore sem
    travar entre si.
    """

    def __init__(self, _path_ignored: Optional[Path] = None):
        # _path_ignored: aceito por compatibilidade com a API antiga (NPZ
        # passava o path do arquivo). No backend SQLite o path é decidido
        # pelo DATABASE_URL -- ignoramos o argumento.
        self._lock = threading.Lock()
        init_db()  # garante que as tabelas existam (idempotente)

    # ------------------------ leitura ------------------------

    def __len__(self) -> int:
        with session_scope() as session:
            return PessoaRepository(session).count(only_active=True)

    def names(self) -> list[str]:
        with session_scope() as session:
            return [p.nome for p in PessoaRepository(session).list_all()]

    def has(self, name: str) -> bool:
        with session_scope() as session:
            return PessoaRepository(session).find_by_name(name) is not None

    def snapshot(self) -> tuple[np.ndarray, list[str]]:
        """Retorna (embeddings_matrix, names) para uso pelo FaceMatcher."""
        with session_scope() as session:
            return PessoaRepository(session).snapshot_embeddings()

    def info(self) -> dict:
        from src.core.config import load_settings

        settings = load_settings()
        with session_scope() as session:
            repo = PessoaRepository(session)
            people = repo.list_all()
            most_recent = max((p.data_cadastro for p in people), default=None)
            return {
                "backend": settings.database_url,
                "count": len(people),
                "names": [p.nome for p in people],
                "exists": True,
                "modified_at": most_recent.isoformat() if most_recent else None,
            }

    # ------------------------ escrita ------------------------

    def add(
        self, name: str, embedding: Embedding, *, overwrite: bool = False
    ) -> None:
        if embedding.shape != (128,):
            raise ValueError(f"embedding deve ter shape (128,), tem {embedding.shape}")
        with self._lock, session_scope() as session:
            repo = PessoaRepository(session)
            try:
                if overwrite:
                    repo.upsert(name, embedding)
                else:
                    repo.add(name, embedding)
            except EntityAlreadyExistsError as e:
                raise PersonAlreadyExistsError(
                    f"'{name}' já existe -- use overwrite=True para substituir"
                ) from e

    def remove(self, name: str) -> None:
        with self._lock, session_scope() as session:
            try:
                PessoaRepository(session).remove(name)
            except EntityNotFoundError as e:
                raise PersonNotFoundError(f"'{name}' não está cadastrado") from e


# ------------------------ helpers de compatibilidade ------------------------


def default_store_path() -> Path:
    """Compatibilidade com a API antiga. Retorna o path do arquivo SQLite."""
    from src.core.config import DATA_DIR

    return DATA_DIR / "camera_tcc.db"


def load_default_store() -> FaceStore:
    """Cria/abre o store padrão. Idempotente (init_db só cria se faltar)."""
    return FaceStore()
