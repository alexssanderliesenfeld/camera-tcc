"""Camada de persistência (SQLAlchemy 2.x).

Estrutura:

- `models.py`         -> Pessoa, Camera, Evento (TCC S3.5.3)
- `session.py`        -> engine + session_scope() para uso em scripts
- `repositories.py`   -> CRUD de alto nível desacoplado dos modelos
- `serialization.py`  -> embedding <-> bytes para BLOB no SQLite
- `exceptions.py`     -> DatabaseError, EntityNotFoundError, ...
"""

from __future__ import annotations

from .exceptions import (
    DatabaseError,
    EntityAlreadyExistsError,
    EntityNotFoundError,
)
from .models import Base, Camera, Evento, Pessoa, Vigilante
from .repositories import (
    CameraRepository,
    EventoRepository,
    PessoaRepository,
    VigilanteRepository,
)
from .serialization import bytes_to_embedding, embedding_to_bytes
from .session import (
    get_engine,
    get_session_factory,
    init_db,
    reset_engine_for_testing,
    session_scope,
)

__all__ = [
    # modelos
    "Base",
    "Pessoa",
    "Camera",
    "Evento",
    "Vigilante",
    # repositórios
    "PessoaRepository",
    "CameraRepository",
    "EventoRepository",
    "VigilanteRepository",
    # session
    "get_engine",
    "get_session_factory",
    "init_db",
    "reset_engine_for_testing",
    "session_scope",
    # serialização
    "embedding_to_bytes",
    "bytes_to_embedding",
    # exceções
    "DatabaseError",
    "EntityNotFoundError",
    "EntityAlreadyExistsError",
]
