"""Engine + factory de sessões SQLAlchemy.

Lê `DATABASE_URL` das settings (default: SQLite em `data/camera_tcc.db`).
Para SQLite, habilita FOREIGN KEY (que vem desligado por default no SQLite).
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.core.config import load_settings

from .models import Base

log = logging.getLogger(__name__)

# Engine singleton -- criado na primeira chamada a `get_engine()`.
_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker[Session]] = None
_lock = threading.Lock()


def _build_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Cria o engine com configuração apropriada por backend."""
    connect_args = {}
    extra: dict = {}
    if database_url.startswith("sqlite"):
        # check_same_thread=False permite usar a mesma conexão em múltiplas
        # threads (necessário para o worker do Módulo 4). A consistência é
        # garantida por sessões separadas por thread (scoped_session do SQLAlchemy).
        connect_args["check_same_thread"] = False
        # SQLite :memory: cria um banco diferente por conexão. Para que TODAS
        # as sessões enxerguem o mesmo banco (necessário em testes da API e
        # quando dois threads compartilham estado), usamos StaticPool: pool
        # de tamanho 1 que mantém UMA única conexão para o engine inteiro.
        if ":memory:" in database_url:
            extra["poolclass"] = StaticPool

    engine = create_engine(
        database_url,
        echo=echo,
        future=True,
        connect_args=connect_args,
        **extra,
    )

    # SQLite vem com FOREIGN KEYs desligadas por default; precisamos ligar a cada conexão.
    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fk(dbapi_conn, _):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def get_engine() -> Engine:
    """Retorna o engine singleton (cria na primeira chamada)."""
    global _engine, _session_factory
    with _lock:
        if _engine is None:
            settings = load_settings()
            log.info("conectando ao banco em %s", settings.database_url)
            _engine = _build_engine(settings.database_url)
            _session_factory = sessionmaker(
                _engine, expire_on_commit=False, autoflush=False
            )
        return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Retorna o factory de sessões."""
    if _session_factory is None:
        get_engine()  # popula _session_factory como efeito colateral
    assert _session_factory is not None
    return _session_factory


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Context manager que abre uma sessão, commita ou faz rollback automático.

    Uso:
        with session_scope() as session:
            session.add(...)
            # commit é automático ao sair sem erro
    """
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    """Cria as tabelas se ainda não existirem. Idempotente.

    No Módulo 7 (Fase 3) substituímos isso por Alembic migrations.
    """
    engine = get_engine()
    Base.metadata.create_all(engine)
    log.info("schema garantido em %s", engine.url)


def reset_engine_for_testing(database_url: str = "sqlite:///:memory:") -> Engine:
    """Recria o engine apontando para outro banco. **Use apenas em testes.**"""
    global _engine, _session_factory
    with _lock:
        _engine = _build_engine(database_url)
        _session_factory = sessionmaker(_engine, expire_on_commit=False, autoflush=False)
        Base.metadata.create_all(_engine)
        return _engine
