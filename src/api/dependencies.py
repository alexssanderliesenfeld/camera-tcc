"""Dependências reutilizáveis das rotas (injeção via FastAPI Depends).

Padrão: cada rota declara `session: Session = Depends(get_db_session)`
e a sessão é aberta/fechada automaticamente pelo FastAPI.
"""

from __future__ import annotations

from typing import Generator

from sqlalchemy.orm import Session

from src.database import get_session_factory


def get_db_session() -> Generator[Session, None, None]:
    """Yields uma sessão SQLAlchemy; commit/rollback automáticos."""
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
