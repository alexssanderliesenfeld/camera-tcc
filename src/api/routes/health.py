"""Healthcheck endpoint."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session
from src.api.schemas import HealthRead
from src.database import Pessoa

router = APIRouter(tags=["health"])


@router.get("/api/health", response_model=HealthRead)
def health(session: Session = Depends(get_db_session)) -> HealthRead:
    """Confirma se o serviço está vivo e o banco responde."""
    try:
        count = session.execute(select(Pessoa)).scalars().all()
        n = len(count)
        db_status = "ok"
    except Exception:
        n = 0
        db_status = "error"
    return HealthRead(
        timestamp=datetime.now(timezone.utc),
        database=db_status,
        pessoas_carregadas=n,
    )
