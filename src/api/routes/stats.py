"""Métricas agregadas para o dashboard."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session
from src.api.schemas import StatsRead
from src.database import Camera, Evento, Pessoa

router = APIRouter(prefix="/api/stats", tags=["stats"])


@router.get("", response_model=StatsRead)
def get_stats(session: Session = Depends(get_db_session)) -> StatsRead:
    """Snapshot rápido para o dashboard inicial."""
    now = datetime.now(timezone.utc)
    cutoff_24h = now - timedelta(hours=24)

    total_pessoas = session.execute(select(func.count(Pessoa.id))).scalar_one()
    pessoas_ativas = session.execute(
        select(func.count(Pessoa.id)).where(Pessoa.ativo == True)  # noqa: E712
    ).scalar_one()

    total_cameras = session.execute(select(func.count(Camera.id))).scalar_one()
    cameras_ativas = session.execute(
        select(func.count(Camera.id)).where(Camera.status == "ativa")
    ).scalar_one()

    total_eventos = session.execute(select(func.count(Evento.id))).scalar_one()
    eventos_24h = session.execute(
        select(func.count(Evento.id)).where(Evento.data_hora >= cutoff_24h)
    ).scalar_one()
    eventos_reconhecidos_24h = session.execute(
        select(func.count(Evento.id))
        .where(Evento.data_hora >= cutoff_24h)
        .where(Evento.status == "reconhecido")
    ).scalar_one()
    eventos_desconhecidos_24h = session.execute(
        select(func.count(Evento.id))
        .where(Evento.data_hora >= cutoff_24h)
        .where(Evento.status == "desconhecido")
    ).scalar_one()

    ultimo_evento = session.execute(
        select(func.max(Evento.data_hora))
    ).scalar_one()

    return StatsRead(
        total_pessoas=total_pessoas,
        pessoas_ativas=pessoas_ativas,
        total_cameras=total_cameras,
        cameras_ativas=cameras_ativas,
        total_eventos=total_eventos,
        eventos_24h=eventos_24h,
        eventos_reconhecidos_24h=eventos_reconhecidos_24h,
        eventos_desconhecidos_24h=eventos_desconhecidos_24h,
        ultimo_evento=ultimo_evento,
    )
