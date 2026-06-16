"""Consulta de eventos -- espelha as opções do CLI `list_events.py`."""

from __future__ import annotations

from datetime import datetime, time as dtime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session
from src.api.schemas import EventoRead, EventoStatus
from src.database import (
    CameraRepository,
    EntityNotFoundError,
    Evento,
    PessoaRepository,
)

router = APIRouter(prefix="/api/eventos", tags=["eventos"])


def _to_read(evento: Evento) -> EventoRead:
    """Achata as relações pessoa/camera nos campos pessoa_nome/camera_nome."""
    return EventoRead(
        id=evento.id,
        data_hora=evento.data_hora,
        status=evento.status,
        pessoa_id=evento.pessoa_id,
        pessoa_nome=evento.pessoa.nome if evento.pessoa else None,
        camera_id=evento.camera_id,
        camera_nome=evento.camera.nome if evento.camera else None,
        confidence=evento.confidence,
        snapshot_path=evento.snapshot_path,
    )


@router.get("", response_model=list[EventoRead])
def list_eventos(
    limit: int = Query(50, ge=1, le=500),
    pessoa: Optional[str] = Query(None, description="Filtra pelo nome da pessoa."),
    camera: Optional[str] = Query(None, description="Filtra pelo nome da câmera."),
    status_filter: Optional[EventoStatus] = Query(
        None, alias="status", description="Filtra por status."
    ),
    today_only: bool = Query(False, alias="today", description="Apenas eventos de hoje (UTC)."),
    session: Session = Depends(get_db_session),
) -> list[EventoRead]:
    """Lista eventos com filtros opcionais. Mais recentes primeiro."""
    pessoa_id: Optional[int] = None
    camera_id: Optional[int] = None
    if pessoa:
        try:
            pessoa_id = PessoaRepository(session).get_by_name(pessoa).id
        except EntityNotFoundError as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    if camera:
        try:
            camera_id = CameraRepository(session).get_by_name(camera).id
        except EntityNotFoundError as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    stmt = select(Evento).order_by(Evento.data_hora.desc())
    if pessoa_id is not None:
        stmt = stmt.where(Evento.pessoa_id == pessoa_id)
    if camera_id is not None:
        stmt = stmt.where(Evento.camera_id == camera_id)
    if status_filter:
        stmt = stmt.where(Evento.status == status_filter)
    if today_only:
        today_start = datetime.combine(
            datetime.now(timezone.utc).date(), dtime.min, tzinfo=timezone.utc
        )
        stmt = stmt.where(Evento.data_hora >= today_start)
    stmt = stmt.limit(limit)

    rows = list(session.execute(stmt).scalars())
    return [_to_read(e) for e in rows]


@router.get("/{evento_id}", response_model=EventoRead)
def get_evento(
    evento_id: int, session: Session = Depends(get_db_session)
) -> EventoRead:
    evento = session.get(Evento, evento_id)
    if evento is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"evento id={evento_id} não encontrado",
        )
    return _to_read(evento)
