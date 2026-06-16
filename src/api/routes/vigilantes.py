"""CRUD de vigilantes (destinatários de notificação)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session
from src.api.schemas import VigilanteCreate, VigilanteRead, VigilanteUpdate
from src.database import (
    EntityAlreadyExistsError,
    EntityNotFoundError,
    VigilanteRepository,
)

router = APIRouter(prefix="/api/vigilantes", tags=["vigilantes"])


@router.get("", response_model=list[VigilanteRead])
def list_vigilantes(
    only_active: bool = False,
    session: Session = Depends(get_db_session),
) -> list[VigilanteRead]:
    repo = VigilanteRepository(session)
    return [VigilanteRead.model_validate(v) for v in repo.list_all(only_active=only_active)]


@router.get("/{vigilante_id}", response_model=VigilanteRead)
def get_vigilante(
    vigilante_id: int, session: Session = Depends(get_db_session)
) -> VigilanteRead:
    repo = VigilanteRepository(session)
    try:
        return VigilanteRead.model_validate(repo.get_by_id(vigilante_id))
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.post("", response_model=VigilanteRead, status_code=status.HTTP_201_CREATED)
def create_vigilante(
    payload: VigilanteCreate,
    session: Session = Depends(get_db_session),
) -> VigilanteRead:
    repo = VigilanteRepository(session)
    try:
        v = repo.add(
            nome=payload.nome,
            email=payload.email,
            telefone=payload.telefone,
            ativo=payload.ativo,
        )
    except EntityAlreadyExistsError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    return VigilanteRead.model_validate(v)


@router.patch("/{vigilante_id}", response_model=VigilanteRead)
def update_vigilante(
    vigilante_id: int,
    payload: VigilanteUpdate,
    session: Session = Depends(get_db_session),
) -> VigilanteRead:
    repo = VigilanteRepository(session)
    try:
        v = repo.get_by_id(vigilante_id)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    for field in ("nome", "email", "telefone", "ativo"):
        value = getattr(payload, field)
        if value is not None:
            setattr(v, field, value)
    session.flush()
    return VigilanteRead.model_validate(v)


@router.delete("/{vigilante_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_vigilante(
    vigilante_id: int, session: Session = Depends(get_db_session)
) -> None:
    repo = VigilanteRepository(session)
    try:
        repo.remove(vigilante_id)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
