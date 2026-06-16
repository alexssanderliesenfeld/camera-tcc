"""CRUD de câmeras IP."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session
from src.api.schemas import CameraCreate, CameraRead, CameraUpdate
from src.database import (
    CameraRepository,
    EntityAlreadyExistsError,
    EntityNotFoundError,
)

router = APIRouter(prefix="/api/cameras", tags=["cameras"])


def _mask_url(url: str) -> str:
    """Mascara senha em URLs RTSP. Mantém compatibilidade com manage_camera.py."""
    if "@" not in url or "://" not in url:
        return url
    proto, rest = url.split("://", 1)
    if "@" not in rest:
        return url
    creds, host = rest.split("@", 1)
    if ":" in creds:
        user = creds.split(":", 1)[0]
        return f"{proto}://{user}:***@{host}"
    return url


def _to_read(cam, *, show_secrets: bool) -> CameraRead:
    obj = CameraRead.model_validate(cam)
    if not show_secrets:
        obj = obj.model_copy(update={"rtsp_url": _mask_url(cam.rtsp_url)})
    return obj


@router.get("", response_model=list[CameraRead])
def list_cameras(
    only_active: bool = True,
    show_secrets: bool = Query(False, description="Se true, devolve a URL com a senha em claro."),
    session: Session = Depends(get_db_session),
) -> list[CameraRead]:
    repo = CameraRepository(session)
    return [_to_read(c, show_secrets=show_secrets) for c in repo.list_all(only_active=only_active)]


@router.get("/{camera_id}", response_model=CameraRead)
def get_camera(
    camera_id: int,
    show_secrets: bool = Query(False),
    session: Session = Depends(get_db_session),
) -> CameraRead:
    repo = CameraRepository(session)
    try:
        return _to_read(repo.get_by_id(camera_id), show_secrets=show_secrets)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.post("", response_model=CameraRead, status_code=status.HTTP_201_CREATED)
def create_camera(
    payload: CameraCreate,
    session: Session = Depends(get_db_session),
) -> CameraRead:
    repo = CameraRepository(session)
    try:
        cam = repo.add(
            nome=payload.nome,
            rtsp_url=payload.rtsp_url,
            ip=payload.ip,
            local_instalacao=payload.local_instalacao,
            status=payload.status,
        )
    except EntityAlreadyExistsError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    return _to_read(cam, show_secrets=True)  # devolve a URL completa só ao criar


@router.patch("/{camera_id}", response_model=CameraRead)
def update_camera(
    camera_id: int,
    payload: CameraUpdate,
    session: Session = Depends(get_db_session),
) -> CameraRead:
    repo = CameraRepository(session)
    try:
        cam = repo.get_by_id(camera_id)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    for field in ("nome", "rtsp_url", "ip", "local_instalacao", "status"):
        value = getattr(payload, field)
        if value is not None:
            setattr(cam, field, value)
    session.flush()
    return _to_read(cam, show_secrets=False)


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_camera(
    camera_id: int, session: Session = Depends(get_db_session)
) -> None:
    repo = CameraRepository(session)
    try:
        cam = repo.get_by_id(camera_id)
        repo.remove(cam.nome)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
