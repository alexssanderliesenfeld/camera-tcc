"""Rotas server-side rendered (HTML) -- Módulo 6.

Lê o estado do banco e renderiza templates Jinja2. Os formulários POSTam
de volta para essas mesmas rotas (padrão clássico HTML/forms), e cada
ação retorna um RedirectResponse para a listagem correspondente.

A camada REST (/api/...) continua existindo paralela para a Fase 3
(quando o sistema for consumido por outros clientes além da própria UI).
"""

from __future__ import annotations

from datetime import datetime, time as dtime, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session
from src.database import (
    Camera,
    CameraRepository,
    EntityAlreadyExistsError,
    EntityNotFoundError,
    Evento,
    Pessoa,
    PessoaRepository,
    VigilanteRepository,
)
from src.web import TEMPLATES_DIR

router = APIRouter(tags=["web"], include_in_schema=False)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ----------------------- filtros Jinja2 -----------------------


_LOCAL_TZ = ZoneInfo("America/Sao_Paulo")  # BRT (UTC-3) -- TCC do CIENTECH Oeste


def _localtime_filter(dt: Optional[datetime]) -> Optional[datetime]:
    """Converte um datetime UTC (ou naive) para horário de Brasília.

    Usado nos templates: ``{{ evento.data_hora | localtime }}``.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(_LOCAL_TZ)


templates.env.filters["localtime"] = _localtime_filter


# --------------------------- helpers ---------------------------


def _mask_url(url: str) -> str:
    """Mascara senha em URLs RTSP."""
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


def _ctx(**extra) -> dict:
    """Contexto base passado a todos os templates (NAO inclui request -- o
    Jinja2Templates já injeta automaticamente quando chamamos
    `templates.TemplateResponse(request, name, ctx)` na assinatura nova)."""
    return {
        "current_year": datetime.now(timezone.utc).year,
        **extra,
    }


def _stats_dict(session: Session) -> dict:
    """Mesma lógica do GET /api/stats, mas dict para template."""
    from datetime import timedelta

    now = datetime.now(timezone.utc)
    cutoff_24h = now - timedelta(hours=24)
    return {
        "pessoas_ativas": session.execute(
            select(func.count(Pessoa.id)).where(Pessoa.ativo == True)  # noqa: E712
        ).scalar_one(),
        "cameras_ativas": session.execute(
            select(func.count(Camera.id)).where(Camera.status == "ativa")
        ).scalar_one(),
        "total_eventos": session.execute(
            select(func.count(Evento.id))
        ).scalar_one(),
        "eventos_24h": session.execute(
            select(func.count(Evento.id)).where(Evento.data_hora >= cutoff_24h)
        ).scalar_one(),
    }


# --------------------------- login (placeholder) ---------------------------


@router.get("/login", response_class=HTMLResponse)
def login_form(request: Request):
    return templates.TemplateResponse(request, "login.html", _ctx())


@router.post("/login")
def login_submit(username: str = Form(...), password: str = Form(...)):
    # Placeholder: aceita qualquer credencial e redireciona pro dashboard.
    # Auth real (JWT + RBAC) entra na Fase 3.
    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


# --------------------------- dashboard ---------------------------


@router.get("/", response_class=HTMLResponse)
def dashboard(
    request: Request,
    camera_id: Optional[int] = Query(None),
    session: Session = Depends(get_db_session),
):
    crepo = CameraRepository(session)
    cameras = crepo.list_all(only_active=True)

    active_camera = None
    if cameras:
        if camera_id is not None:
            active_camera = next((c for c in cameras if c.id == camera_id), cameras[0])
        else:
            active_camera = cameras[0]

    recent_events = list(
        session.execute(
            select(Evento).order_by(Evento.data_hora.desc()).limit(10)
        ).scalars()
    )

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        _ctx(
            stats=_stats_dict(session),
            cameras=cameras,
            active_camera=active_camera,
            recent_events=[_evento_view(e) for e in recent_events],
        ),
    )


@router.get("/partials/recent-events", response_class=HTMLResponse)
def partial_recent_events(
    request: Request, session: Session = Depends(get_db_session)
):
    """Fragmento HTMX: lista de eventos recentes do dashboard."""
    recent = list(
        session.execute(
            select(Evento).order_by(Evento.data_hora.desc()).limit(10)
        ).scalars()
    )
    return templates.TemplateResponse(
        request,
        "_recent_events.html",
        _ctx(recent_events=[_evento_view(e) for e in recent]),
    )


# --------------------------- pessoas ---------------------------


@router.get("/pessoas", response_class=HTMLResponse)
def list_pessoas_page(
    request: Request, session: Session = Depends(get_db_session)
):
    repo = PessoaRepository(session)
    pessoas = repo.list_all(only_active=False)
    return templates.TemplateResponse(
        request, "pessoas.html", _ctx(pessoas=pessoas, flash=None)
    )


@router.post("/pessoas/{pessoa_id}/toggle")
def toggle_pessoa(pessoa_id: int, session: Session = Depends(get_db_session)):
    repo = PessoaRepository(session)
    try:
        p = repo.get_by_id(pessoa_id)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    p.ativo = not p.ativo
    session.flush()
    return RedirectResponse(url="/pessoas", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/pessoas/{pessoa_id}/delete")
def delete_pessoa_form(pessoa_id: int, session: Session = Depends(get_db_session)):
    repo = PessoaRepository(session)
    try:
        p = repo.get_by_id(pessoa_id)
        repo.remove(p.nome)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return RedirectResponse(url="/pessoas", status_code=status.HTTP_303_SEE_OTHER)


# --------------------------- câmeras ---------------------------


def _camera_view(c: Camera) -> dict:
    return {
        "id": c.id,
        "nome": c.nome,
        "ip": c.ip,
        "local_instalacao": c.local_instalacao,
        "rtsp_url_masked": _mask_url(c.rtsp_url),
        "status": c.status,
    }


@router.get("/cameras", response_class=HTMLResponse)
def list_cameras_page(
    request: Request,
    error: str = Query(""),
    nome: str = Query(""),
    session: Session = Depends(get_db_session),
):
    repo = CameraRepository(session)
    cameras = [_camera_view(c) for c in repo.list_all(only_active=False)]
    flash = None
    show_form = False
    if error == "duplicate":
        flash = {"kind": "red", "message": f"Câmera com nome {nome!r} já existe."}
        show_form = True
    return templates.TemplateResponse(
        request,
        "cameras.html",
        _ctx(cameras=cameras, flash=flash, show_form=show_form),
    )


@router.post("/cameras")
def create_camera_form(
    nome: str = Form(...),
    rtsp_url: str = Form(...),
    ip: str = Form(""),
    local_instalacao: str = Form(""),
    session: Session = Depends(get_db_session),
):
    repo = CameraRepository(session)
    try:
        repo.add(
            nome=nome.strip(),
            rtsp_url=rtsp_url.strip(),
            ip=ip.strip() or None,
            local_instalacao=local_instalacao.strip() or None,
        )
    except EntityAlreadyExistsError:
        return RedirectResponse(
            url=f"/cameras?error=duplicate&nome={nome}",
            status_code=status.HTTP_303_SEE_OTHER,
        )
    return RedirectResponse(url="/cameras", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/cameras/{camera_id}/delete")
def delete_camera_form(camera_id: int, session: Session = Depends(get_db_session)):
    repo = CameraRepository(session)
    try:
        c = repo.get_by_id(camera_id)
        repo.remove(c.nome)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return RedirectResponse(url="/cameras", status_code=status.HTTP_303_SEE_OTHER)


# --------------------------- eventos ---------------------------


def _evento_view(e: Evento) -> dict:
    return {
        "id": e.id,
        "data_hora": e.data_hora,
        "status": e.status,
        "pessoa_nome": e.pessoa.nome if e.pessoa else None,
        "camera_nome": e.camera.nome if e.camera else None,
        "confidence": e.confidence,
        "snapshot_path": e.snapshot_path,
    }


@router.get("/eventos", response_class=HTMLResponse)
def list_eventos_page(
    request: Request,
    pessoa: str = Query(""),
    camera: str = Query(""),
    status_q: str = Query("", alias="status"),
    today: bool = Query(False),
    session: Session = Depends(get_db_session),
):
    stmt = select(Evento).order_by(Evento.data_hora.desc()).limit(200)
    if pessoa:
        try:
            pid = PessoaRepository(session).get_by_name(pessoa).id
            stmt = stmt.where(Evento.pessoa_id == pid)
        except EntityNotFoundError:
            pass
    if camera:
        try:
            cid = CameraRepository(session).get_by_name(camera).id
            stmt = stmt.where(Evento.camera_id == cid)
        except EntityNotFoundError:
            pass
    if status_q in ("reconhecido", "desconhecido"):
        stmt = stmt.where(Evento.status == status_q)
    if today:
        today_start = datetime.combine(
            datetime.now(timezone.utc).date(), dtime.min, tzinfo=timezone.utc
        )
        stmt = stmt.where(Evento.data_hora >= today_start)

    eventos = [_evento_view(e) for e in session.execute(stmt).scalars()]

    pessoas_lista = PessoaRepository(session).list_all(only_active=False)
    cameras_lista = CameraRepository(session).list_all(only_active=False)

    return templates.TemplateResponse(
        request,
        "eventos.html",
        _ctx(
            eventos=eventos,
            pessoas_lista=pessoas_lista,
            cameras_lista=cameras_lista,
            filters={"pessoa": pessoa, "camera": camera, "status": status_q, "today": today},
        ),
    )


@router.get("/snapshots/{evento_id}")
def get_snapshot(evento_id: int, session: Session = Depends(get_db_session)):
    """Serve o snapshot JPG do evento. 404 se não houver caminho ou arquivo sumiu."""
    e = session.get(Evento, evento_id)
    if e is None or not e.snapshot_path:
        raise HTTPException(status_code=404, detail="snapshot não disponível")
    path = Path(e.snapshot_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"arquivo {path.name} não encontrado")
    return FileResponse(path, media_type="image/jpeg")


# --------------------------- vigilantes ---------------------------


@router.get("/vigilantes", response_class=HTMLResponse)
def list_vigilantes_page(
    request: Request, session: Session = Depends(get_db_session)
):
    repo = VigilanteRepository(session)
    vigilantes = repo.list_all(only_active=False)
    return templates.TemplateResponse(
        request,
        "vigilantes.html",
        _ctx(vigilantes=vigilantes, flash=None, show_form=False),
    )


@router.post("/vigilantes")
def create_vigilante_form(
    nome: str = Form(...),
    email: str = Form(""),
    telefone: str = Form(""),
    session: Session = Depends(get_db_session),
):
    repo = VigilanteRepository(session)
    try:
        repo.add(
            nome=nome.strip(),
            email=email.strip() or None,
            telefone=telefone.strip() or None,
        )
    except EntityAlreadyExistsError:
        pass  # silencioso: relista; flash poderia ser melhor, futuro
    return RedirectResponse(url="/vigilantes", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/vigilantes/{vigilante_id}/toggle")
def toggle_vigilante(
    vigilante_id: int, session: Session = Depends(get_db_session)
):
    repo = VigilanteRepository(session)
    try:
        v = repo.get_by_id(vigilante_id)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    v.ativo = not v.ativo
    session.flush()
    return RedirectResponse(url="/vigilantes", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/vigilantes/{vigilante_id}/delete")
def delete_vigilante_form(
    vigilante_id: int, session: Session = Depends(get_db_session)
):
    repo = VigilanteRepository(session)
    try:
        repo.remove(vigilante_id)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return RedirectResponse(url="/vigilantes", status_code=status.HTTP_303_SEE_OTHER)
