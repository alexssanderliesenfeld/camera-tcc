"""Schemas Pydantic 2.x -- contratos de entrada/saída da API REST.

Convenção: cada entidade tem três schemas:
- `XCreate`  -- payload de POST (sem id, sem timestamps)
- `XUpdate`  -- payload de PATCH (todos os campos opcionais)
- `XRead`    -- resposta de GET (com id, timestamps, etc.)

Não expomos o `embedding` nas respostas (BLOB de 1024 bytes não é útil
para o cliente; quem precisa dele é o pipeline interno).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# Tipo aceito em queries de filtro por status de evento
EventoStatus = Literal["reconhecido", "desconhecido"]


# ---------------------------- Pessoa ----------------------------


class PessoaCreate(BaseModel):
    """POST /api/pessoas -- cria uma nova pessoa.

    O embedding NAO vem por aqui -- o cadastro com embedding usa o script
    `enroll_face.py` (que tem detecção facial). Esta rota é para edições
    manuais via UI no Módulo 6 (ex.: corrigir nome).
    """

    nome: Annotated[str, Field(min_length=1, max_length=120)]
    ativo: bool = True

    @field_validator("nome")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class PessoaUpdate(BaseModel):
    nome: Optional[Annotated[str, Field(min_length=1, max_length=120)]] = None
    ativo: Optional[bool] = None


class PessoaRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)  # permite .model_validate(orm_obj)

    id: int
    nome: str
    ativo: bool
    data_cadastro: datetime


# ---------------------------- Camera ----------------------------


class CameraCreate(BaseModel):
    nome: Annotated[str, Field(min_length=1, max_length=120)]
    rtsp_url: Annotated[str, Field(min_length=1)]
    ip: Optional[Annotated[str, Field(max_length=45)]] = None
    local_instalacao: Optional[Annotated[str, Field(max_length=200)]] = None
    status: Annotated[str, Field(max_length=20)] = "ativa"


class CameraUpdate(BaseModel):
    nome: Optional[Annotated[str, Field(min_length=1, max_length=120)]] = None
    rtsp_url: Optional[Annotated[str, Field(min_length=1)]] = None
    ip: Optional[Annotated[str, Field(max_length=45)]] = None
    local_instalacao: Optional[Annotated[str, Field(max_length=200)]] = None
    status: Optional[Annotated[str, Field(max_length=20)]] = None


class CameraRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    nome: str
    rtsp_url: str  # mascarado pela rota quando show_secrets=False
    ip: Optional[str] = None
    local_instalacao: Optional[str] = None
    status: str
    criado_em: datetime


# ---------------------------- Evento ----------------------------


class EventoRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    data_hora: datetime
    status: str
    pessoa_id: Optional[int] = None
    pessoa_nome: Optional[str] = None
    camera_id: Optional[int] = None
    camera_nome: Optional[str] = None
    confidence: Optional[float] = None
    snapshot_path: Optional[str] = None


# ---------------------------- Vigilante ----------------------------


class VigilanteCreate(BaseModel):
    nome: Annotated[str, Field(min_length=1, max_length=120)]
    email: Optional[Annotated[str, Field(max_length=254)]] = None
    telefone: Optional[Annotated[str, Field(max_length=30)]] = None
    ativo: bool = True

    @field_validator("nome")
    @classmethod
    def _strip_nome(cls, v: str) -> str:
        return v.strip()


class VigilanteUpdate(BaseModel):
    nome: Optional[Annotated[str, Field(min_length=1, max_length=120)]] = None
    email: Optional[Annotated[str, Field(max_length=254)]] = None
    telefone: Optional[Annotated[str, Field(max_length=30)]] = None
    ativo: Optional[bool] = None


class VigilanteRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    nome: str
    email: Optional[str] = None
    telefone: Optional[str] = None
    ativo: bool
    criado_em: datetime


# ---------------------------- Stats ----------------------------


class StatsRead(BaseModel):
    """GET /api/stats -- métricas agregadas para dashboard."""

    total_pessoas: int
    pessoas_ativas: int
    total_cameras: int
    cameras_ativas: int
    total_eventos: int
    eventos_24h: int
    eventos_reconhecidos_24h: int
    eventos_desconhecidos_24h: int
    ultimo_evento: Optional[datetime] = None


# ---------------------------- Health ----------------------------


class HealthRead(BaseModel):
    status: Literal["ok"] = "ok"
    timestamp: datetime
    database: Literal["ok", "error"]
    pessoas_carregadas: int


# ---------------------------- Erros ----------------------------


class ErrorResponse(BaseModel):
    """Formato consistente de erro para 4xx/5xx."""

    detail: str
