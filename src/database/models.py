"""Modelos SQLAlchemy 2.x para o Camera_TCC (TCC S3.5.3).

Schema:

    pessoas
    +-- id            INTEGER  PK
    +-- nome          TEXT     UNIQUE NOT NULL
    +-- embedding     BLOB     NOT NULL  (numpy float64 (128,) serializado)
    +-- data_cadastro DATETIME NOT NULL DEFAULT now()
    +-- ativo         BOOLEAN  NOT NULL DEFAULT 1

    cameras
    +-- id                INTEGER  PK
    +-- nome              TEXT     UNIQUE NOT NULL
    +-- ip                TEXT     NULLABLE
    +-- rtsp_url          TEXT     NOT NULL  (AES-256-GCM -- criptografado no banco)
    +-- local_instalacao  TEXT     NULLABLE
    +-- status            TEXT     NOT NULL DEFAULT 'ativa'
    +-- criado_em         DATETIME NOT NULL DEFAULT now()

    eventos
    +-- id            INTEGER  PK
    +-- pessoa_id     INTEGER  NULLABLE FK -> pessoas.id (null = desconhecido)
    +-- camera_id     INTEGER  NULLABLE FK -> cameras.id (null = câmera ad-hoc)
    +-- data_hora     DATETIME NOT NULL DEFAULT now()
    +-- status        TEXT     NOT NULL  ('reconhecido' | 'desconhecido')
    +-- snapshot_path TEXT     NULLABLE
    +-- confidence    REAL     NULLABLE
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from .encrypted_type import EncryptedText


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarativa para todos os modelos."""


class Pessoa(Base):
    __tablename__ = "pessoas"

    id: Mapped[int] = mapped_column(primary_key=True)
    nome: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    embedding: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    data_cadastro: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    ativo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    eventos: Mapped[list["Evento"]] = relationship(
        back_populates="pessoa", cascade="save-update"
    )

    def __repr__(self) -> str:
        return f"<Pessoa id={self.id} nome={self.nome!r} ativo={self.ativo}>"


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(primary_key=True)
    nome: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    ip: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    rtsp_url: Mapped[str] = mapped_column(EncryptedText, nullable=False)
    local_instalacao: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="ativa")
    criado_em: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    eventos: Mapped[list["Evento"]] = relationship(
        back_populates="camera", cascade="save-update"
    )

    def __repr__(self) -> str:
        return f"<Camera id={self.id} nome={self.nome!r} status={self.status}>"


class Evento(Base):
    __tablename__ = "eventos"

    id: Mapped[int] = mapped_column(primary_key=True)
    pessoa_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("pessoas.id", ondelete="SET NULL"), nullable=True
    )
    camera_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True
    )
    data_hora: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, index=True
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    snapshot_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    pessoa: Mapped[Optional["Pessoa"]] = relationship(back_populates="eventos")
    camera: Mapped[Optional["Camera"]] = relationship(back_populates="eventos")

    def __repr__(self) -> str:
        return (
            f"<Evento id={self.id} pessoa_id={self.pessoa_id} "
            f"camera_id={self.camera_id} status={self.status!r}>"
        )


class Vigilante(Base):
    """Pessoa que recebe notificações quando há evento de 'desconhecido'.

    O envio de notificações em si (e-mail/SMS) será implementado na Fase 3 --
    por ora só persistimos o cadastro.
    """
    __tablename__ = "vigilantes"

    id: Mapped[int] = mapped_column(primary_key=True)
    nome: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    email: Mapped[Optional[str]] = mapped_column(String(254), unique=True, nullable=True)
    telefone: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    ativo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    criado_em: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    def __repr__(self) -> str:
        return f"<Vigilante id={self.id} nome={self.nome!r} ativo={self.ativo}>"


# Índice composto para a consulta mais frequente do Módulo 4: timeline
# de eventos por câmera ordenada por horário.
Index("ix_eventos_camera_data", Evento.camera_id, Evento.data_hora)
