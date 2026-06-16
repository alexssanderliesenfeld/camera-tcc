"""Camada de repositórios -- CRUD desacoplado dos modelos ORM.

Cada repositório recebe a Session no construtor (injeção de dependência)
e expõe operações de alto nível. Quem chama é responsável pelo commit
(ou usa `session_scope()`).

Esse desacoplamento permite que código de aplicação (ex.: `enroll_face.py`,
worker do Módulo 4, API do Módulo 5) trabalhe em termos de "Pessoa",
"Camera", "Evento" sem conhecer SQL nem detalhes do SQLAlchemy.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .exceptions import EntityAlreadyExistsError, EntityNotFoundError
from .models import Camera, Evento, Pessoa, Vigilante
from .serialization import bytes_to_embedding, embedding_to_bytes


# -------------------------- Pessoa --------------------------


class PessoaRepository:
    """CRUD de pessoas + serialização transparente do embedding."""

    def __init__(self, session: Session):
        self.session = session

    def add(self, nome: str, embedding: np.ndarray, *, ativo: bool = True) -> Pessoa:
        """Insere nova pessoa. Lança EntityAlreadyExistsError em duplicata."""
        pessoa = Pessoa(
            nome=nome,
            embedding=embedding_to_bytes(embedding),
            ativo=ativo,
        )
        self.session.add(pessoa)
        try:
            self.session.flush()  # detecta UNIQUE violation já aqui
        except IntegrityError as e:
            self.session.rollback()
            raise EntityAlreadyExistsError(f"pessoa '{nome}' já existe") from e
        return pessoa

    def update_embedding(self, nome: str, embedding: np.ndarray) -> Pessoa:
        pessoa = self.get_by_name(nome)
        pessoa.embedding = embedding_to_bytes(embedding)
        self.session.flush()
        return pessoa

    def upsert(self, nome: str, embedding: np.ndarray) -> Pessoa:
        """Insere se não existir, atualiza embedding se existir."""
        existing = self.find_by_name(nome)
        if existing is None:
            return self.add(nome, embedding)
        existing.embedding = embedding_to_bytes(embedding)
        existing.ativo = True
        self.session.flush()
        return existing

    def remove(self, nome: str) -> None:
        pessoa = self.get_by_name(nome)
        self.session.delete(pessoa)
        self.session.flush()

    def find_by_name(self, nome: str) -> Optional[Pessoa]:
        stmt = select(Pessoa).where(Pessoa.nome == nome)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_by_name(self, nome: str) -> Pessoa:
        pessoa = self.find_by_name(nome)
        if pessoa is None:
            raise EntityNotFoundError(f"pessoa '{nome}' não encontrada")
        return pessoa

    def get_by_id(self, pessoa_id: int) -> Pessoa:
        pessoa = self.session.get(Pessoa, pessoa_id)
        if pessoa is None:
            raise EntityNotFoundError(f"pessoa id={pessoa_id} não encontrada")
        return pessoa

    def list_all(self, *, only_active: bool = True) -> list[Pessoa]:
        stmt = select(Pessoa).order_by(Pessoa.nome)
        if only_active:
            stmt = stmt.where(Pessoa.ativo == True)  # noqa: E712
        return list(self.session.execute(stmt).scalars())

    def count(self, *, only_active: bool = True) -> int:
        return len(self.list_all(only_active=only_active))

    # Snapshot para o pipeline de reconhecimento -- formato (matrix, names).
    def snapshot_embeddings(self) -> tuple[np.ndarray, list[str]]:
        """Retorna (matriz NxD, lista de nomes) das pessoas ativas."""
        pessoas = self.list_all(only_active=True)
        if not pessoas:
            return np.empty((0, 128), dtype=np.float64), []
        embeddings = np.stack([bytes_to_embedding(p.embedding) for p in pessoas])
        names = [p.nome for p in pessoas]
        return embeddings, names


# -------------------------- Camera --------------------------


class CameraRepository:
    """CRUD de câmeras."""

    def __init__(self, session: Session):
        self.session = session

    def add(
        self,
        nome: str,
        rtsp_url: str,
        *,
        ip: Optional[str] = None,
        local_instalacao: Optional[str] = None,
        status: str = "ativa",
    ) -> Camera:
        camera = Camera(
            nome=nome,
            rtsp_url=rtsp_url,
            ip=ip,
            local_instalacao=local_instalacao,
            status=status,
        )
        self.session.add(camera)
        try:
            self.session.flush()
        except IntegrityError as e:
            self.session.rollback()
            raise EntityAlreadyExistsError(f"câmera '{nome}' já existe") from e
        return camera

    def find_by_name(self, nome: str) -> Optional[Camera]:
        stmt = select(Camera).where(Camera.nome == nome)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_by_name(self, nome: str) -> Camera:
        camera = self.find_by_name(nome)
        if camera is None:
            raise EntityNotFoundError(f"câmera '{nome}' não encontrada")
        return camera

    def get_by_id(self, camera_id: int) -> Camera:
        camera = self.session.get(Camera, camera_id)
        if camera is None:
            raise EntityNotFoundError(f"câmera id={camera_id} não encontrada")
        return camera

    def remove(self, nome: str) -> None:
        camera = self.get_by_name(nome)
        self.session.delete(camera)
        self.session.flush()

    def list_all(self, *, only_active: bool = True) -> list[Camera]:
        stmt = select(Camera).order_by(Camera.nome)
        if only_active:
            stmt = stmt.where(Camera.status == "ativa")
        return list(self.session.execute(stmt).scalars())


# -------------------------- Evento --------------------------


class EventoRepository:
    """CRUD + consultas de eventos. Usado pelo worker do Módulo 4."""

    def __init__(self, session: Session):
        self.session = session

    def record(
        self,
        *,
        status: str,
        pessoa_id: Optional[int] = None,
        camera_id: Optional[int] = None,
        snapshot_path: Optional[str] = None,
        confidence: Optional[float] = None,
        data_hora: Optional[datetime] = None,
    ) -> Evento:
        """Grava um novo evento (reconhecido ou desconhecido)."""
        if status not in {"reconhecido", "desconhecido"}:
            raise ValueError(f"status inválido: {status!r}")
        evento = Evento(
            pessoa_id=pessoa_id,
            camera_id=camera_id,
            status=status,
            snapshot_path=snapshot_path,
            confidence=confidence,
        )
        if data_hora is not None:
            evento.data_hora = data_hora
        self.session.add(evento)
        self.session.flush()
        return evento

    def list_recent(
        self,
        *,
        limit: int = 100,
        camera_id: Optional[int] = None,
        pessoa_id: Optional[int] = None,
        status: Optional[str] = None,
    ) -> list[Evento]:
        stmt = select(Evento).order_by(Evento.data_hora.desc()).limit(limit)
        if camera_id is not None:
            stmt = stmt.where(Evento.camera_id == camera_id)
        if pessoa_id is not None:
            stmt = stmt.where(Evento.pessoa_id == pessoa_id)
        if status is not None:
            stmt = stmt.where(Evento.status == status)
        return list(self.session.execute(stmt).scalars())

    def count(self) -> int:
        from sqlalchemy import func
        return self.session.execute(select(func.count(Evento.id))).scalar_one()


# -------------------------- Vigilante --------------------------


class VigilanteRepository:
    """CRUD de vigilantes (destinatários de notificação na Fase 3)."""

    def __init__(self, session: Session):
        self.session = session

    def add(
        self,
        nome: str,
        *,
        email: Optional[str] = None,
        telefone: Optional[str] = None,
        ativo: bool = True,
    ) -> Vigilante:
        v = Vigilante(nome=nome, email=email, telefone=telefone, ativo=ativo)
        self.session.add(v)
        try:
            self.session.flush()
        except IntegrityError as e:
            self.session.rollback()
            raise EntityAlreadyExistsError(
                f"vigilante com email {email!r} já existe"
            ) from e
        return v

    def get_by_id(self, vigilante_id: int) -> Vigilante:
        v = self.session.get(Vigilante, vigilante_id)
        if v is None:
            raise EntityNotFoundError(f"vigilante id={vigilante_id} não encontrado")
        return v

    def remove(self, vigilante_id: int) -> None:
        v = self.get_by_id(vigilante_id)
        self.session.delete(v)
        self.session.flush()

    def list_all(self, *, only_active: bool = False) -> list[Vigilante]:
        stmt = select(Vigilante).order_by(Vigilante.nome)
        if only_active:
            stmt = stmt.where(Vigilante.ativo == True)  # noqa: E712
        return list(self.session.execute(stmt).scalars())
