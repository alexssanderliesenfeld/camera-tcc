"""CRUD de pessoas -- apenas operações que NAO exigem captura facial.

Cadastro com embedding continua sendo feito via `scripts/enroll_face.py`
(que usa câmera/foto para detectar o rosto). Esta API permite editar/
desativar/listar/remover pessoas.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session
from src.api.schemas import PessoaRead, PessoaUpdate
from src.database import EntityNotFoundError, PessoaRepository

router = APIRouter(prefix="/api/pessoas", tags=["pessoas"])


@router.get("", response_model=list[PessoaRead])
def list_pessoas(
    only_active: bool = True,
    session: Session = Depends(get_db_session),
) -> list[PessoaRead]:
    """Lista pessoas. Por padrão só as ativas."""
    repo = PessoaRepository(session)
    return [PessoaRead.model_validate(p) for p in repo.list_all(only_active=only_active)]


@router.get("/{pessoa_id}", response_model=PessoaRead)
def get_pessoa(
    pessoa_id: int, session: Session = Depends(get_db_session)
) -> PessoaRead:
    repo = PessoaRepository(session)
    try:
        return PessoaRead.model_validate(repo.get_by_id(pessoa_id))
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.patch("/{pessoa_id}", response_model=PessoaRead)
def update_pessoa(
    pessoa_id: int,
    payload: PessoaUpdate,
    session: Session = Depends(get_db_session),
) -> PessoaRead:
    repo = PessoaRepository(session)
    try:
        pessoa = repo.get_by_id(pessoa_id)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    if payload.nome is not None:
        pessoa.nome = payload.nome.strip()
    if payload.ativo is not None:
        pessoa.ativo = payload.ativo
    session.flush()
    return PessoaRead.model_validate(pessoa)


@router.delete("/{pessoa_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_pessoa(
    pessoa_id: int, session: Session = Depends(get_db_session)
) -> None:
    repo = PessoaRepository(session)
    try:
        pessoa = repo.get_by_id(pessoa_id)
        repo.remove(pessoa.nome)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
