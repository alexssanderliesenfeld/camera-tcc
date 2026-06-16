"""Exceções específicas da camada de banco de dados."""


class DatabaseError(RuntimeError):
    """Erro genérico da camada de persistência."""


class EntityNotFoundError(DatabaseError):
    """Registro solicitado não existe."""


class EntityAlreadyExistsError(DatabaseError):
    """Tentativa de inserir registro duplicado (violação de unique)."""
