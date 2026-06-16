"""TypeDecorator SQLAlchemy que criptografa/decripta campos de texto automaticamente."""

from __future__ import annotations

from sqlalchemy import Text
from sqlalchemy.types import TypeDecorator

from src.security.crypto import get_encryptor


class EncryptedText(TypeDecorator):
    """Texto criptografado com AES-256-GCM. Transparente para quem usa o ORM.

    No banco fica: base64(nonce || ciphertext).
    Na aplicação chega: string plaintext normal.
    """

    impl = Text
    cache_ok = True

    def process_bind_param(self, value, dialect):
        """Python -> banco: criptografa antes de salvar."""
        if value is None:
            return None
        return get_encryptor().encrypt(value)

    def process_result_value(self, value, dialect):
        """Banco -> Python: decripta ao carregar."""
        if value is None:
            return None
        return get_encryptor().decrypt(value)
