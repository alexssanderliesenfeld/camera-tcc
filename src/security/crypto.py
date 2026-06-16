"""Criptografia AES-256-GCM para campos sensíveis do banco (TCC S3.6.6 #4).

Uso normal (aplicação):
    Chave carregada automaticamente de DB_ENCRYPTION_KEY no .env.
    get_encryptor() retorna o singleton já inicializado.

Uso em testes:
    reset_encryptor_for_testing(key) substitui o singleton por uma chave fixa.
    reset_encryptor_for_testing(None) limpa o singleton (próxima chamada relê .env).

Gerar uma chave nova:
    python -c "import os, base64; print(base64.b64encode(os.urandom(32)).decode())"
"""

from __future__ import annotations

import base64
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_NONCE_SIZE = 12  # 96 bits -- recomendado para AES-GCM


class FieldEncryptor:
    """AES-256-GCM: encripta/decripta strings. Cada encrypt usa nonce aleatório."""

    def __init__(self, key: bytes):
        if len(key) != 32:
            raise ValueError(
                f"Chave deve ter 32 bytes (AES-256), recebido {len(key)}"
            )
        self._aes = AESGCM(key)

    def encrypt(self, plaintext: str) -> str:
        """Retorna base64(nonce || ciphertext). Nonce é gerado aleatoriamente."""
        nonce = os.urandom(_NONCE_SIZE)
        ct = self._aes.encrypt(nonce, plaintext.encode("utf-8"), None)
        return base64.b64encode(nonce + ct).decode("ascii")

    def decrypt(self, token: str) -> str:
        """Decripta token produzido por encrypt(). Lança exceção se adulterado."""
        data = base64.b64decode(token)
        nonce, ct = data[:_NONCE_SIZE], data[_NONCE_SIZE:]
        return self._aes.decrypt(nonce, ct, None).decode("utf-8")


# ------------------------ singleton ------------------------

_encryptor: FieldEncryptor | None = None


def get_encryptor() -> FieldEncryptor:
    """Retorna o singleton, inicializando-o na primeira chamada via DB_ENCRYPTION_KEY."""
    global _encryptor
    if _encryptor is None:
        _encryptor = FieldEncryptor(_load_key())
    return _encryptor


def reset_encryptor_for_testing(key: bytes | None) -> None:
    """Substitui ou limpa o singleton. Use apenas em testes."""
    global _encryptor
    _encryptor = FieldEncryptor(key) if key is not None else None


# ------------------------ carregamento de chave ------------------------

def _load_key() -> bytes:
    raw = os.environ.get("DB_ENCRYPTION_KEY", "").strip()
    if not raw:
        raise RuntimeError(
            "DB_ENCRYPTION_KEY não definida no ambiente.\n"
            "Gere uma chave com:\n"
            "  python -c \"import os, base64; print(base64.b64encode(os.urandom(32)).decode())\"\n"
            "e adicione ao arquivo .env"
        )
    try:
        key = base64.b64decode(raw)
    except Exception as e:
        raise RuntimeError(f"DB_ENCRYPTION_KEY não é base64 válido: {e}") from e
    if len(key) != 32:
        raise RuntimeError(
            f"DB_ENCRYPTION_KEY inválida: esperado 32 bytes após decode, obtido {len(key)}"
        )
    return key
