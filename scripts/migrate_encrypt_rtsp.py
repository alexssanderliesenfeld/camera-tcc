#!/usr/bin/env python3
"""Migra URLs RTSP de texto-plano para AES-256-GCM no banco existente.

Execute UMA VEZ após adicionar DB_ENCRYPTION_KEY ao .env, antes de
subir a aplicação com o novo código (que espera URLs criptografadas).

O script usa SQL puro para ler as URLs atuais (ignorando o TypeDecorator)
e escreve de volta os tokens criptografados. Já criptografadas são puladas.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import text  # noqa: E402

from src.core.config import load_settings  # noqa: E402
from src.core.logging_setup import setup_logging  # noqa: E402
from src.database.session import get_engine, init_db  # noqa: E402
from src.security.crypto import get_encryptor  # noqa: E402


def _looks_encrypted(value: str) -> bool:
    """Heurística: token criptografado é base64 válido com >= 13 bytes decodificados."""
    try:
        data = base64.b64decode(value, validate=True)
        return len(data) > 12  # nonce(12) + pelo menos 1 byte de ciphertext
    except Exception:
        return False


def main() -> int:
    setup_logging("INFO")
    load_settings()  # carrega .env (onde está DB_ENCRYPTION_KEY)
    init_db()
    encryptor = get_encryptor()

    engine = get_engine()
    with engine.begin() as conn:
        rows = conn.execute(
            text("SELECT id, nome, rtsp_url FROM cameras")
        ).fetchall()

        if not rows:
            print("[info] nenhuma câmera cadastrada -- nada a migrar.")
            return 0

        migradas = 0
        for cam_id, nome, url in rows:
            if _looks_encrypted(url):
                print(f"  [pular] {nome!r} -- URL já está criptografada")
                continue
            encrypted = encryptor.encrypt(url)
            conn.execute(
                text("UPDATE cameras SET rtsp_url = :url WHERE id = :id"),
                {"url": encrypted, "id": cam_id},
            )
            print(f"  [ok]    {nome!r} -- URL criptografada")
            migradas += 1

    print(f"\n[concluído] {migradas} câmera(s) migrada(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
