"""Configuração compartilhada do pytest."""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

# Permite `from src.capture import ...` nos testes sem precisar instalar o
# projeto como pacote.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Chave de criptografia fixa para testes (32 bytes = AES-256).
# Deve ser definida antes de qualquer import que acione get_encryptor().
os.environ.setdefault(
    "DB_ENCRYPTION_KEY",
    base64.b64encode(b"camera-tcc-test-key-fixed-32byte").decode(),
)
