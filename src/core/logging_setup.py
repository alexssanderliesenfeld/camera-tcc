"""Setup centralizado de logging para o projeto.

Por que `logging_setup.py` (e não `logging.py`)? Para evitar shadowing do
módulo `logging` da stdlib, que causaria importações circulares.
"""

from __future__ import annotations

import logging
import sys


_DEFAULT_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DEFAULT_DATEFMT = "%H:%M:%S"


def setup_logging(level: str | int = "INFO", *, fmt: str | None = None) -> None:
    """Configura o root logger uma vez. Idempotente."""
    root = logging.getLogger()
    if root.handlers:  # já configurado em outro lugar -- não duplica
        return
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(logging.Formatter(fmt or _DEFAULT_FORMAT, _DEFAULT_DATEFMT))
    root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
