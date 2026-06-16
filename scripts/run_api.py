#!/usr/bin/env python3
"""
run_api.py -- Sobe o servidor FastAPI/uvicorn da API REST (Módulo 5).

Uso:
    # Default: 0.0.0.0:8000, sem reload (production-like)
    python scripts/run_api.py

    # Bind apenas localhost (mais seguro em dev compartilhado)
    python scripts/run_api.py --host 127.0.0.1

    # Modo desenvolvimento com auto-reload (recomendado enquanto codamos UI)
    python scripts/run_api.py --reload

    # Trocar porta
    python scripts/run_api.py --port 9000

Após subir, acesse:
    http://<HOST>:<PORT>/         -> metadados básicos
    http://<HOST>:<PORT>/docs     -> Swagger UI interativo
    http://<HOST>:<PORT>/redoc    -> documentação ReDoc
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sobe o servidor da API REST do Camera_TCC.")
    p.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    p.add_argument("--port", type=int, default=8000, help="Porta (default: 8000).")
    p.add_argument(
        "--reload",
        action="store_true",
        help="Auto-reload em alterações de código (dev only).",
    )
    p.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error", "critical"],
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    print(f"[info] iniciando API em http://{args.host}:{args.port}")
    print(f"[info] Swagger UI: http://{args.host}:{args.port}/docs")
    uvicorn.run(
        "src.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
