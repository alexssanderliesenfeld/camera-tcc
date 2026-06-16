"""FastAPI application factory para o Camera_TCC.

`create_app()` é chamado:
- pelo `scripts/run_api.py` para iniciar o servidor
- pelos testes de integração (que injetam um banco em memória)

Padrão factory permite testar com `:memory:` sem afetar o banco real.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.core.logging_setup import setup_logging
from src.database import init_db
from src.web import STATIC_DIR

from .routes import all_routers

log = logging.getLogger(__name__)


def create_app(
    *,
    title: str = "Camera_TCC API",
    version: str = "0.5.0",
    cors_origins: list[str] | None = None,
    init_database: bool = True,
) -> FastAPI:
    """Cria e configura a aplicação FastAPI.

    Args:
        title: nome exibido no Swagger.
        version: versão da API (usaremos 0.X.0 enquanto em desenvolvimento).
        cors_origins: origens permitidas. Default permissivo para dev local.
        init_database: se True, cria as tabelas no startup. Desligar nos
            testes que já populam o banco antes da app ser criada.
    """
    setup_logging("INFO")
    app = FastAPI(
        title=title,
        version=version,
        description=(
            "API REST do sistema de vigilância com reconhecimento facial -- "
            "TCC do Alexssander Liesenfeld (UTFPR Medianeira)."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],  # Fase 3 vai restringir
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if init_database:
        init_db()

    # Static files (CSS extras, etc.) -- montado ANTES dos routers HTML para que
    # `/static/...` tenha prioridade sobre qualquer rota dinâmica.
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    for router in all_routers:
        app.include_router(router)

    # Liberação de RTSPClients abertos pelo /api/stream ao desligar o servidor.
    @app.on_event("shutdown")
    def _shutdown_streams():
        try:
            from .routes.stream import shutdown_streams
            shutdown_streams()
        except Exception:  # noqa: BLE001
            log.exception("falha ao encerrar streams")

    log.info("aplicação FastAPI '%s' v%s pronta -- %d router(s) carregado(s)",
             title, version, len(all_routers))
    return app


# Instância "default" -- usada pelo `uvicorn src.api.app:app` direto.
# Útil para deploy. Em testes a gente importa create_app() e cria um app novo.
app = create_app()
