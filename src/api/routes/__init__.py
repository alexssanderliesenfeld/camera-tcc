"""Routers FastAPI agrupados em um único objeto para facilitar o include."""

from __future__ import annotations

from fastapi import APIRouter

from . import cameras, eventos, health, pessoas, stats, stream, vigilantes, web

# Lista ordenada -- assim o Swagger UI agrupa numa ordem que faz sentido para a banca.
all_routers: list[APIRouter] = [
    health.router,
    stats.router,
    pessoas.router,
    cameras.router,
    eventos.router,
    vigilantes.router,
    stream.router,
    web.router,  # rotas HTML (include_in_schema=False, não polui Swagger)
]

__all__ = ["all_routers"]
