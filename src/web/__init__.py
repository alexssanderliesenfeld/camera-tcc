"""Camada Web (server-side rendered) -- Módulo 6.

Templates Jinja2 + HTMX + TailwindCSS via CDN. Sem build step.
Servida pelos endpoints em `src/api/routes/web.py`.
"""

from __future__ import annotations

from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"

__all__ = ["WEB_DIR", "TEMPLATES_DIR", "STATIC_DIR"]
