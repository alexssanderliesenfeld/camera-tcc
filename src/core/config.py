"""Carregamento centralizado de configuração via .env + dataclasses.

Usado por todos os módulos do projeto. Carrega o `.env` da raiz uma única
vez (idempotente). Valores podem ser sobrescritos por variáveis de ambiente.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
FACES_DIR = DATA_DIR / "faces"


_env_loaded = False


def load_env(env_file: Path | None = None, *, force: bool = False) -> None:
    """Carrega o `.env` da raiz do projeto. Idempotente."""
    global _env_loaded
    if _env_loaded and not force:
        return
    target = env_file or (PROJECT_ROOT / ".env")
    if target.exists():
        load_dotenv(target, override=force)
    _env_loaded = True


def _get_str(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _get_int(key: str, default: int) -> int:
    raw = _get_str(key)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    raw = _get_str(key)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class CaptureSettings:
    """Parâmetros que regem a abertura e leitura de uma fonte de vídeo."""

    open_timeout: float = 10.0
    width: int = 1280
    height: int = 720
    rtsp_transport: str = "tcp"
    rtsp_socket_timeout_us: int = 5_000_000
    reconnect_initial_delay: float = 1.0
    reconnect_max_delay: float = 30.0
    reconnect_max_attempts: int = -1  # -1 = infinito
    read_failure_threshold: int = 5
    # Timeout do OpenCV/FFMPEG para abrir a fonte e para cada leitura.
    # Limita por quanto tempo cap.read() pode bloquear quando a câmera some.
    open_timeout_ms: int = 5000
    read_timeout_ms: int = 5000
    # Se uma chamada de read() demorar mais que isso e falhar, consideramos
    # como queda imediata (sem esperar threshold). Em ms.
    slow_read_threshold_ms: int = 1000


@dataclass(frozen=True)
class RecognitionSettings:
    """Parâmetros do pipeline de reconhecimento (usado a partir do Módulo 2)."""

    threshold: float = 0.6
    frame_skip: int = 2
    downscale: float = 0.5


@dataclass(frozen=True)
class Settings:
    """Snapshot de toda a configuração relevante do projeto."""

    camera_index: int = 0
    camera_url: Optional[str] = None
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    recognition: RecognitionSettings = field(default_factory=RecognitionSettings)
    database_url: str = "sqlite:///./data/camera_tcc.db"


def load_settings(env_file: Path | None = None) -> Settings:
    """Carrega o `.env` (se ainda não foi) e materializa Settings."""
    load_env(env_file)
    url = _get_str("CAMERA_URL") or None
    return Settings(
        camera_index=_get_int("CAMERA_INDEX", 0),
        camera_url=url,
        capture=CaptureSettings(
            open_timeout=_get_float("CAPTURE_OPEN_TIMEOUT", 10.0),
            width=_get_int("CAPTURE_WIDTH", 1280),
            height=_get_int("CAPTURE_HEIGHT", 720),
        ),
        recognition=RecognitionSettings(
            threshold=_get_float("RECOGNITION_THRESHOLD", 0.6),
            frame_skip=_get_int("RECOGNITION_FRAME_SKIP", 2),
            downscale=_get_float("RECOGNITION_DOWNSCALE", 0.5),
        ),
        database_url=_get_str("DATABASE_URL", "sqlite:///./data/camera_tcc.db"),
    )
