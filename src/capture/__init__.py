"""Camada de captura de vídeo (RTSP / webcam).

Este módulo precisa ser importado ANTES de qualquer outro código que crie
um `cv2.VideoCapture`, porque define `OPENCV_FFMPEG_CAPTURE_OPTIONS` --
uma variável de ambiente que o backend FFMPEG do OpenCV lê para usar
TCP no RTSP (mais confiável em LAN com NAT/firewall) e respeitar timeout
de socket (evita travas indefinidas quando a câmera fica inacessível).
"""

from __future__ import annotations

import os

# Defaults conservadores. Quem quiser sobrescrever pode definir a variável
# antes de importar este módulo.
#
# `stimeout` -- nome antigo (FFMPEG <= 5)
# `timeout`  -- nome novo (FFMPEG >= 5) para o demuxer RTSP
# Setamos os dois para máxima compatibilidade. Valor em microssegundos (5s).
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|timeout;5000000",
)
# Limita por quanto tempo o callback de interrupt do OpenCV deixa o read
# bloquear antes de cancelar. Por padrão é 30s -- alto demais pra detectar
# queda rápida da câmera. Reduzimos para 5s.
os.environ.setdefault("OPENCV_FFMPEG_READ_TIMEOUT_MS", "5000")

from .exceptions import CaptureError, CaptureOpenTimeout  # noqa: E402
from .frame_buffer import Frame, FrameBuffer  # noqa: E402
from .rtsp_client import RTSPClient  # noqa: E402

__all__ = [
    "CaptureError",
    "CaptureOpenTimeout",
    "Frame",
    "FrameBuffer",
    "RTSPClient",
]
