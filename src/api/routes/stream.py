"""Stream MJPEG ao vivo da câmera, consumível por uma tag <img>.

Como funciona:

- O navegador faz `GET /api/stream/{camera_id}` e recebe `multipart/x-mixed-replace`
- A cada novo frame, o servidor emite uma "parte" boundary com JPEG
- O `<img>` mostra a última parte recebida -- efeito de vídeo

Para evitar abrir uma RTSPClient nova para cada cliente HTTP, mantemos um
pool de RTSPClients ativos por camera_id, reaproveitando entre requests.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Iterator

import cv2
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session
from src.capture import RTSPClient
from src.core.config import CaptureSettings
from src.database import CameraRepository, EntityNotFoundError

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/stream", tags=["stream"])


# Pool de clients ativos. {camera_id: RTSPClient}
_clients: dict[int, RTSPClient] = {}
_pool_lock = threading.Lock()


def _get_or_start_client(camera_id: int, rtsp_url: str) -> RTSPClient:
    """Reutiliza um RTSPClient já rodando ou cria um novo."""
    with _pool_lock:
        client = _clients.get(camera_id)
        if client is None or not client.is_connected:
            log.info("criando novo RTSPClient para camera_id=%d", camera_id)
            client = RTSPClient(
                source=rtsp_url,
                label=f"stream-cam-{camera_id}",
                settings=CaptureSettings(),
            )
            client.start()
            _clients[camera_id] = client
    return client


def _mjpeg_generator(client: RTSPClient) -> Iterator[bytes]:
    """Gera o multipart MJPEG enquanto a conexão HTTP está aberta."""
    boundary = b"--frame"
    last_seq = 0
    # Espera o primeiro frame antes de começar (até 5s).
    first = client.wait_first_frame(timeout=5.0)
    if first is None:
        return  # conexão é fechada graciosamente
    last_seq = first.sequence

    try:
        # Inicial: manda o primeiro frame para a tag <img> mostrar algo logo.
        yield from _yield_frame(boundary, first.image)
        while True:
            frame = client.frames.get_after(last_seq, timeout=2.0)
            if frame is None:
                continue
            last_seq = frame.sequence
            yield from _yield_frame(boundary, frame.image)
    except (GeneratorExit, BrokenPipeError, ConnectionResetError):
        # Cliente HTTP desconectou -- sai limpo, mas mantém o RTSPClient
        # vivo para o próximo cliente.
        log.debug("cliente HTTP desconectou do stream")
        return


def _yield_frame(boundary: bytes, image) -> Iterator[bytes]:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return
    jpeg = buf.tobytes()
    yield boundary + b"\r\n"
    yield b"Content-Type: image/jpeg\r\n"
    yield f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
    yield jpeg
    yield b"\r\n"


@router.get("/{camera_id}")
def stream_camera(
    camera_id: int, session: Session = Depends(get_db_session)
):
    """Endpoint MJPEG. Use em `<img src="/api/stream/{id}">`."""
    repo = CameraRepository(session)
    try:
        cam = repo.get_by_id(camera_id)
    except EntityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    client = _get_or_start_client(camera_id, cam.rtsp_url)
    return StreamingResponse(
        _mjpeg_generator(client),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def shutdown_streams() -> None:
    """Libera todos os RTSPClients do pool. Chamado no shutdown da app."""
    with _pool_lock:
        for cid, client in list(_clients.items()):
            try:
                client.stop(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
            log.info("stream camera_id=%d encerrado", cid)
        _clients.clear()
