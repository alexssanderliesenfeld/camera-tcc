"""Testes para src/capture/rtsp_client.py.

Não acessam câmera real -- usam apenas a fonte inválida para validar o
comportamento de erro/reconexão. Para teste com câmera real, ver:
    python scripts/test_camera.py --url ...
"""

from __future__ import annotations

import time

from src.capture import RTSPClient
from src.core.config import CaptureSettings


def _fast_settings(**overrides) -> CaptureSettings:
    """Settings com timeouts curtos para o teste não demorar."""
    base = dict(
        open_timeout=0.5,
        reconnect_initial_delay=0.1,
        reconnect_max_delay=0.2,
        reconnect_max_attempts=2,
        read_failure_threshold=3,
    )
    base.update(overrides)
    return CaptureSettings(**base)


def test_invalid_url_triggers_error_and_gives_up():
    client = RTSPClient(
        source="rtsp://nao-existe.invalido:554/x",
        label="test-invalid",
        settings=_fast_settings(),
    )
    client.start()
    try:
        # Espera até dar a desistência (reconnect_max_attempts esgotado).
        # Margem generosa: open_timeout + 2 backoffs * (delay máximo) + folga.
        deadline = time.monotonic() + 5.0
        while client._thread is not None and client._thread.is_alive():
            if time.monotonic() > deadline:
                break
            time.sleep(0.1)

        m = client.metrics()
        assert m["frames_read"] == 0
        assert m["last_error"] is not None
        assert m["reconnects"] >= 1
        assert m["is_connected"] is False
    finally:
        client.stop(timeout=2.0)


def test_wait_first_frame_returns_none_on_timeout():
    client = RTSPClient(
        source="rtsp://nao-existe.invalido:554/x",
        label="test-timeout",
        settings=_fast_settings(),
    )
    client.start()
    try:
        # Não vai chegar frame: precisa retornar None antes de bloquear pra sempre.
        result = client.wait_first_frame(timeout=1.0)
        assert result is None
    finally:
        client.stop(timeout=2.0)


def test_disconnect_callback_fires_on_failure():
    events = []

    def on_disconnect(_client):
        events.append("disconnect")

    client = RTSPClient(
        source="rtsp://nao-existe.invalido:554/x",
        label="test-callback",
        settings=_fast_settings(reconnect_max_attempts=1),
        on_disconnect=on_disconnect,
    )
    client.start()
    try:
        deadline = time.monotonic() + 4.0
        while client._thread is not None and client._thread.is_alive():
            if time.monotonic() > deadline:
                break
            time.sleep(0.1)
        assert len(events) >= 1
    finally:
        client.stop(timeout=2.0)


def test_double_start_is_idempotent():
    client = RTSPClient(
        source="rtsp://nao-existe.invalido:554/x",
        label="test-double-start",
        settings=_fast_settings(reconnect_max_attempts=1),
    )
    client.start()
    thread1 = client._thread
    client.start()
    thread2 = client._thread
    try:
        assert thread1 is thread2  # não criou thread nova
    finally:
        client.stop(timeout=2.0)


def test_stop_without_start_is_safe():
    client = RTSPClient(
        source=0,
        label="test-no-start",
        settings=_fast_settings(),
    )
    # Não deve levantar.
    client.stop()
