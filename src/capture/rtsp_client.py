"""Cliente robusto de captura RTSP/webcam com reconexão automática.

Diferente do `cv2.VideoCapture` cru, este cliente:

- roda a leitura em uma thread dedicada (consumidor não bloqueia esperando I/O);
- mantém um `FrameBuffer` de slot único (consumidor sempre vê o frame mais novo);
- detecta queda de stream e reconecta com backoff exponencial até `reconnect_max_delay`;
- expõe métricas (FPS, frames lidos, número de reconexões, último erro);
- expõe callbacks opcionais para eventos (conectado, desconectado, primeiro frame).

Exemplo de uso:

    from src.capture import RTSPClient
    from src.core.config import CaptureSettings

    client = RTSPClient(
        source="rtsp://admin:senha@192.168.0.125:554/cam/realmonitor?channel=1&subtype=0",
        label="cam-entrada",
        settings=CaptureSettings(),
    )
    client.start()
    try:
        first = client.wait_first_frame(timeout=10.0)
        if first is None:
            raise RuntimeError("não chegou primeiro frame")
        last_seq = first.sequence
        while True:
            frame = client.frames.get_after(last_seq, timeout=5.0)
            if frame is None:
                continue
            last_seq = frame.sequence
            # ... processa frame.image
    finally:
        client.stop()
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import cv2

from src.core.config import CaptureSettings
from src.core.metrics import FpsMeter

from .exceptions import CaptureError, CaptureOpenTimeout
from .frame_buffer import Frame, FrameBuffer

log = logging.getLogger(__name__)


# Tipos para callbacks opcionais
ConnectionCallback = Callable[["RTSPClient"], None]
FrameCallback = Callable[["RTSPClient", Frame], None]


class RTSPClient:
    """Cliente assíncrono de captura com reconexão automática.

    Args:
        source: URL RTSP (str) OU índice da webcam (int).
        label: nome usado em logs e métricas (ex.: ``"cam-entrada"``).
        settings: parâmetros de captura (timeout, backoff etc.).
        on_connect: callback chamado a cada conexão bem-sucedida.
        on_disconnect: callback chamado a cada desconexão.
        on_frame: callback chamado SÍNCRONO a cada frame (cuidado: bloqueia
            a thread de leitura -- use só para coisas baratas como métricas).

    Thread-safety: ``start()``/``stop()``/``metrics()``/``is_connected`` são
    seguros. O ``FrameBuffer`` em ``client.frames`` é thread-safe.
    """

    def __init__(
        self,
        source: str | int,
        *,
        label: str = "camera",
        settings: CaptureSettings | None = None,
        on_connect: ConnectionCallback | None = None,
        on_disconnect: ConnectionCallback | None = None,
        on_frame: FrameCallback | None = None,
    ):
        self.source = source
        self.label = label
        self.settings = settings or CaptureSettings()
        self.frames = FrameBuffer()

        self._on_connect = on_connect
        self._on_disconnect = on_disconnect
        self._on_frame = on_frame

        self._stop_event = threading.Event()
        self._first_frame_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Estado mutável protegido por _state_lock
        self._state_lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._frames_read = 0
        self._reconnect_count = 0
        self._last_error: Optional[str] = None
        self._fps = FpsMeter()

    # ------------------------- ciclo de vida -------------------------

    def start(self) -> None:
        """Inicia a thread de leitura. Idempotente (ignora se já rodando)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._first_frame_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"rtsp-reader-{self.label}",
            daemon=True,
        )
        self._thread.start()
        log.info("[%s] reader thread iniciada (source=%r)", self.label, self.source)

    def stop(self, timeout: float = 5.0) -> None:
        """Sinaliza parada, libera o cap (interrompe leitura pendente) e dá join."""
        if self._thread is None:
            return
        self._stop_event.set()
        # IMPORTANTE: liberar o cap ANTES do join. Se a thread está presa em
        # cap.read() esperando bytes que nunca virão, o release fará o read
        # retornar False imediatamente. Sem isso, o join estoura o timeout.
        self._release_cap()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            log.warning("[%s] reader thread não terminou em %.1fs", self.label, timeout)
        self._thread = None

    def __enter__(self) -> "RTSPClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    # ------------------------- consulta de estado -------------------------

    @property
    def is_connected(self) -> bool:
        with self._state_lock:
            return self._cap is not None and self._cap.isOpened()

    def wait_first_frame(self, timeout: float | None = None) -> Optional[Frame]:
        """Bloqueia até o primeiro frame chegar. Retorna ``None`` no timeout."""
        if not self._first_frame_event.wait(timeout=timeout):
            return None
        return self.frames.latest()

    def metrics(self) -> dict:
        """Snapshot das métricas atuais (uso seguro de qualquer thread)."""
        with self._state_lock:
            return {
                "label": self.label,
                "is_connected": self._cap is not None and self._cap.isOpened(),
                "frames_read": self._frames_read,
                "reconnects": self._reconnect_count,
                "fps": self._fps.fps(),
                "last_error": self._last_error,
                "buffer_sequence": self.frames.sequence,
            }

    # ------------------------- loop principal -------------------------

    def _run(self) -> None:
        delay = self.settings.reconnect_initial_delay
        attempt = 0
        first_run = True

        while not self._stop_event.is_set():
            try:
                self._open_capture()
                # Conectou: reseta backoff e contadores de tentativa.
                delay = self.settings.reconnect_initial_delay
                attempt = 0
                first_run = False
                if self._on_connect:
                    self._safe_callback(self._on_connect)
                self._read_loop()
            except CaptureError as exc:
                self._set_last_error(str(exc))
                if first_run:
                    log.error("[%s] falha inicial: %s", self.label, exc)
                else:
                    log.warning("[%s] queda de conexão: %s", self.label, exc)
                if self._on_disconnect:
                    self._safe_callback(self._on_disconnect)
            finally:
                self._release_cap()
                self.frames.clear()

            if self._stop_event.is_set():
                break

            attempt += 1
            with self._state_lock:
                self._reconnect_count += 1

            max_attempts = self.settings.reconnect_max_attempts
            if max_attempts > 0 and attempt > max_attempts:
                log.error(
                    "[%s] máximo de tentativas (%d) atingido -- desistindo",
                    self.label, max_attempts,
                )
                break

            log.info(
                "[%s] reconectando em %.1fs (tentativa %d)",
                self.label, delay, attempt,
            )
            if self._stop_event.wait(timeout=delay):
                break
            delay = min(delay * 2, self.settings.reconnect_max_delay)

        log.info("[%s] reader thread encerrando", self.label)

    def _open_capture(self) -> None:
        """Abre o cap e espera pelo primeiro frame. Lança CaptureError em falha."""
        if isinstance(self.source, str):
            # Fonte de rede (RTSP/HTTP). Passamos timeouts via parâmetros do
            # construtor -- é a forma moderna do OpenCV >=4.5 e a única que
            # realmente funciona (env var sozinha é ignorada em algumas
            # versões do FFMPEG empacotado no opencv-python wheel).
            cap_open = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", 53)
            cap_read = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", 54)
            params = [
                int(cap_open), int(self.settings.open_timeout_ms),
                int(cap_read), int(self.settings.read_timeout_ms),
            ]
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, params)
        else:
            cap = cv2.VideoCapture(self.source, cv2.CAP_ANY)

        if not cap.isOpened():
            cap.release()
            raise CaptureError(f"não foi possível abrir a fonte {self.source!r}")

        # Para webcam local: tenta aplicar a resolução desejada (RTSP ignora isso).
        if isinstance(self.source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)

        deadline = time.monotonic() + self.settings.open_timeout
        while time.monotonic() < deadline:
            if self._stop_event.is_set():
                cap.release()
                raise CaptureError("parada solicitada antes do primeiro frame")
            ok, frame = cap.read()
            if ok and frame is not None:
                with self._state_lock:
                    self._cap = cap
                self._publish_frame(frame)
                self._first_frame_event.set()
                log.info(
                    "[%s] conectado (resolução=%dx%d, fps_declarado=%.1f)",
                    self.label,
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    cap.get(cv2.CAP_PROP_FPS),
                )
                return
            time.sleep(0.05)

        cap.release()
        raise CaptureOpenTimeout(
            f"sem primeiro frame em {self.settings.open_timeout:.1f}s"
        )

    def _read_loop(self) -> None:
        """Loop quente: lê frames até falhar ou ser interrompido.

        Estratégia de detecção de queda:

        - **Falha rápida** (read retorna False em <slow_read_threshold_ms):
          provavelmente é transitória (pacote perdido, frame corrompido).
          Acumula até `read_failure_threshold` antes de declarar queda.

        - **Falha lenta** (read demorou >= slow_read_threshold_ms e retornou
          False): é forte indício de que o socket parou de receber dados.
          Declara queda imediatamente e dispara reconexão.
        """
        consecutive_failures = 0
        threshold = self.settings.read_failure_threshold
        slow_threshold_s = self.settings.slow_read_threshold_ms / 1000.0

        while not self._stop_event.is_set():
            with self._state_lock:
                cap = self._cap
            if cap is None:
                raise CaptureError("cap foi liberado durante a leitura")

            t0 = time.monotonic()
            ok, frame = cap.read()
            elapsed = time.monotonic() - t0

            if not ok or frame is None:
                if elapsed >= slow_threshold_s:
                    raise CaptureError(
                        f"leitura demorou {elapsed:.1f}s e falhou -- provável queda"
                    )
                consecutive_failures += 1
                if consecutive_failures >= threshold:
                    raise CaptureError(
                        f"stream caiu ({threshold} falhas consecutivas rápidas)"
                    )
                time.sleep(0.05)
                continue

            consecutive_failures = 0
            self._publish_frame(frame)

    def _publish_frame(self, image) -> None:
        """Publica um frame no buffer + atualiza métricas + chama callback."""
        published = self.frames.put(image)
        with self._state_lock:
            self._frames_read += 1
        self._fps.tick()
        if self._on_frame:
            self._safe_callback(self._on_frame, published)

    def _release_cap(self) -> None:
        with self._state_lock:
            cap = self._cap
            self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

    def _set_last_error(self, msg: str) -> None:
        with self._state_lock:
            self._last_error = msg

    def _safe_callback(self, cb, *args) -> None:
        """Callbacks de usuário não devem derrubar a thread de leitura."""
        try:
            cb(self, *args)
        except Exception:  # noqa: BLE001
            log.exception("[%s] callback %r falhou", self.label, cb)
