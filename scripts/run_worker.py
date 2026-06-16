#!/usr/bin/env python3
"""
run_worker.py -- Daemon de reconhecimento facial autônomo (Módulo 4).

Conecta a uma câmera (do banco ou via --url), processa cada frame pelo
pipeline de reconhecimento e grava eventos no SQLite com throttling.

Uso típico:

    # Câmera cadastrada no banco (via manage_camera.py):
    python scripts/run_worker.py --camera "intelbras-sala"

    # Câmera ad-hoc, sem cadastro (camera_id=None nos eventos):
    python scripts/run_worker.py --url "rtsp://admin:SENHA@192.168.0.125:554/cam/realmonitor?channel=1&subtype=0"

    # Teste limitado:
    python scripts/run_worker.py --camera "intelbras-sala" --duration 60

    # Dry-run (não salva snapshots, só DB):
    python scripts/run_worker.py --camera "intelbras-sala" --no-snapshots

Encerramento limpo: Ctrl+C (SIGINT) ou SIGTERM (kill PID). O worker termina
o ciclo atual, libera a câmera, persiste métricas finais e sai.

Códigos de saída:
    0 = sucesso (parada limpa)
    1 = erro de argumentos
    2 = câmera não conseguiu abrir / sem primeiro frame
    3 = câmera nomeada não existe no banco
    4 = store de pessoas vazio (cadastre alguém antes)
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.capture import RTSPClient  # noqa: E402

from src.core.config import (  # noqa: E402
    SNAPSHOTS_DIR,
    CaptureSettings,
    RecognitionSettings,
    load_settings,
)
from src.core.logging_setup import setup_logging  # noqa: E402
from src.database import (  # noqa: E402
    CameraRepository,
    EntityNotFoundError,
    init_db,
    session_scope,
)
from src.recognition import RecognitionPipeline, load_default_store  # noqa: E402
from src.workers import EventRecorder, RecognitionWorker  # noqa: E402

log = logging.getLogger("run_worker")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Daemon de reconhecimento facial -- Camera_TCC.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--camera",
        type=str,
        default=None,
        help="Nome da câmera no banco (cadastre com manage_camera.py).",
    )
    src.add_argument(
        "--url",
        type=str,
        default=None,
        help="URL RTSP direta (sem registrar a câmera no banco).",
    )

    p.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Encerra após N segundos. Default: roda até SIGINT/SIGTERM.",
    )
    p.add_argument(
        "--no-snapshots",
        action="store_true",
        help="Não salva imagens em data/snapshots/, só registra no banco.",
    )
    p.add_argument(
        "--threshold-known",
        type=float,
        default=30.0,
        help="Throttle de eventos por pessoa conhecida (segundos). Default 30.",
    )
    p.add_argument(
        "--threshold-unknown",
        type=float,
        default=10.0,
        help="Throttle de eventos por desconhecido (segundos). Default 10.",
    )
    p.add_argument("--debug", action="store_true", help="Log detalhado (DEBUG).")
    return p.parse_args()


def resolve_source(args) -> tuple[str, int | None]:
    """Retorna (rtsp_url, camera_id)."""
    if args.camera:
        init_db()
        with session_scope() as session:
            try:
                cam = CameraRepository(session).get_by_name(args.camera)
            except EntityNotFoundError:
                print(f"[erro] câmera '{args.camera}' não está cadastrada no banco")
                print(
                    "       cadastre com: python scripts/manage_camera.py --add "
                    "--name X --url RTSP_URL"
                )
                sys.exit(3)
            return cam.rtsp_url, cam.id
    return args.url, None


def install_signal_handlers(stop_event: threading.Event) -> None:
    """Primeiro Ctrl+C/SIGTERM = parada graceful. Segundo = força exit."""
    import os

    interrupt_count = {"n": 0}

    def _handler(signum, _frame):
        sig_name = signal.Signals(signum).name
        interrupt_count["n"] += 1
        if interrupt_count["n"] == 1:
            log.warning(
                "recebido %s -- encerrando worker (aperte de novo para forçar saída)...",
                sig_name,
            )
            stop_event.set()
        else:
            log.error("recebido %s pela %da vez -- forçando saída imediata!",
                      sig_name, interrupt_count["n"])
            os._exit(130)  # 128 + SIGINT(2) -- convenção bash

    signal.signal(signal.SIGINT, _handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handler)


def run(args: argparse.Namespace) -> int:
    setup_logging("DEBUG" if args.debug else "INFO")

    settings = load_settings()
    rtsp_url, camera_id = resolve_source(args)

    # Pré-checagem do store
    store = load_default_store()
    if len(store) == 0:
        print("[erro] FaceStore vazio -- cadastre alguém antes:")
        print("       python scripts/enroll_face.py --name 'X' --image foto.jpg")
        return 4

    log.info(
        "preparando worker (camera_id=%s, %d pessoa(s) cadastrada(s))",
        camera_id, len(store),
    )

    pipeline = RecognitionPipeline(store, settings=settings.recognition)
    recorder = EventRecorder(
        snapshots_dir=SNAPSHOTS_DIR,
        throttle_known_seconds=args.threshold_known,
        throttle_unknown_seconds=args.threshold_unknown,
        save_snapshots=not args.no_snapshots,
    )
    client = RTSPClient(
        source=rtsp_url,
        label=args.camera or "adhoc",
        settings=CaptureSettings(),
    )
    worker = RecognitionWorker(client, pipeline, recorder, camera_id=camera_id)

    stop_event = threading.Event()
    install_signal_handlers(stop_event)

    # Se passou --duration, agenda o stop_event para disparar nesse tempo.
    duration_thread = None
    if args.duration is not None:
        def _stop_after():
            stop_event.wait(args.duration)
            if not stop_event.is_set():
                log.info("duração de %.1fs atingida", args.duration)
                stop_event.set()
        duration_thread = threading.Thread(
            target=_stop_after, name="duration-timer", daemon=True
        )
        duration_thread.start()

    started = time.monotonic()
    exit_code = worker.run(stop_event)
    elapsed = time.monotonic() - started

    s = worker.stats
    print("-" * 60)
    print(f"[fim ] Duração:                {elapsed:.1f}s")
    print(f"       Frames recebidos:       {s.frames_received}")
    print(f"       Frames processados:     {s.frames_processed}  (skipped {s.frames_skipped})")
    print(f"       Frames com face:        {s.frames_with_face}")
    print(f"       Eventos gravados:       {s.events_recorded}")
    print(f"       Eventos throttled:      {s.events_throttled}")
    print(f"       Tempo médio proc:       {s.avg_proc_ms:.1f} ms (pico {s.max_proc_ms:.1f} ms)")
    print(f"       Critério TCC <500ms:    {'OK' if s.avg_proc_ms < 500 else 'FALHOU'}")
    return exit_code


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
