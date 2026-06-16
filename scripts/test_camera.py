#!/usr/bin/env python3
"""
test_camera.py -- Validador de captura de vídeo (webcam local ou câmera IP via RTSP).

Atende o critério de saída do Módulo 0/1: confirmar que conseguimos abrir
uma fonte de vídeo, ler frames de forma estável, **reconectar** quando a
fonte cai, e medir FPS -- com mensagens claras de erro quando algo falha.

A partir do Módulo 1, este script é um cliente fino do `RTSPClient` (em
`src/capture/`). A lógica pesada (thread de leitura, buffer thread-safe,
backoff de reconexão, métricas) vive na biblioteca -- o script só decide
o que mostrar para o usuário.

Uso:
    python scripts/test_camera.py                     # webcam local (índice 0)
    python scripts/test_camera.py --index 1           # outro índice
    python scripts/test_camera.py --url "rtsp://..."  # câmera IP
    python scripts/test_camera.py --no-display        # WSL2 sem display: salva snapshot
    python scripts/test_camera.py --duration 30       # encerra após N segundos

Códigos de saída:
    0 = sucesso (Ctrl+C, --duration esgotada, ou janela fechada com 'q'/ESC)
    1 = erro de argumentos
    2 = não foi possível abrir a fonte
    3 = abriu mas não leu nenhum frame dentro do timeout
    4 = stream caiu no meio e não recuperou (após várias tentativas)
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# IMPORTANTE: importar `src.capture` ANTES de `cv2`. O __init__ desse pacote
# define OPENCV_FFMPEG_CAPTURE_OPTIONS (transporte TCP + timeout de socket).
from src.capture import RTSPClient  # noqa: E402

import cv2  # noqa: E402

from src.core.config import (  # noqa: E402
    SNAPSHOTS_DIR,
    CaptureSettings,
    load_settings,
)
from src.core.logging_setup import setup_logging  # noqa: E402


# ----------------------- argumentos e fonte -----------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Valida captura de vídeo (webcam ou RTSP) -- Camera_TCC.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--url",
        type=str,
        default=None,
        help="URL RTSP da câmera IP. Ex.: rtsp://user:pass@192.168.0.10:554/cam/realmonitor?channel=1&subtype=0",
    )
    src.add_argument(
        "--index",
        type=int,
        default=None,
        help="Índice da webcam local (0, 1, ...). Default: 0 (ou CAMERA_INDEX no .env).",
    )
    p.add_argument(
        "--no-display",
        action="store_true",
        help="Não abre janela; salva 1 snapshot e mede FPS no terminal. Útil em WSL2 sem display.",
    )
    p.add_argument(
        "--snapshot-path",
        type=Path,
        default=None,
        help=f"Caminho do snapshot quando --no-display. Default: {SNAPSHOTS_DIR}/test_<ts>.jpg",
    )
    p.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Encerra automaticamente após N segundos. Default: roda até Ctrl+C.",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Segundos para esperar pelo primeiro frame. Default: 10 (ou CAPTURE_OPEN_TIMEOUT no .env).",
    )
    p.add_argument(
        "--no-env",
        action="store_true",
        help="Ignora o arquivo .env (útil para teste isolado).",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Loga eventos internos do RTSPClient (reconexões, primeira conexão, etc.).",
    )
    return p.parse_args()


def resolve_source(args: argparse.Namespace) -> tuple[str | int, str]:
    """CLI > .env > default (webcam índice 0)."""
    if args.url:
        return args.url, "RTSP (CLI)"
    if args.index is not None:
        return args.index, f"Webcam índice {args.index} (CLI)"

    if not args.no_env:
        settings = load_settings()
        if settings.camera_url:
            return settings.camera_url, "RTSP (CAMERA_URL do .env)"
        if settings.camera_index:
            return (
                settings.camera_index,
                f"Webcam índice {settings.camera_index} (.env)",
            )

    return 0, "Webcam índice 0 (default)"


# ----------------------- overlay e snapshot -----------------------


def overlay_hud(frame, fps: float, source_label: str, frame_count: int):
    """Desenha FPS, contador e label da fonte sobre o frame."""
    h, w = frame.shape[:2]
    text_lines = [
        f"FPS: {fps:5.1f}",
        f"Frame: {frame_count}",
        f"Fonte: {source_label}",
        f"Resolucao: {w}x{h}",
    ]
    pad = 8
    line_h = 22
    box_h = pad * 2 + line_h * len(text_lines)
    cv2.rectangle(frame, (0, 0), (320, box_h), (0, 0, 0), thickness=cv2.FILLED)
    for i, line in enumerate(text_lines):
        y = pad + line_h * (i + 1) - 6
        cv2.putText(
            frame,
            line,
            (pad, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return frame


def save_snapshot(frame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"falha ao gravar snapshot em {path}")
    return path


# ----------------------- loop principal -----------------------


def run(args: argparse.Namespace) -> int:
    setup_logging("DEBUG" if args.debug else "WARNING")

    if not args.no_env:
        load_settings()  # garante que o .env foi carregado

    settings = load_settings() if not args.no_env else None
    source, source_label = resolve_source(args)

    open_timeout = args.timeout
    if open_timeout is None:
        open_timeout = (
            settings.capture.open_timeout
            if settings is not None
            else float(os.environ.get("CAPTURE_OPEN_TIMEOUT", "10"))
        )

    capture_settings = CaptureSettings(
        open_timeout=open_timeout,
        # Para o test_camera, prefere falhar rápido se a fonte está claramente errada.
        # Em produção (worker do Módulo 4) vamos usar configs mais agressivas.
        reconnect_initial_delay=1.0,
        reconnect_max_delay=10.0,
        reconnect_max_attempts=-1,  # tenta indefinidamente
    )

    print(f"[info] Fonte selecionada: {source_label}  ->  {source!r}")
    print(f"[info] Timeout para o primeiro frame: {open_timeout:.1f}s")
    if args.no_display:
        print("[info] Modo headless (--no-display): vou salvar 1 snapshot e medir FPS.")

    client = RTSPClient(
        source=source,
        label="test_camera",
        settings=capture_settings,
    )
    client.start()

    # Espera o primeiro frame.
    first = client.wait_first_frame(timeout=open_timeout)
    if first is None:
        client.stop(timeout=2.0)
        m = client.metrics()
        if m["last_error"]:
            print(f"[erro] {m['last_error']}")
            # Heurística: se nem chegamos a abrir, é exit 2; se abriu e
            # esperou pelo primeiro frame, exit 3.
            if "não foi possível abrir" in m["last_error"]:
                return 2
            return 3
        print("[erro] timeout aguardando o primeiro frame")
        return 3

    # Conectado e com primeiro frame.
    h, w = first.image.shape[:2]
    print(f"[ok ] Conectado. Resolução={w}x{h}")
    if not args.no_display:
        print("[info] Pressione 'q' na janela ou Ctrl+C no terminal para encerrar.")

    # Para sair limpo no Ctrl+C.
    stop_requested = False

    def _stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _stop)

    snapshot_saved = False
    last_seq = first.sequence
    last_log = time.monotonic()
    last_frame_at = time.monotonic()
    last_known_reconnects = 0
    stale_warned = False  # já avisamos que o stream estagnou nesta queda?
    started_at = time.monotonic()
    exit_code = 0
    STALE_AFTER_S = 3.0  # sem frame novo por isso -> avisa o usuário

    try:
        while not stop_requested:
            # Espera o próximo frame novo (até 1s -- assim conseguimos detectar
            # paradas e reconexões mesmo quando o stream estagna).
            frame = client.frames.get_after(last_seq, timeout=1.0)
            now = time.monotonic()
            m = client.metrics()

            # Detecta mudança no contador de reconexões (avisa o usuário).
            if m["reconnects"] > last_known_reconnects:
                delta = m["reconnects"] - last_known_reconnects
                last_known_reconnects = m["reconnects"]
                print(
                    f"[warn] conexão perdida (reconexões totais={m['reconnects']}, "
                    f"+{delta} desde o último log; último erro={m['last_error']!r})"
                )
                stale_warned = False  # após reconexão, podemos avisar de novo

            if frame is None:
                # Sem frame novo neste ciclo. Pode ser:
                #  (a) câmera caiu e cap.read() está pendurado (is_connected=True ainda)
                #  (b) RTSPClient já detectou e está reconectando (is_connected=False)
                stale_for = now - last_frame_at
                if stale_for >= STALE_AFTER_S and not stale_warned:
                    print(
                        f"[warn] sem frame novo há {stale_for:.1f}s "
                        f"(is_connected={m['is_connected']}, "
                        f"reconexões={m['reconnects']})"
                    )
                    stale_warned = True
                if args.duration is not None and (now - started_at) >= args.duration:
                    print(f"[info] Duração de {args.duration:.1f}s atingida -- encerrando.")
                    break
                continue

            last_seq = frame.sequence
            last_frame_at = now
            stale_warned = False

            if args.no_display:
                if not snapshot_saved:
                    target = args.snapshot_path or (
                        SNAPSHOTS_DIR / f"test_{int(time.time())}.jpg"
                    )
                    saved_to = save_snapshot(frame.image, target)
                    print(f"[ok ] Snapshot salvo em: {saved_to}")
                    snapshot_saved = True
                if now - last_log >= 2.0:
                    print(
                        f"[fps] {m['fps']:5.1f} fps  |  frames={m['frames_read']}"
                    )
                    last_log = now
            else:
                hud = overlay_hud(
                    frame.image.copy(), m["fps"], source_label, m["frames_read"]
                )
                cv2.imshow("Camera_TCC -- test_camera", hud)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:  # 'q' ou ESC
                    break

            if args.duration is not None and (now - started_at) >= args.duration:
                print(f"[info] Duração de {args.duration:.1f}s atingida -- encerrando.")
                break
    finally:
        client.stop(timeout=3.0)
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.monotonic() - started_at
    final = client.metrics()
    avg_fps = final["frames_read"] / elapsed if elapsed > 0 else 0.0
    print("-" * 60)
    print(
        f"[fim ] Frames lidos: {final['frames_read']}  |  "
        f"Duração: {elapsed:.1f}s  |  "
        f"FPS médio: {avg_fps:.2f}  |  "
        f"Reconexões: {final['reconnects']}"
    )
    return exit_code


def main() -> int:
    args = parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
