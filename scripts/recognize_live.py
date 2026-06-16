#!/usr/bin/env python3
"""
recognize_live.py -- Demo de reconhecimento facial ao vivo (Módulo 2).

Conecta à câmera (RTSP ou webcam), executa o pipeline de reconhecimento em
cada frame e mostra:

- caixa verde + nome para pessoas cadastradas
- caixa vermelha + "Desconhecido" para rostos não reconhecidos
- HUD com FPS, tempo médio de processamento e contadores

Uso:
    # Câmera Intelbras + janela ao vivo
    python scripts/recognize_live.py --url "rtsp://..."

    # WSL2 sem display: salva snapshots dos eventos detectados
    python scripts/recognize_live.py --url "rtsp://..." --no-display --duration 30

    # Webcam local
    python scripts/recognize_live.py --camera

Códigos de saída:
    0 = sucesso
    2 = falha ao abrir a câmera
    3 = sem store (precisa cadastrar pelo menos uma pessoa antes)
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.capture import RTSPClient  # noqa: E402

import cv2  # noqa: E402

from src.core.config import (  # noqa: E402
    SNAPSHOTS_DIR,
    CaptureSettings,
    RecognitionSettings,
    load_settings,
)
from src.core.logging_setup import setup_logging  # noqa: E402
from src.recognition import RecognitionPipeline, load_default_store  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reconhecimento facial ao vivo -- demo do Camera_TCC.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--url", type=str, default=None, help="URL RTSP da câmera IP.")
    src.add_argument(
        "--camera",
        action="store_true",
        help="Webcam local (índice do .env ou 0).",
    )

    p.add_argument(
        "--no-display",
        action="store_true",
        help="Não abre janela; só registra eventos no terminal e snapshots.",
    )
    p.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Encerra automaticamente após N segundos.",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override do threshold (default 0.6 do TCC).",
    )
    p.add_argument(
        "--frame-skip",
        type=int,
        default=None,
        help="Processa 1 a cada N frames (default 2).",
    )
    p.add_argument(
        "--downscale",
        type=float,
        default=None,
        help="Fator de redimensionamento antes da detecção (default 0.5).",
    )
    p.add_argument(
        "--snapshot-on-event",
        action="store_true",
        help="Salva JPG em data/snapshots/ a cada novo reconhecimento.",
    )
    p.add_argument("--debug", action="store_true", help="Logs internos do RTSPClient.")
    return p.parse_args()


def resolve_source(args, settings) -> tuple[str | int, str]:
    if args.url:
        return args.url, "RTSP (CLI)"
    if args.camera:
        return settings.camera_index, f"Webcam índice {settings.camera_index}"
    if settings.camera_url:
        return settings.camera_url, "RTSP (.env)"
    return settings.camera_index, f"Webcam índice {settings.camera_index} (default)"


# ------------------------ overlay ------------------------


def draw_recognized(frame_bgr, faces) -> None:
    """Desenha bounding boxes e nomes sobre o frame (in-place)."""
    for face in faces:
        loc = face.location
        if face.match.is_known:
            color = (0, 200, 0)  # verde BGR
            label = f"{face.match.name} ({face.match.confidence:.2f})"
        else:
            color = (40, 40, 220)  # vermelho BGR
            label = "Desconhecido"

        cv2.rectangle(frame_bgr, (loc.left, loc.top), (loc.right, loc.bottom), color, 2)

        # Faixa preta atrás do label
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(
            frame_bgr,
            (loc.left, loc.top - th - 10),
            (loc.left + tw + 8, loc.top),
            (0, 0, 0),
            cv2.FILLED,
        )
        cv2.putText(
            frame_bgr,
            label,
            (loc.left + 4, loc.top - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_hud(frame_bgr, fps: float, last_proc_ms: float, frame_count: int, n_known: int) -> None:
    """Painel preto no canto superior esquerdo com métricas."""
    lines = [
        f"FPS captura: {fps:5.1f}",
        f"Tempo proc:  {last_proc_ms:5.1f} ms",
        f"Frames:      {frame_count}",
        f"Cadastrados: {n_known}",
    ]
    pad, line_h = 8, 22
    box_h = pad * 2 + line_h * len(lines)
    cv2.rectangle(frame_bgr, (0, 0), (300, box_h), (0, 0, 0), cv2.FILLED)
    for i, line in enumerate(lines):
        y = pad + line_h * (i + 1) - 6
        cv2.putText(
            frame_bgr, line, (pad, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA,
        )


# ------------------------ main loop ------------------------


def run(args: argparse.Namespace) -> int:
    setup_logging("DEBUG" if args.debug else "WARNING")
    settings = load_settings()

    # Override de RecognitionSettings via flags
    rec_overrides = {}
    if args.threshold is not None:
        rec_overrides["threshold"] = args.threshold
    if args.frame_skip is not None:
        rec_overrides["frame_skip"] = args.frame_skip
    if args.downscale is not None:
        rec_overrides["downscale"] = args.downscale
    rec_settings = RecognitionSettings(**{**settings.recognition.__dict__, **rec_overrides})

    store = load_default_store()
    if len(store) == 0:
        print(
            "[erro] FaceStore vazio. Cadastre alguém primeiro:\n"
            "       python scripts/enroll_face.py --name 'SeuNome' --image foto.jpg"
        )
        return 3
    print(f"[info] Store carregado: {len(store)} pessoa(s) -- {store.names()}")

    pipeline = RecognitionPipeline(store, settings=rec_settings)
    print(
        f"[info] Pipeline: threshold={rec_settings.threshold}, "
        f"frame_skip={rec_settings.frame_skip}, downscale={rec_settings.downscale}"
    )

    source, source_label = resolve_source(args, settings)
    print(f"[info] Fonte: {source_label}  ->  {source!r}")

    client = RTSPClient(source=source, label="recognize", settings=CaptureSettings())
    client.start()

    first = client.wait_first_frame(timeout=settings.capture.open_timeout)
    if first is None:
        client.stop(timeout=2.0)
        m = client.metrics()
        print(f"[erro] {m['last_error']!r}")
        return 2

    h, w = first.image.shape[:2]
    print(f"[ok ] Conectado. Resolução={w}x{h}")
    if not args.no_display:
        print("[info] Pressione 'q' ou ESC para encerrar.")

    # Ctrl+C limpo
    stop_requested = False

    def _stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _stop)

    last_seq = first.sequence
    last_log = time.monotonic()
    last_proc_ms = 0.0
    started_at = time.monotonic()
    frames_processed = 0
    frames_with_face = 0
    last_recognized_names: set[str] = set()
    proc_times: list[float] = []  # para média global no fim

    try:
        while not stop_requested:
            frame = client.frames.get_after(last_seq, timeout=1.0)
            now = time.monotonic()
            if frame is None:
                if args.duration is not None and (now - started_at) >= args.duration:
                    break
                continue
            last_seq = frame.sequence

            display = frame.image  # vamos desenhar diretamente neste BGR
            result = pipeline.process(display)

            if not result.skipped:
                frames_processed += 1
                last_proc_ms = result.processing_ms
                proc_times.append(result.processing_ms)
                if result.faces:
                    frames_with_face += 1
                    draw_recognized(display, result.faces)
                    # Notifica novos reconhecimentos no terminal e (opcional)
                    # salva snapshot.
                    current = {
                        f.match.name for f in result.faces if f.match.is_known
                    }
                    new_known = current - last_recognized_names
                    for name in new_known:
                        print(
                            f"[REC] {name} reconhecido (proc={result.processing_ms:.0f}ms)"
                        )
                        if args.snapshot_on_event:
                            SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                            ts = int(time.time())
                            safe = "".join(c if c.isalnum() else "_" for c in name)
                            cv2.imwrite(
                                str(SNAPSHOTS_DIR / f"rec_{safe}_{ts}.jpg"), display
                            )
                    last_recognized_names = current

            metrics = client.metrics()
            if not args.no_display:
                draw_hud(
                    display, metrics["fps"], last_proc_ms,
                    metrics["frames_read"], len(store),
                )
                cv2.imshow("Camera_TCC -- recognize_live", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
            else:
                if now - last_log >= 2.0:
                    print(
                        f"[fps] captura={metrics['fps']:5.1f}  "
                        f"proc={last_proc_ms:5.1f}ms  "
                        f"processados={frames_processed}  "
                        f"com_face={frames_with_face}"
                    )
                    last_log = now

            if args.duration is not None and (now - started_at) >= args.duration:
                break
    finally:
        client.stop(timeout=3.0)
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.monotonic() - started_at
    avg_proc = sum(proc_times) / len(proc_times) if proc_times else 0.0
    max_proc = max(proc_times) if proc_times else 0.0
    print("-" * 60)
    print(f"[fim ] Duração: {elapsed:.1f}s")
    print(f"       Frames processados: {frames_processed}  (com face: {frames_with_face})")
    print(f"       Tempo médio de processamento: {avg_proc:.1f} ms (pico: {max_proc:.1f} ms)")
    print(f"       Critério TCC S3.6.6 (<500ms): {'OK' if avg_proc < 500 else 'FALHOU'}")
    return 0


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
