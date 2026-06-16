#!/usr/bin/env python3
"""
enroll_face.py -- Cadastra uma pessoa no FaceStore (Módulo 2).

Modos de uso:

    # 1) A partir de uma imagem em arquivo:
    python scripts/enroll_face.py --name "Alexssander" --image data/faces/eu.jpg

    # 2) Capturando direto da câmera Intelbras (vai pegar 10 frames e usar o melhor):
    python scripts/enroll_face.py --name "Alexssander" \\
        --url "rtsp://admin:SENHA@192.168.0.125:554/cam/realmonitor?channel=1&subtype=0"

    # 3) Capturando da webcam local (índice 0):
    python scripts/enroll_face.py --name "Alexssander" --camera

    # Listar quem já está cadastrado:
    python scripts/enroll_face.py --list

    # Remover alguém:
    python scripts/enroll_face.py --remove "Alexssander"

Códigos de saída:
    0 = sucesso
    1 = erro de argumentos
    2 = falha ao abrir a fonte de captura
    3 = nenhum rosto detectado em nenhum frame capturado
    4 = pessoa já existe (use --overwrite para substituir)
    5 = pessoa não encontrada para remover
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.capture import RTSPClient  # noqa: E402

from src.core.config import CaptureSettings, FACES_DIR, load_settings  # noqa: E402
from src.core.logging_setup import setup_logging  # noqa: E402
from src.recognition import (  # noqa: E402
    PersonAlreadyExistsError,
    PersonNotFoundError,
    encode_image_file,
    load_default_store,
)
from src.recognition.encoder import FaceEncoder  # noqa: E402
from src.recognition.detector import FaceDetector  # noqa: E402

import cv2  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cadastra uma pessoa no Camera_TCC para reconhecimento.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--name", type=str, default=None, help="Nome da pessoa.")

    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Caminho para uma imagem (.jpg/.png) com a pessoa.",
    )
    src.add_argument(
        "--url",
        type=str,
        default=None,
        help="URL RTSP da câmera para captura ao vivo.",
    )
    src.add_argument(
        "--camera",
        action="store_true",
        help="Captura da webcam local (índice 0 ou CAMERA_INDEX do .env).",
    )

    # Operações alternativas
    p.add_argument("--list", action="store_true", help="Lista pessoas cadastradas e sai.")
    p.add_argument("--remove", type=str, default=None, help="Remove a pessoa pelo nome.")

    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Permite sobrescrever uma pessoa já cadastrada.",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=10,
        help="Quando capturar da câmera, quantos frames coletar (default 10).",
    )
    p.add_argument(
        "--save-snapshot",
        action="store_true",
        help="Salva também o JPEG da face usada (em data/faces/).",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Loga eventos internos.",
    )
    return p.parse_args()


# ------------------------ operações utilitárias ------------------------


def cmd_list(store) -> int:
    info = store.info()
    print(f"Backend: {info.get('backend') or info.get('path')}")
    print(f"Última modificação: {info['modified_at'] or 'nunca'}")
    print(f"Total de pessoas: {info['count']}")
    if info["count"]:
        print("Cadastrados:")
        for name in info["names"]:
            print(f"  - {name}")
    else:
        print("(vazio)")
    return 0


def cmd_remove(store, name: str) -> int:
    try:
        store.remove(name)
        print(f"[ok ] '{name}' removido.")
        return 0
    except PersonNotFoundError as e:
        print(f"[erro] {e}")
        return 5


# ------------------------ captura: imagem em arquivo ------------------------


def enroll_from_image(image_path: Path) -> tuple[any, any]:
    """Lê arquivo, detecta o rosto principal e retorna (embedding, frame_para_snapshot)."""
    if not image_path.exists():
        print(f"[erro] arquivo não encontrado: {image_path}")
        return None, None

    print(f"[info] processando imagem: {image_path}")
    embedding = encode_image_file(image_path)
    if embedding is None:
        print("[erro] nenhum rosto detectado na imagem")
        return None, None
    img = cv2.imread(str(image_path))
    return embedding, img


# ------------------------ captura: câmera ao vivo ------------------------


def enroll_from_camera(
    source: str | int, label: str, num_frames: int
) -> tuple[any, any]:
    """Conecta à câmera, coleta `num_frames` com rosto, escolhe o de maior bbox.

    A "maior bbox" é uma heurística simples: o rosto mais próximo da câmera
    tende a estar mais bem iluminado e centralizado.
    """
    print(f"[info] abrindo {label}: {source!r}")
    client = RTSPClient(
        source=source,
        label="enroll",
        settings=CaptureSettings(open_timeout=10.0, reconnect_max_attempts=2),
    )
    client.start()

    detector = FaceDetector(model="hog", upsample=1)
    encoder = FaceEncoder(num_jitters=2)  # mais robusto no cadastro

    try:
        first = client.wait_first_frame(timeout=10.0)
        if first is None:
            m = client.metrics()
            print(f"[erro] não foi possível abrir a fonte: {m['last_error']!r}")
            return None, None

        print(f"[ok ] conectado. Capturando {num_frames} frames com rosto...")
        print("[info] posicione-se na frente da câmera (fique parado uns segundos)")

        candidates: list[tuple[int, any, any]] = []  # (área, embedding, frame_bgr)
        last_seq = first.sequence
        deadline = time.monotonic() + max(15.0, num_frames * 1.5)

        while len(candidates) < num_frames and time.monotonic() < deadline:
            frame = client.frames.get_after(last_seq, timeout=2.0)
            if frame is None:
                continue
            last_seq = frame.sequence

            frame_bgr = frame.image
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            locations = detector.detect(frame_rgb)
            if not locations:
                print(f"  [{len(candidates)}/{num_frames}] sem rosto neste frame")
                continue

            # Pega o maior rosto do frame
            biggest = max(locations, key=lambda l: l.width * l.height)
            embeddings = encoder.encode(frame_rgb, [biggest])
            if not embeddings:
                continue
            area = biggest.width * biggest.height
            candidates.append((area, embeddings[0], frame_bgr))
            print(
                f"  [{len(candidates)}/{num_frames}] rosto capturado "
                f"(bbox={biggest.width}x{biggest.height})"
            )

        if not candidates:
            print("[erro] nenhum rosto encontrado em nenhum frame")
            return None, None

        # Escolhe o frame com o maior rosto (mais próximo / mais detalhe).
        candidates.sort(key=lambda c: c[0], reverse=True)
        _area, embedding, best_frame = candidates[0]
        print(
            f"[ok ] usando frame com bbox de {candidates[0][0]} px^2 "
            f"de {len(candidates)} candidatos"
        )
        return embedding, best_frame
    finally:
        client.stop(timeout=2.0)


# ------------------------ orquestração ------------------------


def run(args: argparse.Namespace) -> int:
    setup_logging("DEBUG" if args.debug else "WARNING")

    store = load_default_store()

    # Operações que não exigem captura
    if args.list:
        return cmd_list(store)
    if args.remove:
        return cmd_remove(store, args.remove)

    # Validações
    if not args.name:
        print("[erro] --name é obrigatório para cadastrar (use --list ou --remove para outras operações)")
        return 1
    if not (args.image or args.url or args.camera):
        print("[erro] escolha uma fonte: --image PATH, --url RTSP_URL ou --camera")
        return 1
    if store.has(args.name) and not args.overwrite:
        print(f"[erro] '{args.name}' já existe -- use --overwrite para substituir")
        return 4

    # Carrega settings (.env) para resolver --camera caso CAMERA_INDEX esteja setado
    embedding = None
    snapshot_frame = None

    if args.image:
        embedding, snapshot_frame = enroll_from_image(args.image)
    else:
        if args.url:
            source: str | int = args.url
            label = "câmera RTSP (CLI)"
        else:  # args.camera
            settings = load_settings()
            source = settings.camera_index
            label = f"webcam índice {source}"
        embedding, snapshot_frame = enroll_from_camera(source, label, args.frames)

    if embedding is None:
        return 3

    try:
        store.add(args.name, embedding, overwrite=args.overwrite)
    except PersonAlreadyExistsError as e:
        print(f"[erro] {e}")
        return 4

    info = store.info()
    print(f"[ok ] '{args.name}' cadastrado(a). Total no store: {info['count']}")

    if args.save_snapshot and snapshot_frame is not None:
        FACES_DIR.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() else "_" for c in args.name).strip("_")
        snap_path = FACES_DIR / f"{safe}_{int(time.time())}.jpg"
        cv2.imwrite(str(snap_path), snapshot_frame)
        print(f"[ok ] snapshot salvo em: {snap_path}")

    return 0


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
