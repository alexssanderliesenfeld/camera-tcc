#!/usr/bin/env python3
"""
manage_camera.py -- Cadastra, lista e remove câmeras no banco.

Uso:
    # Cadastrar a Intelbras de casa
    python scripts/manage_camera.py --add --name "intelbras-sala" \\
        --url "rtsp://admin:SENHA@192.168.0.125:554/cam/realmonitor?channel=1&subtype=0" \\
        --ip 192.168.0.125 --local "Sala de testes"

    # Listar
    python scripts/manage_camera.py --list

    # Mostrar detalhes (incluindo URL)
    python scripts/manage_camera.py --show "intelbras-sala"

    # Remover
    python scripts/manage_camera.py --remove "intelbras-sala"

Códigos de saída:
    0 = sucesso
    1 = erro de argumentos
    2 = câmera já existe (--add)
    3 = câmera não encontrada (--show, --remove)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import (  # noqa: E402
    CameraRepository,
    EntityAlreadyExistsError,
    EntityNotFoundError,
    init_db,
    session_scope,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gerencia câmeras no banco do Camera_TCC.")
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--add", action="store_true", help="Adiciona uma nova câmera.")
    op.add_argument("--list", action="store_true", help="Lista todas as câmeras.")
    op.add_argument("--show", type=str, metavar="NAME", help="Mostra detalhes de uma câmera.")
    op.add_argument("--remove", type=str, metavar="NAME", help="Remove uma câmera.")

    p.add_argument("--name", type=str, help="Nome único da câmera (--add).")
    p.add_argument("--url", type=str, help="URL RTSP completa (--add).")
    p.add_argument("--ip", type=str, default=None, help="IP da câmera (--add, opcional).")
    p.add_argument("--local", type=str, default=None, help="Local de instalação (--add, opcional).")
    p.add_argument(
        "--show-secrets",
        action="store_true",
        help="Mostra a URL completa (com senha) ao listar/show. Por padrão a senha é mascarada.",
    )
    return p.parse_args()


def _mask_url(url: str) -> str:
    """rtsp://user:senha@host -> rtsp://user:***@host."""
    if "@" not in url or "://" not in url:
        return url
    proto, rest = url.split("://", 1)
    if "@" not in rest:
        return url
    creds, host = rest.split("@", 1)
    if ":" in creds:
        user = creds.split(":", 1)[0]
        return f"{proto}://{user}:***@{host}"
    return url


def cmd_add(args) -> int:
    if not args.name or not args.url:
        print("[erro] --add exige --name e --url")
        return 1
    init_db()
    with session_scope() as session:
        repo = CameraRepository(session)
        try:
            cam = repo.add(
                nome=args.name,
                rtsp_url=args.url,
                ip=args.ip,
                local_instalacao=args.local,
            )
        except EntityAlreadyExistsError as e:
            print(f"[erro] {e}")
            return 2
        print(f"[ok ] câmera cadastrada (id={cam.id}, nome={cam.nome!r})")
    return 0


def cmd_list(args) -> int:
    init_db()
    with session_scope() as session:
        cams = CameraRepository(session).list_all(only_active=False)
        if not cams:
            print("(nenhuma câmera cadastrada)")
            return 0
        print(f"{'ID':<4} {'NOME':<25} {'STATUS':<10} {'IP':<16} {'LOCAL':<25} URL")
        print("-" * 110)
        for c in cams:
            url_show = c.rtsp_url if args.show_secrets else _mask_url(c.rtsp_url)
            print(
                f"{c.id:<4} {c.nome:<25} {c.status:<10} "
                f"{(c.ip or '-'):<16} {(c.local_instalacao or '-'):<25} {url_show}"
            )
    return 0


def cmd_show(args) -> int:
    init_db()
    with session_scope() as session:
        repo = CameraRepository(session)
        cam = repo.find_by_name(args.show)
        if cam is None:
            print(f"[erro] câmera '{args.show}' não encontrada")
            return 3
        url_show = cam.rtsp_url if args.show_secrets else _mask_url(cam.rtsp_url)
        print(f"ID:       {cam.id}")
        print(f"Nome:     {cam.nome}")
        print(f"Status:   {cam.status}")
        print(f"IP:       {cam.ip or '-'}")
        print(f"Local:    {cam.local_instalacao or '-'}")
        print(f"URL:      {url_show}")
        print(f"Criado:   {cam.criado_em.isoformat()}")
    return 0


def cmd_remove(args) -> int:
    init_db()
    with session_scope() as session:
        try:
            CameraRepository(session).remove(args.remove)
        except EntityNotFoundError as e:
            print(f"[erro] {e}")
            return 3
    print(f"[ok ] '{args.remove}' removida")
    return 0


def main() -> int:
    args = parse_args()
    if args.add:
        return cmd_add(args)
    if args.list:
        return cmd_list(args)
    if args.show:
        return cmd_show(args)
    if args.remove:
        return cmd_remove(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
