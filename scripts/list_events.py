#!/usr/bin/env python3
"""
list_events.py -- Consulta histórico de eventos gravados pelo worker.

Uso:
    python scripts/list_events.py                       # 20 mais recentes
    python scripts/list_events.py --last 50             # 50 mais recentes
    python scripts/list_events.py --by-name Alexssander
    python scripts/list_events.py --by-camera intelbras-sala
    python scripts/list_events.py --status desconhecido
    python scripts/list_events.py --today               # apenas hoje (UTC)
    python scripts/list_events.py --json                # saída JSON (útil pra integração)

Códigos de saída: 0 = sucesso (mesmo se vazio); 3 = pessoa/câmera não encontrada.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, time as dtime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select  # noqa: E402

from src.database import (  # noqa: E402
    CameraRepository,
    EntityNotFoundError,
    Evento,
    PessoaRepository,
    init_db,
    session_scope,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lista eventos do Camera_TCC.")
    p.add_argument("--last", type=int, default=20, help="Quantos eventos retornar (default 20).")
    p.add_argument("--by-name", type=str, default=None, help="Filtra pela pessoa.")
    p.add_argument("--by-camera", type=str, default=None, help="Filtra pela câmera.")
    p.add_argument(
        "--status",
        type=str,
        choices=["reconhecido", "desconhecido"],
        default=None,
        help="Filtra por status.",
    )
    p.add_argument("--today", action="store_true", help="Apenas eventos de hoje (UTC).")
    p.add_argument("--json", action="store_true", help="Saída em JSON.")
    return p.parse_args()


def run(args: argparse.Namespace) -> int:
    init_db()
    with session_scope() as session:
        pessoa_id: Optional[int] = None
        camera_id: Optional[int] = None
        if args.by_name:
            try:
                pessoa_id = PessoaRepository(session).get_by_name(args.by_name).id
            except EntityNotFoundError as e:
                print(f"[erro] {e}")
                return 3
        if args.by_camera:
            try:
                camera_id = CameraRepository(session).get_by_name(args.by_camera).id
            except EntityNotFoundError as e:
                print(f"[erro] {e}")
                return 3

        # Construímos a query manualmente porque o repo não suporta
        # filtro por dia ainda. Fica como sanity-check do schema também.
        stmt = select(Evento).order_by(Evento.data_hora.desc())
        if pessoa_id is not None:
            stmt = stmt.where(Evento.pessoa_id == pessoa_id)
        if camera_id is not None:
            stmt = stmt.where(Evento.camera_id == camera_id)
        if args.status:
            stmt = stmt.where(Evento.status == args.status)
        if args.today:
            today_start = datetime.combine(
                datetime.now(timezone.utc).date(), dtime.min, tzinfo=timezone.utc
            )
            stmt = stmt.where(Evento.data_hora >= today_start)
        stmt = stmt.limit(args.last)

        rows = list(session.execute(stmt).scalars())

        if args.json:
            out = []
            for e in rows:
                out.append({
                    "id": e.id,
                    "data_hora": e.data_hora.isoformat(),
                    "status": e.status,
                    "pessoa_id": e.pessoa_id,
                    "pessoa_nome": e.pessoa.nome if e.pessoa else None,
                    "camera_id": e.camera_id,
                    "camera_nome": e.camera.nome if e.camera else None,
                    "confidence": e.confidence,
                    "snapshot_path": e.snapshot_path,
                })
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0

        if not rows:
            print("(nenhum evento encontrado)")
            return 0

        print(f"{'ID':<5} {'DATA/HORA (UTC)':<25} {'CAMERA':<20} {'PESSOA':<20} {'CONF':<6} STATUS")
        print("-" * 110)
        for e in rows:
            cam = e.camera.nome if e.camera else "-"
            pes = e.pessoa.nome if e.pessoa else "-"
            conf = f"{e.confidence:.2f}" if e.confidence is not None else "-"
            ts = e.data_hora.strftime("%Y-%m-%d %H:%M:%S")
            print(f"{e.id:<5} {ts:<25} {cam:<20} {pes:<20} {conf:<6} {e.status}")
        print(f"\nTotal: {len(rows)} evento(s)")
    return 0


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
