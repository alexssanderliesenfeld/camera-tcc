#!/usr/bin/env python3
"""
migrate_npz_to_sqlite.py -- Migra cadastros existentes do NPZ (Módulo 2)
para o banco SQLite (Módulo 3).

Lê `data/faces.npz` (formato antigo) e insere cada pessoa no SQLite, sem
sobrescrever cadastros já existentes (a menos que `--overwrite` seja passado).

Uso:
    python scripts/migrate_npz_to_sqlite.py
    python scripts/migrate_npz_to_sqlite.py --overwrite
    python scripts/migrate_npz_to_sqlite.py --npz outro_arquivo.npz

Códigos de saída:
    0 = sucesso (incluindo "nada para migrar")
    1 = arquivo NPZ não existe ou está corrompido
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src.core.config import DATA_DIR  # noqa: E402
from src.database import (  # noqa: E402
    EntityAlreadyExistsError,
    PessoaRepository,
    init_db,
    session_scope,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Migra faces.npz -> SQLite.")
    p.add_argument(
        "--npz",
        type=Path,
        default=DATA_DIR / "faces.npz",
        help="Caminho do NPZ a migrar (default: data/faces.npz).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Substitui cadastros que já existirem no SQLite.",
    )
    return p.parse_args()


def run(args: argparse.Namespace) -> int:
    if not args.npz.exists():
        print(f"[info] {args.npz} não existe -- nada para migrar")
        return 0

    try:
        data = np.load(args.npz, allow_pickle=False)
        names = list(data["names"].astype(str))
        embeddings = data["embeddings"]
    except Exception as e:
        print(f"[erro] não foi possível ler {args.npz}: {e}")
        return 1

    if not names:
        print(f"[info] {args.npz} está vazio -- nada para migrar")
        return 0

    print(f"[info] encontradas {len(names)} pessoa(s) em {args.npz}")
    init_db()

    inserted = 0
    skipped = 0
    overwritten = 0

    with session_scope() as session:
        repo = PessoaRepository(session)
        for name, emb in zip(names, embeddings):
            emb = np.ascontiguousarray(emb, dtype=np.float64)
            try:
                if args.overwrite:
                    existing = repo.find_by_name(name)
                    if existing is not None:
                        repo.update_embedding(name, emb)
                        overwritten += 1
                        print(f"  [upd] {name}")
                    else:
                        repo.add(name, emb)
                        inserted += 1
                        print(f"  [new] {name}")
                else:
                    repo.add(name, emb)
                    inserted += 1
                    print(f"  [new] {name}")
            except EntityAlreadyExistsError:
                skipped += 1
                print(f"  [skip] {name} (já existe -- use --overwrite para substituir)")

    print()
    print(f"[ok ] migração concluída: {inserted} novo(s), {overwritten} sobrescrito(s), {skipped} pulado(s)")
    print(f"       backend: SQLite em {DATA_DIR / 'camera_tcc.db'}")
    print(f"       o arquivo {args.npz} foi PRESERVADO (você pode renomear/excluir manualmente)")
    return 0


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
