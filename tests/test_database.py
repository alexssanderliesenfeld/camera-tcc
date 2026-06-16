"""Testes para a camada src/database/ -- usa SQLite em :memory:."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from src.database import (
    CameraRepository,
    EntityAlreadyExistsError,
    EntityNotFoundError,
    EventoRepository,
    PessoaRepository,
    bytes_to_embedding,
    embedding_to_bytes,
    reset_engine_for_testing,
    session_scope,
)


@pytest.fixture(autouse=True)
def fresh_db():
    """Cada teste roda com um banco SQLite em memória novinho."""
    reset_engine_for_testing("sqlite:///:memory:")
    yield


def _emb(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(128, dtype=np.float64)


# ----------------------- serialização -----------------------


def test_embedding_roundtrip():
    original = _emb(42)
    blob = embedding_to_bytes(original)
    assert len(blob) == 1024  # 128 * 8 bytes
    restored = bytes_to_embedding(blob)
    assert np.array_equal(original, restored)


def test_embedding_wrong_shape_raises():
    with pytest.raises(ValueError):
        embedding_to_bytes(np.zeros(64, dtype=np.float64))


def test_embedding_wrong_blob_size_raises():
    with pytest.raises(ValueError):
        bytes_to_embedding(b"\x00" * 100)


# ----------------------- PessoaRepository -----------------------


def test_add_and_find_pessoa():
    with session_scope() as session:
        repo = PessoaRepository(session)
        p = repo.add("Alice", _emb(1))
        assert p.id is not None
        assert p.nome == "Alice"

        found = repo.get_by_name("Alice")
        assert found.nome == "Alice"
        restored_emb = bytes_to_embedding(found.embedding)
        assert restored_emb.shape == (128,)


def test_duplicate_pessoa_raises():
    with session_scope() as session:
        repo = PessoaRepository(session)
        repo.add("Alice", _emb(1))
        with pytest.raises(EntityAlreadyExistsError):
            repo.add("Alice", _emb(2))


def test_get_by_name_not_found_raises():
    with session_scope() as session:
        repo = PessoaRepository(session)
        with pytest.raises(EntityNotFoundError):
            repo.get_by_name("Ghost")


def test_upsert_inserts_then_updates():
    with session_scope() as session:
        repo = PessoaRepository(session)
        e1, e2 = _emb(1), _emb(2)

        p1 = repo.upsert("Alice", e1)
        assert np.array_equal(bytes_to_embedding(p1.embedding), e1)

        p2 = repo.upsert("Alice", e2)
        assert p1.id == p2.id  # mesma linha
        assert np.array_equal(bytes_to_embedding(p2.embedding), e2)


def test_remove_pessoa():
    with session_scope() as session:
        repo = PessoaRepository(session)
        repo.add("Alice", _emb(1))
        repo.remove("Alice")
        assert repo.find_by_name("Alice") is None


def test_remove_nonexistent_raises():
    with session_scope() as session:
        repo = PessoaRepository(session)
        with pytest.raises(EntityNotFoundError):
            repo.remove("Ghost")


def test_snapshot_embeddings_returns_matrix():
    with session_scope() as session:
        repo = PessoaRepository(session)
        repo.add("Alice", _emb(1))
        repo.add("Bob", _emb(2))
        repo.add("Carol", _emb(3))
        embs, names = repo.snapshot_embeddings()
        assert embs.shape == (3, 128)
        assert sorted(names) == ["Alice", "Bob", "Carol"]


def test_snapshot_empty_returns_empty_matrix():
    with session_scope() as session:
        repo = PessoaRepository(session)
        embs, names = repo.snapshot_embeddings()
        assert embs.shape == (0, 128)
        assert names == []


# ----------------------- CameraRepository -----------------------


def test_add_camera():
    with session_scope() as session:
        repo = CameraRepository(session)
        c = repo.add(
            nome="entrada-principal",
            rtsp_url="rtsp://admin:senha@192.168.0.125:554/...",
            ip="192.168.0.125",
            local_instalacao="Recepção",
        )
        assert c.id is not None
        assert c.status == "ativa"


def test_duplicate_camera_raises():
    with session_scope() as session:
        repo = CameraRepository(session)
        repo.add("cam1", "rtsp://a")
        with pytest.raises(EntityAlreadyExistsError):
            repo.add("cam1", "rtsp://b")


# ----------------------- EventoRepository -----------------------


def test_record_evento_reconhecido():
    with session_scope() as session:
        prepo = PessoaRepository(session)
        crepo = CameraRepository(session)
        erepo = EventoRepository(session)

        alice = prepo.add("Alice", _emb(1))
        cam = crepo.add("cam1", "rtsp://x")
        e = erepo.record(
            status="reconhecido",
            pessoa_id=alice.id,
            camera_id=cam.id,
            confidence=0.85,
            snapshot_path="data/snapshots/x.jpg",
        )
        assert e.id is not None
        assert e.status == "reconhecido"
        assert e.confidence == 0.85


def test_record_evento_desconhecido_sem_pessoa():
    with session_scope() as session:
        crepo = CameraRepository(session)
        erepo = EventoRepository(session)
        cam = crepo.add("cam1", "rtsp://x")
        e = erepo.record(status="desconhecido", camera_id=cam.id)
        assert e.pessoa_id is None
        assert e.status == "desconhecido"


def test_record_invalid_status_raises():
    with session_scope() as session:
        erepo = EventoRepository(session)
        with pytest.raises(ValueError):
            erepo.record(status="invalido")


def test_list_recent_orders_by_data_hora_desc():
    with session_scope() as session:
        crepo = CameraRepository(session)
        erepo = EventoRepository(session)
        cam = crepo.add("cam1", "rtsp://x")

        # Insere com timestamps explícitos para teste determinístico.
        for i in range(5):
            erepo.record(
                status="desconhecido",
                camera_id=cam.id,
                data_hora=datetime(2026, 4, 28, 10, i, 0, tzinfo=timezone.utc),
            )

        recent = erepo.list_recent(limit=3)
        assert len(recent) == 3
        # Mais novos primeiro (i=4, 3, 2).
        assert recent[0].data_hora.minute == 4
        assert recent[1].data_hora.minute == 3
        assert recent[2].data_hora.minute == 2


def test_filter_by_pessoa():
    with session_scope() as session:
        prepo = PessoaRepository(session)
        crepo = CameraRepository(session)
        erepo = EventoRepository(session)
        alice = prepo.add("Alice", _emb(1))
        bob = prepo.add("Bob", _emb(2))
        cam = crepo.add("cam1", "rtsp://x")

        erepo.record(status="reconhecido", pessoa_id=alice.id, camera_id=cam.id)
        erepo.record(status="reconhecido", pessoa_id=bob.id, camera_id=cam.id)
        erepo.record(status="reconhecido", pessoa_id=alice.id, camera_id=cam.id)

        only_alice = erepo.list_recent(pessoa_id=alice.id)
        assert len(only_alice) == 2
        assert all(e.pessoa_id == alice.id for e in only_alice)


def test_count_eventos():
    with session_scope() as session:
        crepo = CameraRepository(session)
        erepo = EventoRepository(session)
        cam = crepo.add("cam1", "rtsp://x")
        for _ in range(7):
            erepo.record(status="desconhecido", camera_id=cam.id)
        assert erepo.count() == 7
