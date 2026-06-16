"""Testes da nova FaceStore (backed pelo SQLite via PessoaRepository).

Substitui o antigo `test_face_store.py` (que testava o backend NPZ).
Mantém os mesmos comportamentos públicos: add, remove, has, snapshot, etc.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.database import reset_engine_for_testing
from src.recognition.exceptions import (
    PersonAlreadyExistsError,
    PersonNotFoundError,
)
from src.recognition.store import FaceStore


@pytest.fixture(autouse=True)
def fresh_db():
    reset_engine_for_testing("sqlite:///:memory:")
    yield


def _emb(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(128, dtype=np.float64)


def test_empty_store():
    store = FaceStore()
    assert len(store) == 0
    assert store.names() == []
    embs, names = store.snapshot()
    assert embs.shape == (0, 128)
    assert names == []


def test_add_and_retrieve():
    store = FaceStore()
    store.add("Alice", _emb(1))
    assert len(store) == 1
    assert store.has("Alice")
    assert store.names() == ["Alice"]
    embs, names = store.snapshot()
    assert embs.shape == (1, 128)
    assert names == ["Alice"]


def test_persistence_within_same_engine():
    """Duas instâncias de FaceStore usam o mesmo engine -- uma vê o que a outra escreve."""
    store1 = FaceStore()
    store1.add("Alice", _emb(1))
    store1.add("Bob", _emb(2))

    store2 = FaceStore()
    assert len(store2) == 2
    assert set(store2.names()) == {"Alice", "Bob"}


def test_duplicate_name_raises():
    store = FaceStore()
    store.add("Alice", _emb(1))
    with pytest.raises(PersonAlreadyExistsError):
        store.add("Alice", _emb(2))


def test_overwrite_replaces_embedding():
    store = FaceStore()
    e1, e2 = _emb(1), _emb(2)
    store.add("Alice", e1)
    store.add("Alice", e2, overwrite=True)
    assert len(store) == 1
    embs, _ = store.snapshot()
    assert np.allclose(embs[0], e2)


def test_remove_existing():
    store = FaceStore()
    store.add("Alice", _emb(1))
    store.add("Bob", _emb(2))
    store.remove("Alice")
    assert len(store) == 1
    assert store.names() == ["Bob"]


def test_remove_nonexistent_raises():
    store = FaceStore()
    with pytest.raises(PersonNotFoundError):
        store.remove("Ghost")


def test_invalid_embedding_shape_raises():
    store = FaceStore()
    with pytest.raises(ValueError):
        store.add("Alice", np.zeros(64, dtype=np.float64))


def test_info_reports_correctly():
    store = FaceStore()
    info_empty = store.info()
    assert info_empty["count"] == 0

    store.add("Alice", _emb(1))
    info = store.info()
    assert info["count"] == 1
    assert "Alice" in info["names"]
    assert info["modified_at"] is not None
