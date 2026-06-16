"""Testes para src/recognition/matcher.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.recognition.matcher import FaceMatcher


def _emb(values: list[float]) -> np.ndarray:
    """Gera um embedding 128-D a partir de uma lista (preenche com zeros)."""
    arr = np.zeros(128, dtype=np.float64)
    arr[: len(values)] = values
    return arr


def test_empty_database_returns_unknown():
    matcher = FaceMatcher()
    result = matcher.match(_emb([1.0]), np.empty((0, 128)), [])
    assert result.name is None
    assert result.distance == float("inf")
    assert result.confidence == 0.0


def test_exact_match_returns_correct_name():
    matcher = FaceMatcher(threshold=0.6)
    db_embeddings = np.stack([_emb([0.5, 0.5]), _emb([1.0, 1.0])])
    db_names = ["Alice", "Bob"]
    query = _emb([1.0, 1.0])
    result = matcher.match(query, db_embeddings, db_names)
    assert result.name == "Bob"
    assert result.distance < 1e-6
    assert result.confidence > 0.99


def test_above_threshold_returns_unknown():
    matcher = FaceMatcher(threshold=0.3)
    db_embeddings = np.stack([_emb([0.0, 0.0])])
    db_names = ["Alice"]
    # Distância euclidiana = sqrt(0.5^2 + 0.5^2) ~= 0.707 > 0.3
    query = _emb([0.5, 0.5])
    result = matcher.match(query, db_embeddings, db_names)
    assert result.name is None
    assert result.distance > 0.3


def test_picks_closest_among_multiple():
    matcher = FaceMatcher(threshold=0.6)
    db_embeddings = np.stack([
        _emb([0.0, 0.0]),  # Alice
        _emb([0.1, 0.1]),  # Bob - mais perto do query
        _emb([1.0, 1.0]),  # Carol
    ])
    db_names = ["Alice", "Bob", "Carol"]
    query = _emb([0.1, 0.1])  # idêntico ao Bob
    result = matcher.match(query, db_embeddings, db_names)
    assert result.name == "Bob"


def test_size_mismatch_raises():
    matcher = FaceMatcher()
    with pytest.raises(ValueError):
        matcher.match(
            _emb([1.0]),
            np.stack([_emb([0.0]), _emb([1.0])]),
            ["Alice"],  # 2 embeddings, 1 nome -> erro
        )


def test_invalid_threshold_raises():
    with pytest.raises(ValueError):
        FaceMatcher(threshold=0.0)
    with pytest.raises(ValueError):
        FaceMatcher(threshold=2.5)
