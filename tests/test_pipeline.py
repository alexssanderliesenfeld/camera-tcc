"""Testes para src/recognition/pipeline.py.

Testes que NAO usam câmera nem rosto real (puro comportamento do orquestrador).
Para validação ponta-a-ponta com rosto, usar `scripts/recognize_live.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.core.config import RecognitionSettings
from src.database import reset_engine_for_testing
from src.recognition.pipeline import RecognitionPipeline
from src.recognition.store import FaceStore


@pytest.fixture(autouse=True)
def fresh_db():
    """Cada teste roda com SQLite em memória limpo (não toca em data/camera_tcc.db)."""
    reset_engine_for_testing("sqlite:///:memory:")
    yield


def _blank_frame_bgr(h: int = 480, w: int = 640) -> np.ndarray:
    """Frame BGR preto -- não vai ter rostos detectáveis."""
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_blank_frame_returns_no_faces(tmp_path):
    store = FaceStore(tmp_path / "faces.npz")
    pipe = RecognitionPipeline(store, settings=RecognitionSettings(frame_skip=1))
    result = pipe.process(_blank_frame_bgr())
    assert result.skipped is False
    assert result.faces == []
    # Mesmo sem face, registramos timing da detecção.
    assert result.detection_ms >= 0
    assert result.processing_ms >= result.detection_ms


def test_frame_skip_alternates(tmp_path):
    store = FaceStore(tmp_path / "faces.npz")
    pipe = RecognitionPipeline(store, settings=RecognitionSettings(frame_skip=2))
    # frame_counter 1 -> processa, 2 -> pula, 3 -> processa, 4 -> pula
    r1 = pipe.process(_blank_frame_bgr())
    r2 = pipe.process(_blank_frame_bgr())
    r3 = pipe.process(_blank_frame_bgr())
    r4 = pipe.process(_blank_frame_bgr())
    assert r1.skipped is False
    assert r2.skipped is True
    assert r3.skipped is False
    assert r4.skipped is True


def test_frame_skip_one_means_no_skip(tmp_path):
    store = FaceStore(tmp_path / "faces.npz")
    pipe = RecognitionPipeline(store, settings=RecognitionSettings(frame_skip=1))
    for _ in range(5):
        assert pipe.process(_blank_frame_bgr()).skipped is False


def test_refresh_store_picks_up_changes(tmp_path):
    store = FaceStore(tmp_path / "faces.npz")
    pipe = RecognitionPipeline(store)
    assert pipe._known_embeddings.shape[0] == 0
    # Adiciona alguém depois do pipeline já criado.
    rng = np.random.default_rng(0)
    store.add("Alice", rng.random(128, dtype=np.float64))
    # Sem refresh, o pipeline ainda não vê.
    assert pipe._known_embeddings.shape[0] == 0
    pipe.refresh_store()
    assert pipe._known_embeddings.shape[0] == 1
    assert pipe._known_names == ["Alice"]
