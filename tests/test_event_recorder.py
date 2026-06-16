"""Testes para src/workers/event_recorder.py.

Foco: throttling correto, persistência no DB, geração de snapshots.
Não usa câmera -- gera frames numpy in-memory e simula RecognizedFace.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from src.database import (
    CameraRepository,
    EventoRepository,
    PessoaRepository,
    reset_engine_for_testing,
    session_scope,
)
from src.recognition.types import FaceLocation, Match, RecognizedFace
from src.workers.event_recorder import EventRecorder


@pytest.fixture(autouse=True)
def fresh_db():
    """Cada teste roda com SQLite :memory: e duas câmeras pré-cadastradas
    (ids 1 e 2). A FK eventos.camera_id -> cameras.id exige que existam."""
    reset_engine_for_testing("sqlite:///:memory:")
    with session_scope() as session:
        repo = CameraRepository(session)
        repo.add(nome="cam-test-1", rtsp_url="rtsp://t1")
        repo.add(nome="cam-test-2", rtsp_url="rtsp://t2")
    yield


def _emb(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(128, dtype=np.float64)


def _frame(value: int = 128) -> np.ndarray:
    """Frame BGR cinza-uniforme (grava como JPEG sem problema)."""
    return np.full((100, 100, 3), value, dtype=np.uint8)


def _face(name: str | None, *, distance: float = 0.4, bbox=(10, 90, 90, 10)) -> RecognizedFace:
    """Helper: cria um RecognizedFace para name (None = desconhecido)."""
    confidence = 1.0 - distance if name is not None else 0.0
    return RecognizedFace(
        location=FaceLocation(*bbox),
        embedding=_emb(0),
        match=Match(name=name, distance=distance, confidence=confidence),
    )


def _seed_pessoa(nome: str) -> int:
    with session_scope() as session:
        return PessoaRepository(session).add(nome, _emb(1)).id


def _count_eventos() -> int:
    with session_scope() as session:
        return EventoRepository(session).count()


# ------------------------ básico ------------------------


def test_empty_faces_records_nothing(tmp_path):
    rec = EventRecorder(tmp_path)
    ids = rec.maybe_record([], _frame(), camera_id=1)
    assert ids == []
    assert _count_eventos() == 0


def test_known_face_creates_event(tmp_path):
    pid = _seed_pessoa("Alice")
    rec = EventRecorder(tmp_path)
    ids = rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    assert len(ids) == 1
    assert _count_eventos() == 1
    with session_scope() as session:
        evento = EventoRepository(session).list_recent(limit=1)[0]
        assert evento.id == ids[0]
        assert evento.pessoa_id == pid
        assert evento.status == "reconhecido"
        assert evento.camera_id == 1


def test_unknown_face_creates_event_with_null_pessoa(tmp_path):
    rec = EventRecorder(tmp_path)
    ids = rec.maybe_record([_face(None)], _frame(), camera_id=1)
    assert len(ids) == 1
    with session_scope() as session:
        evs = EventoRepository(session).list_recent(limit=1)
        assert evs[0].pessoa_id is None
        assert evs[0].status == "desconhecido"


# ------------------------ throttling ------------------------


def test_known_throttle_blocks_repeat_within_window(tmp_path):
    _seed_pessoa("Alice")
    rec = EventRecorder(tmp_path, throttle_known_seconds=10.0)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)  # logo em seguida
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    assert _count_eventos() == 1
    assert rec.metrics()["events_throttled"] >= 2


def test_known_throttle_allows_after_window(tmp_path):
    _seed_pessoa("Alice")
    rec = EventRecorder(tmp_path, throttle_known_seconds=0.05)  # 50ms
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    time.sleep(0.1)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    assert _count_eventos() == 2


def test_throttle_per_camera_is_independent(tmp_path):
    _seed_pessoa("Alice")
    rec = EventRecorder(tmp_path, throttle_known_seconds=60.0)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=2)
    assert _count_eventos() == 2


def test_throttle_per_person_is_independent(tmp_path):
    _seed_pessoa("Alice")
    _seed_pessoa("Bob")
    rec = EventRecorder(tmp_path, throttle_known_seconds=60.0)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    rec.maybe_record([_face("Bob")], _frame(), camera_id=1)
    assert _count_eventos() == 2


def test_unknown_throttle_independent_from_known(tmp_path):
    _seed_pessoa("Alice")
    rec = EventRecorder(
        tmp_path, throttle_known_seconds=60.0, throttle_unknown_seconds=60.0
    )
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    rec.maybe_record([_face(None)], _frame(), camera_id=1)
    assert _count_eventos() == 2


def test_multiple_unknowns_in_same_frame_yield_one_event(tmp_path):
    """3 estranhos no mesmo frame = 1 evento de 'desconhecido'."""
    rec = EventRecorder(tmp_path, throttle_unknown_seconds=60.0)
    faces = [_face(None, bbox=(0, 30, 30, 0)), _face(None, bbox=(0, 60, 60, 30)),
             _face(None, bbox=(0, 90, 90, 60))]
    rec.maybe_record(faces, _frame(), camera_id=1)
    assert _count_eventos() == 1


def test_known_and_unknown_in_same_frame_yield_two_events(tmp_path):
    _seed_pessoa("Alice")
    rec = EventRecorder(tmp_path)
    rec.maybe_record(
        [_face("Alice"), _face(None)], _frame(), camera_id=1
    )
    assert _count_eventos() == 2


# ------------------------ snapshots ------------------------


def test_snapshot_saved_on_event(tmp_path):
    _seed_pessoa("Alice")
    rec = EventRecorder(tmp_path)
    rec.maybe_record([_face("Alice")], _frame(value=200), camera_id=1)
    snapshots = list(tmp_path.glob("evt_*.jpg"))
    assert len(snapshots) == 1
    assert snapshots[0].stat().st_size > 0
    # Confirma que é JPEG válido
    img = cv2.imread(str(snapshots[0]))
    assert img is not None
    assert img.shape == (100, 100, 3)


def test_no_snapshot_when_throttled(tmp_path):
    _seed_pessoa("Alice")
    rec = EventRecorder(tmp_path, throttle_known_seconds=60.0)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)  # throttled
    assert len(list(tmp_path.glob("evt_*.jpg"))) == 1


def test_save_snapshots_disabled(tmp_path):
    _seed_pessoa("Alice")
    rec = EventRecorder(tmp_path, save_snapshots=False)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)
    assert list(tmp_path.glob("*.jpg")) == []
    assert _count_eventos() == 1
    with session_scope() as session:
        ev = EventoRepository(session).list_recent(limit=1)[0]
        assert ev.snapshot_path is None


# ------------------------ metrics ------------------------


def test_metrics_updated(tmp_path):
    _seed_pessoa("Alice")
    rec = EventRecorder(tmp_path, throttle_known_seconds=60.0)
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)  # gravou
    rec.maybe_record([_face("Alice")], _frame(), camera_id=1)  # throttled
    rec.maybe_record([_face("Alice")], _frame(), camera_id=2)  # gravou (outra câmera)
    m = rec.metrics()
    assert m["events_recorded"] == 2
    assert m["events_throttled"] == 1
    assert m["snapshots_saved"] == 2  # um por chamada que gravou
