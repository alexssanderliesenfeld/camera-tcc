"""Testes de integração da API REST (Módulo 5).

Usa o `TestClient` da FastAPI (que usa httpx por baixo). Cada teste
roda contra uma app nova com SQLite em :memory:.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.database import (
    CameraRepository,
    EventoRepository,
    PessoaRepository,
    reset_engine_for_testing,
    session_scope,
)


@pytest.fixture
def client() -> TestClient:
    """App nova com banco em memória + alguns dados de seed."""
    reset_engine_for_testing("sqlite:///:memory:")
    with session_scope() as session:
        prepo = PessoaRepository(session)
        crepo = CameraRepository(session)
        erepo = EventoRepository(session)

        rng = np.random.default_rng(0)
        alice = prepo.add("Alice", rng.random(128, dtype=np.float64))
        prepo.add("Bob", rng.random(128, dtype=np.float64))
        prepo.add("Old", rng.random(128, dtype=np.float64), ativo=False)

        cam1 = crepo.add(
            "cam-test-1", "rtsp://admin:senha@10.0.0.1:554/x", ip="10.0.0.1"
        )
        crepo.add(
            "cam-test-2", "rtsp://admin:senha@10.0.0.2:554/y", status="inativa"
        )

        # Alguns eventos
        erepo.record(status="reconhecido", pessoa_id=alice.id, camera_id=cam1.id, confidence=0.85)
        erepo.record(status="desconhecido", camera_id=cam1.id)

    app = create_app(init_database=False)  # já criamos o schema acima
    return TestClient(app)


# ---------------------------- health ----------------------------


def test_health_returns_ok(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["pessoas_carregadas"] == 3  # Alice, Bob, Old


def test_root_renders_dashboard(client):
    """Após o Módulo 6, a raiz é o dashboard HTML, não mais JSON."""
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    body = r.text
    assert "Dashboard" in body
    assert "Camera_TCC" in body


def test_swagger_docs_accessible(client):
    r = client.get("/docs")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


# ---------------------------- web (HTML) -- Módulo 6 ----------------------------


def test_login_page_renders(client):
    r = client.get("/login")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Entrar" in r.text


def test_pessoas_page_renders_with_data(client):
    r = client.get("/pessoas")
    assert r.status_code == 200
    assert "Alice" in r.text
    assert "Bob" in r.text


def test_cameras_page_renders_with_masked_url(client):
    r = client.get("/cameras")
    assert r.status_code == 200
    assert "cam-test-1" in r.text
    assert ":***@" in r.text  # senha sempre mascarada na UI


def test_eventos_page_renders(client):
    r = client.get("/eventos")
    assert r.status_code == 200
    assert "Eventos" in r.text


def test_partial_recent_events_renders(client):
    r = client.get("/partials/recent-events")
    assert r.status_code == 200
    # Tem que mencionar Alice (evento reconhecido) e Desconhecido
    assert "Alice" in r.text or "Desconhecido" in r.text


def test_vigilantes_page_starts_empty(client):
    r = client.get("/vigilantes")
    assert r.status_code == 200
    assert "Nenhum vigilante" in r.text or "vigilantes" in r.text.lower()


def test_create_and_list_vigilante_via_form(client):
    # POST como form, HTMLForms usa application/x-www-form-urlencoded
    r = client.post(
        "/vigilantes",
        data={"nome": "João Segurança", "email": "joao@x.com", "telefone": ""},
        follow_redirects=False,
    )
    assert r.status_code == 303  # See Other -> /vigilantes
    assert r.headers["location"] == "/vigilantes"
    # Confirma que apareceu na listagem
    r2 = client.get("/vigilantes")
    assert "João Segurança" in r2.text
    assert "joao@x.com" in r2.text


# ---------------------------- pessoas ----------------------------


def test_list_pessoas_only_active_by_default(client):
    r = client.get("/api/pessoas")
    assert r.status_code == 200
    body = r.json()
    names = sorted(p["nome"] for p in body)
    assert names == ["Alice", "Bob"]  # Old está inativo


def test_list_pessoas_include_inactive(client):
    r = client.get("/api/pessoas?only_active=false")
    body = r.json()
    assert {p["nome"] for p in body} == {"Alice", "Bob", "Old"}


def test_get_pessoa_by_id(client):
    list_resp = client.get("/api/pessoas").json()
    pid = list_resp[0]["id"]
    r = client.get(f"/api/pessoas/{pid}")
    assert r.status_code == 200
    assert r.json()["id"] == pid


def test_get_pessoa_404(client):
    r = client.get("/api/pessoas/99999")
    assert r.status_code == 404


def test_patch_pessoa_renames(client):
    pid = client.get("/api/pessoas").json()[0]["id"]
    r = client.patch(f"/api/pessoas/{pid}", json={"nome": "Alice Renomeada"})
    assert r.status_code == 200
    assert r.json()["nome"] == "Alice Renomeada"


def test_patch_pessoa_deactivate(client):
    pid = client.get("/api/pessoas").json()[0]["id"]
    r = client.patch(f"/api/pessoas/{pid}", json={"ativo": False})
    assert r.status_code == 200
    assert r.json()["ativo"] is False
    # Confirma sumiu da listagem default
    r2 = client.get("/api/pessoas")
    assert pid not in {p["id"] for p in r2.json()}


def test_delete_pessoa(client):
    pid = client.get("/api/pessoas").json()[0]["id"]
    r = client.delete(f"/api/pessoas/{pid}")
    assert r.status_code == 204
    assert client.get(f"/api/pessoas/{pid}").status_code == 404


# ---------------------------- cameras ----------------------------


def test_list_cameras_masks_password_by_default(client):
    r = client.get("/api/cameras?only_active=false")
    assert r.status_code == 200
    for c in r.json():
        assert ":***@" in c["rtsp_url"]
        assert "senha" not in c["rtsp_url"]


def test_list_cameras_show_secrets(client):
    r = client.get("/api/cameras?only_active=false&show_secrets=true")
    urls = [c["rtsp_url"] for c in r.json()]
    assert any("senha" in u for u in urls)


def test_create_camera(client):
    payload = {
        "nome": "cam-nova",
        "rtsp_url": "rtsp://admin:nova@192.168.1.50:554/x",
        "ip": "192.168.1.50",
        "local_instalacao": "Garagem",
    }
    r = client.post("/api/cameras", json=payload)
    assert r.status_code == 201
    body = r.json()
    assert body["nome"] == "cam-nova"
    assert body["rtsp_url"] == payload["rtsp_url"]  # 201 devolve URL completa


def test_create_duplicate_camera_409(client):
    r = client.post(
        "/api/cameras",
        json={"nome": "cam-test-1", "rtsp_url": "rtsp://x"},
    )
    assert r.status_code == 409


def test_patch_camera(client):
    cid = client.get("/api/cameras?only_active=false").json()[0]["id"]
    r = client.patch(f"/api/cameras/{cid}", json={"local_instalacao": "Novo lugar"})
    assert r.status_code == 200
    assert r.json()["local_instalacao"] == "Novo lugar"


def test_delete_camera(client):
    cid = client.get("/api/cameras?only_active=false").json()[0]["id"]
    r = client.delete(f"/api/cameras/{cid}")
    assert r.status_code == 204


# ---------------------------- eventos ----------------------------


def test_list_eventos_default(client):
    r = client.get("/api/eventos")
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 2
    statuses = {e["status"] for e in body}
    assert statuses == {"reconhecido", "desconhecido"}


def test_list_eventos_filter_by_pessoa(client):
    r = client.get("/api/eventos?pessoa=Alice")
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 1
    assert body[0]["pessoa_nome"] == "Alice"


def test_list_eventos_filter_by_status(client):
    r = client.get("/api/eventos?status=desconhecido")
    body = r.json()
    assert all(e["status"] == "desconhecido" for e in body)
    assert len(body) == 1


def test_list_eventos_filter_unknown_pessoa_404(client):
    r = client.get("/api/eventos?pessoa=Fantasma")
    assert r.status_code == 404


def test_get_evento_by_id(client):
    eid = client.get("/api/eventos").json()[0]["id"]
    r = client.get(f"/api/eventos/{eid}")
    assert r.status_code == 200
    assert r.json()["id"] == eid


# ---------------------------- stats ----------------------------


def test_stats_counts(client):
    r = client.get("/api/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["total_pessoas"] == 3
    assert body["pessoas_ativas"] == 2
    assert body["total_cameras"] == 2
    assert body["cameras_ativas"] == 1
    assert body["total_eventos"] == 2
    assert body["eventos_24h"] == 2
    assert body["eventos_reconhecidos_24h"] == 1
    assert body["eventos_desconhecidos_24h"] == 1
    assert body["ultimo_evento"] is not None


# ---------------------------- vigilantes (REST) ----------------------------


def test_vigilantes_starts_empty(client):
    r = client.get("/api/vigilantes")
    assert r.status_code == 200
    assert r.json() == []


def test_create_vigilante(client):
    payload = {"nome": "João", "email": "j@x.com", "telefone": "(45)9999-0000"}
    r = client.post("/api/vigilantes", json=payload)
    assert r.status_code == 201
    body = r.json()
    assert body["id"] > 0
    assert body["nome"] == "João"
    assert body["ativo"] is True


def test_create_vigilante_duplicate_email_409(client):
    payload = {"nome": "João", "email": "dup@x.com"}
    r = client.post("/api/vigilantes", json=payload)
    assert r.status_code == 201
    r2 = client.post("/api/vigilantes", json={"nome": "Outro", "email": "dup@x.com"})
    assert r2.status_code == 409


def test_patch_vigilante_deactivate(client):
    vid = client.post(
        "/api/vigilantes", json={"nome": "Maria", "email": "m@x.com"}
    ).json()["id"]
    r = client.patch(f"/api/vigilantes/{vid}", json={"ativo": False})
    assert r.status_code == 200
    assert r.json()["ativo"] is False


def test_delete_vigilante(client):
    vid = client.post(
        "/api/vigilantes", json={"nome": "Carlos"}
    ).json()["id"]
    r = client.delete(f"/api/vigilantes/{vid}")
    assert r.status_code == 204
    assert client.get(f"/api/vigilantes/{vid}").status_code == 404
