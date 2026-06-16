"""Testes para src/security/crypto.py -- AES-256-GCM."""

from __future__ import annotations

import base64
import os

import pytest

from src.security.crypto import FieldEncryptor, get_encryptor, reset_encryptor_for_testing

TEST_KEY = b"a" * 32  # 32 bytes = AES-256


@pytest.fixture(autouse=True)
def isolate_singleton():
    """Garante que cada teste usa chave conhecida e não vaza estado."""
    reset_encryptor_for_testing(TEST_KEY)
    yield
    reset_encryptor_for_testing(None)


# ------------------------ FieldEncryptor ------------------------


def test_roundtrip_url_rtsp():
    enc = FieldEncryptor(TEST_KEY)
    url = "rtsp://admin:SenhaSecreta@192.168.0.125:554/cam/realmonitor?channel=1&subtype=0"
    assert enc.decrypt(enc.encrypt(url)) == url


def test_ciphertext_nao_contem_plaintext():
    enc = FieldEncryptor(TEST_KEY)
    url = "rtsp://admin:SenhaSecreta@192.168.0.125"
    ct = enc.encrypt(url)
    assert "SenhaSecreta" not in ct
    assert "admin" not in ct


def test_nonces_aleatorios_geram_tokens_diferentes():
    enc = FieldEncryptor(TEST_KEY)
    ct1 = enc.encrypt("mesmo texto")
    ct2 = enc.encrypt("mesmo texto")
    assert ct1 != ct2  # nonces diferentes -> tokens diferentes


def test_chave_invalida_levanta_value_error():
    with pytest.raises(ValueError, match="32 bytes"):
        FieldEncryptor(b"curta")


def test_ciphertext_adulterado_levanta_excecao():
    enc = FieldEncryptor(TEST_KEY)
    ct = enc.encrypt("segredo")
    data = bytearray(base64.b64decode(ct))
    data[-1] ^= 0xFF  # corrompe último byte
    adulterado = base64.b64encode(bytes(data)).decode()
    with pytest.raises(Exception):
        enc.decrypt(adulterado)


def test_unicode_roundtrip():
    enc = FieldEncryptor(TEST_KEY)
    texto = "rtsp://câmera-ação:ação@192.168.0.1"
    assert enc.decrypt(enc.encrypt(texto)) == texto


def test_token_e_base64_ascii():
    enc = FieldEncryptor(TEST_KEY)
    ct = enc.encrypt("qualquer texto")
    base64.b64decode(ct)  # não deve lançar


# ------------------------ singleton get_encryptor ------------------------


def test_singleton_retorna_mesma_instancia():
    enc1 = get_encryptor()
    enc2 = get_encryptor()
    assert enc1 is enc2


def test_singleton_consegue_roundtrip():
    enc = get_encryptor()
    url = "rtsp://admin:senha@10.0.0.1:554/stream"
    assert enc.decrypt(enc.encrypt(url)) == url


def test_sem_chave_no_env_levanta_runtime_error(monkeypatch):
    reset_encryptor_for_testing(None)
    monkeypatch.delenv("DB_ENCRYPTION_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DB_ENCRYPTION_KEY"):
        get_encryptor()


def test_chave_base64_invalida_levanta_runtime_error(monkeypatch):
    reset_encryptor_for_testing(None)
    monkeypatch.setenv("DB_ENCRYPTION_KEY", "!não-é-base64!!!")
    with pytest.raises(RuntimeError):
        get_encryptor()


def test_chave_tamanho_errado_levanta_runtime_error(monkeypatch):
    reset_encryptor_for_testing(None)
    # 16 bytes em base64 -- AES-128, não AES-256
    monkeypatch.setenv("DB_ENCRYPTION_KEY", base64.b64encode(b"x" * 16).decode())
    with pytest.raises(RuntimeError, match="32 bytes"):
        get_encryptor()
