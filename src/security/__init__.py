"""Módulo de segurança -- criptografia de campos sensíveis (TCC S3.6.6 #4)."""

from .crypto import FieldEncryptor, get_encryptor, reset_encryptor_for_testing

__all__ = ["FieldEncryptor", "get_encryptor", "reset_encryptor_for_testing"]
