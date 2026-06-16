"""Exceções específicas da camada de captura."""


class CaptureError(RuntimeError):
    """Falha ao abrir, ler ou manter o stream de uma fonte de vídeo."""


class CaptureOpenTimeout(CaptureError):
    """A fonte foi aberta mas nenhum frame chegou no timeout."""
