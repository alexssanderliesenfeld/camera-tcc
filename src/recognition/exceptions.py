"""Exceções específicas do reconhecimento facial."""


class RecognitionError(RuntimeError):
    """Erro genérico do pipeline de reconhecimento."""


class NoFaceDetectedError(RecognitionError):
    """Nenhum rosto encontrado na imagem fornecida."""


class MultipleFacesError(RecognitionError):
    """Mais de um rosto encontrado quando esperávamos exatamente um."""


class PersonNotFoundError(RecognitionError):
    """Pessoa solicitada não está no store."""


class PersonAlreadyExistsError(RecognitionError):
    """Tentativa de cadastrar nome que já existe no store."""
