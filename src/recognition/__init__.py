"""Camada de reconhecimento facial.

Pipeline geral (TCC S3.5.2):

    frame BGR
        -> cv2.cvtColor -> frame RGB
        -> FaceDetector (HOG) -> list[FaceLocation]
        -> FaceEncoder (dlib/ResNet) -> list[Embedding]
        -> FaceMatcher (distância euclidiana) -> Match
        -> RecognizedFace
"""

from __future__ import annotations

from .detector import FaceDetector
from .encoder import FaceEncoder
from .exceptions import (
    MultipleFacesError,
    NoFaceDetectedError,
    PersonAlreadyExistsError,
    PersonNotFoundError,
    RecognitionError,
)
from .matcher import FaceMatcher
from .pipeline import FrameResult, RecognitionPipeline, encode_image_file
from .store import FaceStore, default_store_path, load_default_store
from .types import DetectedFace, Embedding, FaceLocation, Match, RecognizedFace

__all__ = [
    # tipos
    "DetectedFace",
    "Embedding",
    "FaceLocation",
    "Match",
    "RecognizedFace",
    "FrameResult",
    # componentes
    "FaceDetector",
    "FaceEncoder",
    "FaceMatcher",
    "FaceStore",
    "RecognitionPipeline",
    # utilidades
    "encode_image_file",
    "default_store_path",
    "load_default_store",
    # exceções
    "RecognitionError",
    "NoFaceDetectedError",
    "MultipleFacesError",
    "PersonNotFoundError",
    "PersonAlreadyExistsError",
]
