"""Cálculo de métricas de precisão do reconhecimento facial -- TCC S3.6.3.

Convenções (em sistemas biométricos):

- **TP** (True Positive): pessoa cadastrada X foi corretamente identificada como X
- **TN** (True Negative): pessoa NAO cadastrada foi corretamente rejeitada
- **FP** (False Positive): pessoa não cadastrada foi incorretamente "reconhecida"
  como alguém OU pessoa cadastrada X foi reconhecida como Y
- **FN** (False Negative): pessoa cadastrada X foi marcada como "Desconhecido"

A partir desses 4 contadores derivamos:

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN)
- **FAR** (False Acceptance Rate) = FP / (FP + TN)  -> quantos estranhos passam
- **FRR** (False Rejection Rate) = FN / (FN + TP)  -> quantos legítimos sofrem
- **Precision** = TP / (TP + FP)
- **Recall** = TP / (TP + FN)
- **F1-Score** = 2 * P * R / (P + R)

Convenção do dataset (organização em pasta):

    dataset/
    +-- Alexssander/        <- imagens da pessoa cadastrada "Alexssander"
    |   +-- teste1.jpg
    |   +-- teste2.jpg
    +-- Lissandra/
    |   +-- teste1.jpg
    +-- _unknown/           <- pessoas que NAO devem ser reconhecidas
        +-- messi.jpg
        +-- desconhecido.jpg

O nome da subpasta é o "label esperado". `_unknown` (com underscore) é
o caso "deveria ser rejeitado".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.recognition import RecognitionPipeline, encode_image_file
from src.recognition.matcher import FaceMatcher

log = logging.getLogger(__name__)


UNKNOWN_FOLDER = "_unknown"  # nome reservado para imagens "não cadastradas"


@dataclass
class SamplePrediction:
    """Resultado de inferência sobre uma única imagem do dataset."""

    image_path: Path
    expected: Optional[str]   # nome esperado, ou None se devia ser rejeitada
    predicted: Optional[str]  # nome retornado pelo matcher, ou None
    distance: float
    classification: str       # "TP" | "TN" | "FP" | "FN" | "no_face"


@dataclass
class AccuracyReport:
    """Relatório agregado de acurácia."""

    total_samples: int = 0
    no_face: int = 0     # imagens onde nenhum rosto foi detectado
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0
    threshold: float = 0.6
    by_person: dict[str, dict[str, int]] = field(default_factory=dict)
    predictions: list[SamplePrediction] = field(default_factory=list)

    @property
    def evaluated(self) -> int:
        """Quantas imagens entraram nas contas (TP+TN+FP+FN)."""
        return self.tp + self.tn + self.fp + self.fn

    @property
    def accuracy(self) -> float:
        if self.evaluated == 0:
            return 0.0
        return (self.tp + self.tn) / self.evaluated

    @property
    def far(self) -> float:
        """False Acceptance Rate = FP / (FP + TN)."""
        denom = self.fp + self.tn
        return self.fp / denom if denom > 0 else 0.0

    @property
    def frr(self) -> float:
        """False Rejection Rate = FN / (FN + TP)."""
        denom = self.fn + self.tp
        return self.fn / denom if denom > 0 else 0.0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def classify_prediction(expected: Optional[str], predicted: Optional[str]) -> str:
    """Decide TP/TN/FP/FN dado o esperado e o obtido.

    Tabela:
        expected=X, predicted=X      -> TP   (certo)
        expected=X, predicted=Y!=X   -> FP   (confundiu)
        expected=X, predicted=None   -> FN   (deveria identificar)
        expected=None, predicted=X   -> FP   (estranho aceito)
        expected=None, predicted=None-> TN   (rejeição correta)
    """
    if expected is None and predicted is None:
        return "TN"
    if expected is None and predicted is not None:
        return "FP"
    if expected is not None and predicted is None:
        return "FN"
    if expected == predicted:
        return "TP"
    return "FP"


class AccuracyBenchmark:
    """Roda inferência em todas as imagens do dataset e agrega métricas.

    Uso típico:
        bench = AccuracyBenchmark(store, threshold=0.6)
        report = bench.run(Path("tests/datasets/accuracy"))
        print(f"Accuracy: {report.accuracy:.2%}, F1: {report.f1:.3f}")
    """

    SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(self, store, threshold: float = 0.6):
        self.store = store
        self.matcher = FaceMatcher(threshold=threshold)
        self.threshold = threshold
        self._known_embeddings, self._known_names = store.snapshot()

    def run(self, dataset_dir: Path) -> AccuracyReport:
        """Itera sobre o dataset e produz o relatório completo."""
        if not dataset_dir.exists():
            raise FileNotFoundError(f"dataset não encontrado em {dataset_dir}")

        report = AccuracyReport(threshold=self.threshold)
        for sub in sorted(dataset_dir.iterdir()):
            if not sub.is_dir():
                continue
            expected = None if sub.name == UNKNOWN_FOLDER else sub.name
            for img_path in sorted(sub.iterdir()):
                if img_path.suffix.lower() not in self.SUPPORTED_EXTS:
                    continue
                self._evaluate_one(img_path, expected, report)

        return report

    def _evaluate_one(
        self, image_path: Path, expected: Optional[str], report: AccuracyReport
    ) -> None:
        report.total_samples += 1

        embedding = encode_image_file(image_path)
        if embedding is None:
            report.no_face += 1
            log.warning("sem rosto detectado em %s -- pulando", image_path)
            return

        match = self.matcher.match(
            embedding, self._known_embeddings, self._known_names
        )
        predicted = match.name  # None se não reconhecido
        cls = classify_prediction(expected, predicted)

        # Atualiza contadores agregados
        if cls == "TP":
            report.tp += 1
        elif cls == "TN":
            report.tn += 1
        elif cls == "FP":
            report.fp += 1
        elif cls == "FN":
            report.fn += 1

        # Por pessoa
        key = expected or UNKNOWN_FOLDER
        bucket = report.by_person.setdefault(
            key, {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
        )
        bucket[cls] = bucket.get(cls, 0) + 1

        report.predictions.append(
            SamplePrediction(
                image_path=image_path,
                expected=expected,
                predicted=predicted,
                distance=match.distance,
                classification=cls,
            )
        )
