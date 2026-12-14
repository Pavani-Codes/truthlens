from dataclasses import dataclass, asdict
from typing import Dict, Any, List

CANONICAL_CLASS_TO_IDX = {"AUTHENTIC": 0, "MANIPULATED": 1}
CANONICAL_IDX_TO_CLASS = {0: "AUTHENTIC", 1: "MANIPULATED"}


@dataclass
class ModelArtifactMetadata:
    modality: str
    model_name: str
    architecture: str
    class_to_idx: Dict[str, int]
    positive_class: str
    decision_threshold: float
    preprocessing: Dict[str, Any]
    validation_metrics: Dict[str, Any]
    test_metrics: Dict[str, Any]
    dataset_info: Dict[str, Any]
    limitations: List[str]

    def validate(self) -> None:
        if self.class_to_idx != CANONICAL_CLASS_TO_IDX:
            raise ValueError(
                f"Label mapping mismatch: got {self.class_to_idx}, "
                f"expected {CANONICAL_CLASS_TO_IDX}"
            )
        if self.positive_class != "MANIPULATED":
            raise ValueError("positive_class must be 'MANIPULATED'")
        if not (0.0 < self.decision_threshold < 1.0):
            raise ValueError("decision_threshold must be strictly between 0 and 1")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass
class PredictionResult:
    modality: str
    predicted_label: str
    manipulation_score: float
    decision_threshold: float
    model_name: str
    is_calibrated: bool
    processing_metadata: Dict[str, Any]
    limitations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)