import json
from pathlib import Path
from typing import Dict, Any
from app.core.schemas import PredictionResult
from ml.image.predict import ImageAuthenticityPredictor
from ml.video.predict import VideoAuthenticityPredictor
from ml.audio.predict import AudioAuthenticityPredictor


class ModelRegistry:
    """Lazy-loading singleton registry for the three independent modality predictors."""

    def __init__(self, models_root: Path = Path("saved_models")):
        self.models_root = Path(models_root)
        self._predictors: Dict[str, Any] = {}

    def get_predictor(self, modality: str):
        if modality not in self._predictors:
            if modality == "image":
                self._predictors[modality] = ImageAuthenticityPredictor(
                    self.models_root / "image_mobilenet"
                )
            elif modality == "video":
                self._predictors[modality] = VideoAuthenticityPredictor(
                    self.models_root / "video_baseline"
                )
            elif modality == "audio":
                self._predictors[modality] = AudioAuthenticityPredictor(
                    self.models_root / "audio_cnn"
                )
            else:
                raise ValueError(f"Unsupported modality: {modality}")
        return self._predictors[modality]

    def analyze_file(self, modality: str, file_path: Path) -> PredictionResult:
        predictor = self.get_predictor(modality)
        return predictor.predict(file_path)

    def get_all_model_metadata(self) -> Dict[str, Dict[str, Any]]:
        mapping = {
            "image": self.models_root / "image_mobilenet" / "metadata.json",
            "video": self.models_root / "video_baseline" / "metadata.json",
            "audio": self.models_root / "audio_cnn" / "metadata.json",
        }
        info = {}
        for mod, meta_path in mapping.items():
            if meta_path.exists():
                info[mod] = json.loads(meta_path.read_text(encoding="utf-8"))
        return info


model_registry = ModelRegistry()