import json
from pathlib import Path
import joblib
import torch

from app.core.schemas import (
    CANONICAL_CLASS_TO_IDX,
    CANONICAL_IDX_TO_CLASS,
    PredictionResult,
)
from ml.audio.preprocess import (
    load_and_normalize_audio,
    extract_mfcc_summary_features,
    preprocess_audio_for_cnn,
)
from ml.audio.train_audio import AudioMelCNN


class AudioAuthenticityPredictor:
    """Dedicated audio inference wrapper supporting Log-Mel 2D-CNN or MFCC baseline."""

    def __init__(self, artifact_dir: Path = Path("saved_models/audio_cnn")):
        self.artifact_dir = Path(artifact_dir)
        meta_path = self.artifact_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing audio model metadata: {meta_path}")

        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.metadata.get("class_to_idx") != CANONICAL_CLASS_TO_IDX:
            raise ValueError("Audio artifact class_to_idx does not match canonical schema.")

        self.threshold = float(self.metadata["decision_threshold"])
        self.feature_type = self.metadata["preprocessing"]["feature_type"]
        self.device = torch.device("cpu")

        if self.feature_type == "log_mel_2d":
            self.model = AudioMelCNN().to(self.device)
            state = torch.load(
                self.artifact_dir / "model.pt", map_location=self.device, weights_only=True
            )
            self.model.load_state_dict(state)
            self.model.eval()
        else:
            self.model = joblib.load(self.artifact_dir / "model.joblib")

    def predict(self, audio_path: Path) -> PredictionResult:
        if self.feature_type == "log_mel_2d":
            tensor, aud_meta = preprocess_audio_for_cnn(audio_path)
            with torch.no_grad():
                score = float(torch.sigmoid(self.model(tensor.to(self.device)).squeeze()).item())
        else:
            y, aud_meta = load_and_normalize_audio(audio_path)
            feats = extract_mfcc_summary_features(y).reshape(1, -1)
            score = float(self.model.predict_proba(feats)[0, 1])

        pred_idx = 1 if score >= self.threshold else 0
        return PredictionResult(
            modality="audio",
            predicted_label=CANONICAL_IDX_TO_CLASS[pred_idx],
            manipulation_score=round(score, 6),
            decision_threshold=self.threshold,
            model_name=self.metadata["model_name"],
            is_calibrated=False,
            processing_metadata=aud_meta,
            limitations=self.metadata["limitations"],
        )