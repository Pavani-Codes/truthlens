import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from app.core.schemas import (
    CANONICAL_CLASS_TO_IDX,
    CANONICAL_IDX_TO_CLASS,
    PredictionResult,
)
from ml.image.preprocess import get_cnn_post_crop_transform, DEFAULT_IMAGE_SIZE
from ml.image.train_mobilenet import build_mobilenet_binary
from ml.video.preprocess import sample_uniform_frames


class VideoAuthenticityPredictor:
    """Video predictor: samples frames, filters to detected faces, and aggregates MobileNetV3 scores."""

    def __init__(
        self,
        artifact_dir: Path = Path("saved_models/video_baseline"),
        image_model_dir: Path = Path("saved_models/image_mobilenet"),
    ):
        self.artifact_dir = Path(artifact_dir)
        meta_path = self.artifact_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing video model metadata: {meta_path}")

        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.metadata.get("class_to_idx") != CANONICAL_CLASS_TO_IDX:
            raise ValueError("Video artifact class_to_idx does not match canonical schema.")

        self.threshold = float(self.metadata["decision_threshold"])
        self.num_frames = int(self.metadata["preprocessing"]["num_frames"])
        self.device = torch.device("cpu")
        self.transform = get_cnn_post_crop_transform(image_size=DEFAULT_IMAGE_SIZE, is_train=False)

        self.model = build_mobilenet_binary().to(self.device)
        state = torch.load(
            Path(image_model_dir) / "model.pt", map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state)
        self.model.eval()

    def predict(self, video_path: Path) -> PredictionResult:
        crops, vid_meta = sample_uniform_frames(video_path, num_frames=self.num_frames)
        face_flags = vid_meta.pop("face_flags", [True] * len(crops))
        face_crops = [c for c, ok in zip(crops, face_flags) if ok]
        if not face_crops:
            face_crops = crops

        tensors = [self.transform(Image.fromarray(crop)) for crop in face_crops]
        batch = torch.stack(tensors, dim=0).to(self.device)

        with torch.no_grad():
            frame_scores = torch.sigmoid(self.model(batch).squeeze(-1)).cpu().numpy()

        final_score = float(np.median(frame_scores))
        vid_meta["frame_score_min"] = round(float(np.min(frame_scores)), 4)
        vid_meta["frame_score_max"] = round(float(np.max(frame_scores)), 4)

        pred_idx = 1 if final_score >= self.threshold else 0
        return PredictionResult(
            modality="video",
            predicted_label=CANONICAL_IDX_TO_CLASS[pred_idx],
            manipulation_score=round(final_score, 6),
            decision_threshold=self.threshold,
            model_name=self.metadata["model_name"],
            is_calibrated=False,
            processing_metadata=vid_meta,
            limitations=self.metadata["limitations"],
        )
