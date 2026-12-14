import json
from pathlib import Path
import torch

from app.core.schemas import (
    CANONICAL_CLASS_TO_IDX,
    CANONICAL_IDX_TO_CLASS,
    PredictionResult,
)
from ml.image.preprocess import (
    load_and_validate_rgb,
    preprocess_rgb_with_metadata,
)
from ml.image.train_mobilenet import build_mobilenet_binary


class ImageAuthenticityPredictor:
    """Inference wrapper for the MobileNetV3 face-authenticity model."""

    def __init__(
        self,
        artifact_dir: Path = Path("saved_models/image_mobilenet"),
        strict_face_required: bool = False,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.strict_face_required = bool(strict_face_required)
        meta_path = self.artifact_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing model metadata: {meta_path}")

        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.metadata.get("class_to_idx") != CANONICAL_CLASS_TO_IDX:
            raise ValueError("Artifact class_to_idx does not match canonical schema.")

        self.threshold = float(self.metadata["decision_threshold"])
        self.feature_type = self.metadata["preprocessing"]["feature_type"]
        self.image_size = tuple(self.metadata["preprocessing"]["image_size"])
        self.device = torch.device("cpu")

        if self.feature_type != "rgb_tensor":
            raise ValueError(f"Unsupported image feature_type: {self.feature_type}")
        self.model = build_mobilenet_binary().to(self.device)
        state = torch.load(
            self.artifact_dir / "model.pt", map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state)
        self.model.eval()

    def predict(self, image_path: Path) -> PredictionResult:
        rgb_img = load_and_validate_rgb(image_path)
        width, height = rgb_img.size

        tensor, crop_meta = preprocess_rgb_with_metadata(
            rgb_img,
            image_size=self.image_size,
            strict_face_required=self.strict_face_required,
        )
        tensor = tensor.to(self.device)
        with torch.no_grad():
            score = float(torch.sigmoid(self.model(tensor).squeeze()).item())

        warnings = [str(w) for w in crop_meta["warnings"]]
        processing_metadata = {
            "original_width": int(width),
            "original_height": int(height),
            "haar_detection_performed": bool(crop_meta["haar_detection_performed"]),
            "haar_face_detected": bool(crop_meta["haar_face_detected"]),
            "haar_face_count": int(crop_meta["haar_face_count"]),
            "crop_mode": str(crop_meta["crop_mode"]),
            "accepted_unverified": bool(crop_meta["accepted_unverified"]),
            "warnings": warnings,
        }

        limitations = list(self.metadata["limitations"])
        for w in warnings:
            if w not in limitations:
                limitations.append(w)

        pred_idx = 1 if score >= self.threshold else 0
        return PredictionResult(
            modality="image",
            predicted_label=CANONICAL_IDX_TO_CLASS[pred_idx],
            manipulation_score=round(score, 6),
            decision_threshold=self.threshold,
            model_name=self.metadata["model_name"],
            is_calibrated=False,
            processing_metadata=processing_metadata,
            limitations=limitations,
        )
