import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from app.core.schemas import CANONICAL_CLASS_TO_IDX
from ml.common.reproducibility import seed_everything
from ml.common.metrics import compute_classification_metrics, find_optimal_threshold
from ml.image.preprocess import load_and_validate_rgb, get_cnn_transform, DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


class ImageSplitDataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_train: bool = False):
        self.paths = df["filepath"].tolist()
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.transform = get_cnn_transform(image_size=DEFAULT_IMAGE_SIZE, is_train=is_train)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = load_and_validate_rgb(Path(self.paths[idx]))
        return self.transform(img), torch.tensor(self.labels[idx], dtype=torch.float32)


def build_mobilenet_binary() -> nn.Module:
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    for idx, block in enumerate(model.features):
        if idx < 5:
            for p in block.parameters():
                p.requires_grad = False
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 1)
    return model


def _evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, scores = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device)).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            scores.append(probs)
            ys.append(y.numpy())
    return np.concatenate(ys).astype(int), np.concatenate(scores)


def train_mobilenet_image_model(
    splits_csv: Path = Path("datasets/image/splits.csv"),
    out_dir: Path = Path("saved_models/image_mobilenet"),
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 2e-4,
    seed: int = 42,
) -> None:
    seed_everything(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    df = pd.read_csv(splits_csv)
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    tr_loader = DataLoader(ImageSplitDataset(tr_df, is_train=True), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(ImageSplitDataset(va_df, is_train=False), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(ImageSplitDataset(te_df, is_train=False), batch_size=batch_size, shuffle=False)

    num_neg = float((tr_df["label"] == 0).sum())
    num_pos = float((tr_df["label"] == 1).sum())
    pos_weight = torch.tensor([num_neg / max(num_pos, 1.0)], dtype=torch.float32, device=device)

    model = build_mobilenet_binary().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)

    best_val_auc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in tr_loader:
            optimizer.zero_grad()
            logits = model(x.to(device)).squeeze(1)
            loss = criterion(logits, y.to(device))
            loss.backward()
            optimizer.step()

        y_va, s_va = _evaluate_loader(model, va_loader, device)
        val_m = compute_classification_metrics(y_va, s_va, threshold=0.65)
        print(f"Epoch {epoch}/{epochs} | Val AUC={val_m['roc_auc']:.4f} | Val Acc@0.65={val_m['accuracy']:.4f}")
        if val_m["roc_auc"] is not None and val_m["roc_auc"] > best_val_auc:
            best_val_auc = val_m["roc_auc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    y_va, s_va = _evaluate_loader(model, va_loader, device)
    best_thresh, best_val_bal_acc = find_optimal_threshold(
        y_va, s_va, min_thresh=0.30, max_thresh=0.80
    )
    val_metrics = compute_classification_metrics(y_va, s_va, threshold=best_thresh)

    y_te, s_te = _evaluate_loader(model, te_loader, device)
    test_metrics = compute_classification_metrics(y_te, s_te, threshold=best_thresh)

    torch.save(model.state_dict(), out_dir / "model.pt")
    metadata = {
        "modality": "image",
        "model_name": "image_mobilenet_v3_small_faces_v3",
        "architecture": "MobileNetV3-Small (224x224 face-crop, balanced loss + webcam augmentation)",
        "class_to_idx": CANONICAL_CLASS_TO_IDX,
        "positive_class": "MANIPULATED",
        "decision_threshold": best_thresh,
        "threshold_selection": {
            "method": "validation_balanced_accuracy",
            "min_threshold": 0.30,
            "max_threshold": 0.80,
            "validation_balanced_accuracy": best_val_bal_acc,
        },
        "preprocessing": {
            "image_size": list(DEFAULT_IMAGE_SIZE),
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "feature_type": "rgb_tensor",
        },
        "validation_metrics": {
            "accuracy": val_metrics["accuracy"],
            "f1_manipulated": val_metrics["f1_manipulated"],
            "roc_auc": val_metrics["roc_auc"],
        },
        "test_metrics": test_metrics,
        "dataset_info": {
            "source": "Thien0103/DeepFake_Extracted_Face_Images (768-image subset, 28.31 MB)",
            "task_scope": "Real vs. Deepfake/AI-generated human face detection",
            "train_count": int(len(tr_df)),
            "val_count": int(len(va_df)),
            "test_count": int(len(te_df)),
        },
        "limitations": [
            "Trained on 224x224 extracted human face crops; optimized for facial authenticity rather than non-face scenes.",
            "Sigmoid score is uncalibrated; interpret relative to the decision threshold.",
        ],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved MobileNetV3 v3 | Thresh={best_thresh} | Test AUC={test_metrics['roc_auc']:.4f} | Test Acc={test_metrics['accuracy']:.4f}")


if __name__ == "__main__":
    train_mobilenet_image_model()
