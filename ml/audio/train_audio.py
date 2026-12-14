import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay

from app.core.schemas import CANONICAL_CLASS_TO_IDX, ModelArtifactMetadata
from ml.common.reproducibility import seed_everything
from ml.common.metrics import find_optimal_threshold, compute_classification_metrics
from ml.audio.dataset import prepare_audio_dataset
from ml.audio.preprocess import TARGET_SAMPLE_RATE, TARGET_DURATION_SEC


class AudioMelCNN(nn.Module):
    """Lightweight 2D-CNN operating on [B, 1, 64, 63] log-Mel spectrograms (~45k params)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x).flatten(1)
        return self.head(feat).squeeze(-1)


def train_and_compare_audio_models(epochs: int = 15, batch_size: int = 32) -> None:
    seed_everything(42)
    npz_path = Path("datasets/audio/features.npz")
    csv_path = Path("datasets/audio/splits.csv")
    if not npz_path.exists() or not csv_path.exists():
        prepare_audio_dataset()

    df = pd.read_csv(csv_path)
    data = np.load(npz_path)
    X_mfcc = data["X_mfcc"]
    X_mel = data["X_mel"]
    y = data["y"]

    tr_mask = (df["split"] == "train").to_numpy()
    va_mask = (df["split"] == "val").to_numpy()
    te_mask = (df["split"] == "test").to_numpy()

    # --- MODEL 1: MFCC + Delta Summary Baseline ---
    base_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]
    )
    base_clf.fit(X_mfcc[tr_mask], y[tr_mask])
    va_probs_base = base_clf.predict_proba(X_mfcc[va_mask])[:, 1]
    thresh_base, _ = find_optimal_threshold(y[va_mask], va_probs_base)
    val_base = compute_classification_metrics(y[va_mask], va_probs_base, threshold=thresh_base)
    test_base = compute_classification_metrics(
        y[te_mask], base_clf.predict_proba(X_mfcc[te_mask])[:, 1], threshold=thresh_base
    )

    base_dir = Path("saved_models/audio_baseline")
    base_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(base_clf, base_dir / "model.joblib")
    base_meta = ModelArtifactMetadata(
        modality="audio",
        model_name="audio_mfcc_logreg_v1",
        architecture="126-dim MFCC+Delta+Spectral Summary + LogisticRegression",
        class_to_idx=CANONICAL_CLASS_TO_IDX,
        positive_class="MANIPULATED",
        decision_threshold=thresh_base,
        preprocessing={"sample_rate": TARGET_SAMPLE_RATE, "duration_sec": TARGET_DURATION_SEC, "feature_type": "mfcc_summary"},
        validation_metrics={"accuracy": val_base["accuracy"], "f1_manipulated": val_base["f1_manipulated"], "roc_auc": val_base["roc_auc"]},
        test_metrics={
            "accuracy": test_base["accuracy"],
            "precision_manipulated": test_base["precision_manipulated"],
            "recall_manipulated": test_base["recall_manipulated"],
            "f1_manipulated": test_base["f1_manipulated"],
            "roc_auc": test_base["roc_auc"],
            "confusion_matrix": test_base["confusion_matrix"],
        },
        dataset_info={"source": "UncovAI/FOR-2sec 760-clip subset (LGPL-3.0)", "train_clips": int(tr_mask.sum()), "val_clips": int(va_mask.sum()), "test_clips": int(te_mask.sum())},
        limitations=[
            "Collapses temporal frame sequence into mean/std statistics.",
            "Trained on clean 2-second 16kHz studio/TTS clips; noisy telephony audio may degrade accuracy.",
            "Splits are at clip level (no speaker IDs in the data), so the same speaker or voice engine may appear in train and test; real-world accuracy on unseen speakers is likely lower.",
        ],
    )
    (base_dir / "metadata.json").write_text(json.dumps(base_meta.to_dict(), indent=2), encoding="utf-8")

    # --- MODEL 2: 2D-CNN on Time-Frequency Log-Mel Spectrograms ---
    device = torch.device("cpu")
    X_tr_t = torch.tensor(X_mel[tr_mask], dtype=torch.float32).unsqueeze(1)
    X_va_t = torch.tensor(X_mel[va_mask], dtype=torch.float32).unsqueeze(1)
    X_te_t = torch.tensor(X_mel[te_mask], dtype=torch.float32).unsqueeze(1)

    tr_loader = DataLoader(
        TensorDataset(X_tr_t, torch.tensor(y[tr_mask], dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
    )

    cnn = AudioMelCNN().to(device)
    optimizer = torch.optim.AdamW(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    cnn_dir = Path("saved_models/audio_cnn")
    cnn_dir.mkdir(parents=True, exist_ok=True)
    weights_path = cnn_dir / "model.pt"
    best_val_auc = -1.0
    history = {"train_loss": [], "val_auc": []}

    for epoch in range(1, epochs + 1):
        cnn.train()
        total_loss = 0.0
        for bx, by in tr_loader:
            optimizer.zero_grad()
            loss = criterion(cnn(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)

        cnn.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(cnn(X_va_t)).numpy()
        va_auc = compute_classification_metrics(y[va_mask], va_probs, threshold=0.5)["roc_auc"] or 0.0
        history["train_loss"].append(total_loss / len(tr_loader.dataset))
        history["val_auc"].append(va_auc)

        if va_auc > best_val_auc:
            best_val_auc = va_auc
            torch.save(cnn.state_dict(), weights_path)

    cnn.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    cnn.eval()
    with torch.no_grad():
        va_probs_cnn = torch.sigmoid(cnn(X_va_t)).numpy()
        te_probs_cnn = torch.sigmoid(cnn(X_te_t)).numpy()

    thresh_cnn, _ = find_optimal_threshold(y[va_mask], va_probs_cnn)
    val_cnn = compute_classification_metrics(y[va_mask], va_probs_cnn, threshold=thresh_cnn)
    test_cnn = compute_classification_metrics(y[te_mask], te_probs_cnn, threshold=thresh_cnn)

    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=np.array(test_cnn["confusion_matrix"]), display_labels=["AUTHENTIC", "MANIPULATED"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Audio Log-Mel 2D-CNN Confusion Matrix")
    fig.tight_layout()
    fig.savefig(cnn_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    cnn_meta = ModelArtifactMetadata(
        modality="audio",
        model_name="audio_logmel_cnn_v1",
        architecture="3-Layer 2D-CNN on [1, 64, 63] Log-Mel Spectrograms",
        class_to_idx=CANONICAL_CLASS_TO_IDX,
        positive_class="MANIPULATED",
        decision_threshold=thresh_cnn,
        preprocessing={"sample_rate": TARGET_SAMPLE_RATE, "duration_sec": TARGET_DURATION_SEC, "feature_type": "log_mel_2d"},
        validation_metrics={"accuracy": val_cnn["accuracy"], "f1_manipulated": val_cnn["f1_manipulated"], "roc_auc": val_cnn["roc_auc"]},
        test_metrics={
            "accuracy": test_cnn["accuracy"],
            "precision_manipulated": test_cnn["precision_manipulated"],
            "recall_manipulated": test_cnn["recall_manipulated"],
            "f1_manipulated": test_cnn["f1_manipulated"],
            "roc_auc": test_cnn["roc_auc"],
            "confusion_matrix": test_cnn["confusion_matrix"],
        },
        dataset_info={"source": "UncovAI/FOR-2sec 760-clip subset (LGPL-3.0)", "train_clips": int(tr_mask.sum()), "val_clips": int(va_mask.sum()), "test_clips": int(te_mask.sum())},
        limitations=[
            "Evaluates 2.0-second 16kHz normalized windows; uncalibrated sigmoid scores.",
            "Trained on Fake-or-Real TTS/human speech; unseen modern voice-cloning vocoders require retraining.",
            "Splits are at clip level (no speaker IDs in the data), so the same speaker or voice engine may appear in train and test; real-world accuracy on unseen speakers is likely lower.",
        ],
    )
    (cnn_dir / "metadata.json").write_text(json.dumps(cnn_meta.to_dict(), indent=2), encoding="utf-8")

    print("\n=== AUDIO BASELINE (MFCC + DELTA SUMMARY + LOGREG) ===")
    print(f"Threshold: {thresh_base:.2f} | Test Acc: {test_base['accuracy']:.4f} | Test F1: {test_base['f1_manipulated']:.4f} | Test AUC: {test_base['roc_auc']:.4f} | CM: {test_base['confusion_matrix']}")

    print("\n=== AUDIO UPGRADE (2D-CNN ON LOG-MEL SPECTROGRAMS) ===")
    print(f"Threshold: {thresh_cnn:.2f} | Test Acc: {test_cnn['accuracy']:.4f} | Test F1: {test_cnn['f1_manipulated']:.4f} | Test AUC: {test_cnn['roc_auc']:.4f} | CM: {test_cnn['confusion_matrix']}")


if __name__ == "__main__":
    train_and_compare_audio_models()