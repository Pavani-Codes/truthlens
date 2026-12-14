import re
from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from app.core.schemas import CANONICAL_CLASS_TO_IDX
from ml.audio.preprocess import (
    SUPPORTED_AUDIO_EXTENSIONS,
    load_and_normalize_audio,
    extract_mfcc_summary_features,
    extract_log_mel_spectrogram,
)


def infer_audio_group_id(file_path: Path, label_name: str) -> str:
    """Strip FOR-2sec processing suffixes to extract original recording ID."""
    base = file_path.name.split(".")[0].lower()
    base = re.sub(r"[^a-z0-9_]", "", base)
    return f"{label_name}:{base}"


def prepare_audio_dataset(
    audio_root: Path = Path("datasets/audio"),
    out_dir: Path = Path("datasets/audio"),
    seed: int = 42,
) -> Path:
    records: List[Dict[str, object]] = []
    mfcc_list: List[np.ndarray] = []
    mel_list: List[np.ndarray] = []
    skipped = 0

    for label_name, label_idx in CANONICAL_CLASS_TO_IDX.items():
        class_dir = audio_root / label_name.lower()
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing audio directory: {class_dir}")

        for wav_path in sorted(class_dir.iterdir()):
            if wav_path.is_file() and wav_path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                try:
                    y, meta = load_and_normalize_audio(wav_path)
                    mfcc_list.append(extract_mfcc_summary_features(y))
                    mel_list.append(extract_log_mel_spectrogram(y))
                    records.append(
                        {
                            "filepath": str(wav_path.resolve()),
                            "filename": wav_path.name,
                            "label_name": label_name,
                            "label": label_idx,
                            "group_id": infer_audio_group_id(wav_path, label_name),
                            "rms_energy": meta["rms_energy"],
                        }
                    )
                except ValueError:
                    skipped += 1

    df = pd.DataFrame(records)
    X_mfcc = np.vstack(mfcc_list)
    X_mel = np.stack(mel_list, axis=0)  # [N, 64, 63]

    # 6-fold StratifiedGroupKFold: 4 folds train (~67%), 1 fold val (~16.5%), 1 fold test (~16.5%)
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df, df["label"], groups=df["group_id"]))

    splits = np.array(["train"] * len(df), dtype=object)
    splits[folds[0][1]] = "test"
    splits[folds[1][1]] = "val"
    df["split"] = splits

    tr_g = set(df[df["split"] == "train"]["group_id"])
    va_g = set(df[df["split"] == "val"]["group_id"])
    te_g = set(df[df["split"] == "test"]["group_id"])
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g)

    csv_path = out_dir / "splits.csv"
    npz_path = out_dir / "features.npz"
    df.to_csv(csv_path, index=False)
    np.savez_compressed(
        npz_path,
        X_mfcc=X_mfcc,
        X_mel=X_mel,
        y=df["label"].to_numpy(dtype=np.int64),
    )

    print(f"Saved audio splits ({len(df)} valid clips, {df['group_id'].nunique()} unique groups, skipped {skipped} silent/short):")
    print(df.groupby(["split", "label_name"]).size().unstack(fill_value=0))
    return npz_path


if __name__ == "__main__":
    prepare_audio_dataset()