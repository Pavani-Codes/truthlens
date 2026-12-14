from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from app.core.schemas import CANONICAL_CLASS_TO_IDX
from ml.image.preprocess import SUPPORTED_IMAGE_EXTENSIONS, load_and_validate_rgb


def compute_dhash(rgb_img: Image.Image) -> str:
    """64-bit perceptual difference hash to group near-duplicate images across splits."""
    gray = np.asarray(rgb_img.resize((9, 8), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
    diff = gray[:, 1:] > gray[:, :-1]
    return np.packbits(diff.flatten()).tobytes().hex()


def build_and_save_image_splits(
    image_root: Path = Path("datasets/image"),
    output_csv: Path = Path("datasets/image/splits.csv"),
    seed: int = 42,
) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    for label_name, label_idx in CANONICAL_CLASS_TO_IDX.items():
        class_dir = image_root / label_name.lower()
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing directory: {class_dir}")
        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                rgb_img = load_and_validate_rgb(img_path)
                records.append(
                    {
                        "filepath": str(img_path.resolve()),
                        "label_name": label_name,
                        "label": label_idx,
                        "group_id": f"{label_name}_{compute_dhash(rgb_img)}",
                    }
                )

    df = pd.DataFrame(records)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df, df["label"], groups=df["group_id"]))

    splits = np.array(["train"] * len(df), dtype=object)
    splits[folds[0][1]] = "test"
    splits[folds[1][1]] = "val"
    df["split"] = splits

    tr_g = set(df[df["split"] == "train"]["group_id"])
    va_g = set(df[df["split"] == "val"]["group_id"])
    te_g = set(df[df["split"] == "test"]["group_id"])
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g)

    df.to_csv(output_csv, index=False)
    print(f"Saved perceptual-hash-grouped face splits ({len(df)} images):")
    print(df.groupby(["split", "label_name"]).size().unstack(fill_value=0))
    return df


if __name__ == "__main__":
    build_and_save_image_splits()