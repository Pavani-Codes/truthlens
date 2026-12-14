import io
import json
import shutil
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download

REPO_ID = "Thien0103/DeepFake_Extracted_Face_Images"
PARQUET_REL = "data/train-00000-of-00001.parquet"
MAX_PER_CLASS = 500  # 1,000 balanced face images total


def extract_verified_faces() -> None:
    tmp_dir = Path("datasets/_tmp_parquet")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_pq = hf_hub_download(
        repo_id=REPO_ID,
        filename=PARQUET_REL,
        repo_type="dataset",
        local_dir=str(tmp_dir),
    )

    pf = pq.ParquetFile(local_pq)
    hf_meta_raw = pf.schema_arrow.metadata.get(b"huggingface", b"{}").decode("utf-8")
    hf_meta = json.loads(hf_meta_raw)
    label_names = (
        hf_meta.get("info", {})
        .get("features", {})
        .get("label", {})
        .get("names", [])
    )
    print("Verified HF ClassLabel names:", label_names)
    if not label_names or len(label_names) != 2:
        raise RuntimeError(f"Unexpected label metadata: {label_names}")

    # Map dataset label names explicitly to canonical folders
    idx_to_folder = {}
    for idx, name in enumerate(label_names):
        low = name.lower()
        if "real" in low or "auth" in low or "orig" in low:
            idx_to_folder[idx] = "authentic"
        elif "fake" in low or "deep" in low or "manip" in low or "synth" in low:
            idx_to_folder[idx] = "manipulated"
        else:
            raise RuntimeError(f"Unrecognized class label '{name}' at index {idx}")

    print("Verified index -> folder mapping:", idx_to_folder)

    for folder in ("authentic", "manipulated"):
        (Path("datasets/image") / folder).mkdir(parents=True, exist_ok=True)

    counts = {"authentic": 0, "manipulated": 0}
    sample_sizes = []

    for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
        img_col = batch.column("image").to_pylist()
        lbl_col = batch.column("label").to_pylist()
        for img_dict, lbl_idx in zip(img_col, lbl_col):
            folder = idx_to_folder[int(lbl_idx)]
            if counts[folder] >= MAX_PER_CLASS:
                continue
            raw_bytes = img_dict["bytes"]
            with Image.open(io.BytesIO(raw_bytes)) as im:
                rgb = im.convert("RGB")
                if len(sample_sizes) < 5:
                    sample_sizes.append(rgb.size)
                out_path = Path("datasets/image") / folder / f"face_{counts[folder]:04d}.jpg"
                rgb.save(out_path, format="JPEG", quality=95)
            counts[folder] += 1
        if all(v >= MAX_PER_CLASS for v in counts.values()):
            break

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Extracted counts: {counts} | Sample resolutions: {sample_sizes}")


if __name__ == "__main__":
    extract_verified_faces()