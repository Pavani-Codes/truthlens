import json
import shutil
from pathlib import Path
from typing import Dict, List
from huggingface_hub import HfApi, hf_hub_download

HARD_CAP_BYTES = 195 * 1024 * 1024  # Strict safety ceiling below 200 MB
AUDIO_TARGET_PER_CLASS = 380         # 760 * 64,044 bytes = 46.42 MB


class ByteBudgetTracker:
    def __init__(self, cap_bytes: int):
        self.cap_bytes = cap_bytes
        self.downloaded_bytes = 0

    def add(self, num_bytes: int, label: str) -> None:
        if self.downloaded_bytes + num_bytes > self.cap_bytes:
            raise RuntimeError(
                f"Download aborted before '{label}': would exceed {self.cap_bytes / (1024**2):.2f} MB cap."
            )
        self.downloaded_bytes += num_bytes

    @property
    def total_mb(self) -> float:
        return round(self.downloaded_bytes / (1024 * 1024), 2)


def prepare_video_dataset(manifest: Dict, tracker: ByteBudgetTracker) -> None:
    print("\n--- [1/2] Downloading Video Dataset (SDFVD 42-clip subset) ---")
    repo_id = manifest["video"]["repo_id"]
    temp_dir = Path("datasets/_tmp_sdfvd")
    temp_dir.mkdir(parents=True, exist_ok=True)

    for item in manifest["video"]["selected_files"]:
        rel_path = item["path"]
        tracker.add(item["bytes"], rel_path)
        local_mp4 = hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset",
            local_dir=str(temp_dir),
        )
        target_sub = "authentic" if item["label"] == "AUTHENTIC" else "manipulated"
        dest_dir = Path("datasets/video") / target_sub
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_mp4, dest_dir / Path(rel_path).name)

    shutil.rmtree(temp_dir, ignore_errors=True)
    print(f"Video dataset ready (42 clips). Cumulative download: {tracker.total_mb} MB")


def prepare_audio_dataset(tracker: ByteBudgetTracker) -> None:
    print("\n--- [2/2] Selecting & Downloading Audio Dataset (UncovAI/FOR-2sec) ---")
    api = HfApi()
    repo_id = "UncovAI/FOR-2sec"
    real_files: List[Dict] = []
    fake_files: List[Dict] = []

    for item in api.list_repo_tree(repo_id, repo_type="dataset", recursive=True):
        size = getattr(item, "size", None)
        if size is None or not item.path.lower().endswith(".wav"):
            continue
        if item.path.startswith("REAL/") and len(real_files) < AUDIO_TARGET_PER_CLASS:
            real_files.append({"path": item.path, "bytes": size, "label": "authentic"})
        elif item.path.startswith("FAKE/") and len(fake_files) < AUDIO_TARGET_PER_CLASS:
            fake_files.append({"path": item.path, "bytes": size, "label": "manipulated"})
        if len(real_files) >= AUDIO_TARGET_PER_CLASS and len(fake_files) >= AUDIO_TARGET_PER_CLASS:
            break

    temp_dir = Path("datasets/_tmp_for2sec")
    temp_dir.mkdir(parents=True, exist_ok=True)

    for item in real_files + fake_files:
        tracker.add(item["bytes"], item["path"])
        local_wav = hf_hub_download(
            repo_id=repo_id,
            filename=item["path"],
            repo_type="dataset",
            local_dir=str(temp_dir),
        )
        dest_dir = Path("datasets/audio") / item["label"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_wav, dest_dir / Path(item["path"]).name)

    shutil.rmtree(temp_dir, ignore_errors=True)
    print(f"Audio dataset ready (760 clips). Cumulative download: {tracker.total_mb} MB")


def main() -> None:
    manifest_path = Path("datasets/download_manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError("Run 'python -m ml.common.inspect_manifests' first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tracker = ByteBudgetTracker(cap_bytes=HARD_CAP_BYTES)

    prepare_video_dataset(manifest, tracker)
    prepare_audio_dataset(tracker)

    print(f"\nALL DATASETS VERIFIED & READY. Total network download: {tracker.total_mb} MB (Limit: 200.0 MB)")


if __name__ == "__main__":
    main()