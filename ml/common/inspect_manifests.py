import json
from pathlib import Path
from typing import Dict, List, Tuple
from huggingface_hub import HfApi

BUDGET_MB = {
    "video": 70.0,
    "audio": 50.0,
}
TOTAL_CAP_MB = 200.0


def bytes_to_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024 * 1024), 2)


def inspect_sdfvd(api: HfApi, max_bytes: int) -> Dict[str, object]:
    repo_id = "Hemgg/SDFVD-video-dataset"
    real_files: Dict[str, int] = {}
    fake_files: Dict[str, int] = {}

    for item in api.list_repo_tree(repo_id, repo_type="dataset", recursive=True):
        size = getattr(item, "size", None)
        if size is None or not item.path.lower().endswith(".mp4"):
            continue
        p = item.path
        if "real" in p.lower():
            real_files[p] = size
        elif "fake" in p.lower():
            fake_files[p] = size

    real_sorted = sorted(real_files.items(), key=lambda x: x[0])
    fake_sorted = sorted(fake_files.items(), key=lambda x: x[0])

    selected: List[Dict[str, object]] = []
    cum_bytes = 0
    for (r_path, r_size), (f_path, f_size) in zip(real_sorted, fake_sorted):
        pair_bytes = r_size + f_size
        if cum_bytes + pair_bytes > max_bytes:
            break
        selected.append({"path": r_path, "label": "AUTHENTIC", "bytes": r_size, "mb": bytes_to_mb(r_size)})
        selected.append({"path": f_path, "label": "MANIPULATED", "bytes": f_size, "mb": bytes_to_mb(f_size)})
        cum_bytes += pair_bytes

    return {
        "repo_id": repo_id,
        "available_real": len(real_sorted),
        "available_fake": len(fake_sorted),
        "selected_count": len(selected),
        "selected_files": selected,
        "total_bytes": cum_bytes,
        "total_mb": bytes_to_mb(cum_bytes),
    }


def inspect_audio(api: HfApi, max_bytes: int) -> Dict[str, object]:
    candidates = [
        "UncovAI/FOR-2sec",
        "garystafford/deepfake-audio-detection",
    ]
    report = {}
    for repo_id in candidates:
        try:
            tree_files = []
            total_repo_bytes = 0
            for item in api.list_repo_tree(repo_id, repo_type="dataset", recursive=True):
                size = getattr(item, "size", None)
                if size is not None:
                    tree_files.append({"path": item.path, "bytes": size, "mb": bytes_to_mb(size)})
                    total_repo_bytes += size
            report[repo_id] = {
                "file_count": len(tree_files),
                "total_repo_mb": bytes_to_mb(total_repo_bytes),
                "sample_files": tree_files[:10],
                "fits_under_cap": total_repo_bytes <= max_bytes,
            }
        except Exception as exc:
            report[repo_id] = {"error": str(exc)}
    return report


def main() -> None:
    api = HfApi()
    print("Querying Hugging Face Hub metadata (read-only, 0 media bytes downloaded)...\n")

    video_info = inspect_sdfvd(api, max_bytes=int(BUDGET_MB["video"] * 1024 * 1024))
    audio_info = inspect_audio(api, max_bytes=int(BUDGET_MB["audio"] * 1024 * 1024))

    manifest = {
        "video": video_info,
        "audio_candidates": audio_info,
    }

    out_path = Path("datasets/download_manifest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"1. Video ({video_info['repo_id']}): {video_info['selected_count']} clips selected = {video_info['total_mb']} MB (cap: {BUDGET_MB['video']} MB)")
    print("2. Audio repository shard inspection:")
    for repo, info in audio_info.items():
        print(f"   - {repo}: {info}")
    print(f"\nFull manifest saved to {out_path.resolve()}")


if __name__ == "__main__":
    main()