from pathlib import Path
from typing import Tuple, List
import cv2
import numpy as np

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DEFAULT_NUM_FRAMES = 10
DEFAULT_FRAME_SIZE = (128, 128)

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _extract_face_or_center_crop(frame_rgb: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Detect largest frontal face ROI; fallback to center square crop. Returns (crop_rgb, face_detected)."""
    h, w, _ = frame_rgb.shape
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(64, 64))

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        side = min(min(h, w), int(1.45 * max(fw, fh)))
        cx, cy = x + fw // 2, y + fh // 2
        half = side // 2
        x1 = max(0, min(w - side, cx - half))
        y1 = max(0, min(h - side, cy - half))
        x2 = min(w, x1 + side)
        y2 = min(h, y1 + side)
        return frame_rgb[y1:y2, x1:x2], True

    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    return frame_rgb[y1 : y1 + side, x1 : x1 + side], False


def sample_uniform_frames(
    video_path: Path,
    num_frames: int = DEFAULT_NUM_FRAMES,
    min_valid_frames: int = 4,
) -> Tuple[List[np.ndarray], dict]:
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format '{path.suffix}'.")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Corrupted or unreadable video container: {path.name}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames < min_valid_frames:
        cap.release()
        raise ValueError(f"Insufficient frames ({total_frames}) in '{path.name}'.")

    indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
    crops: List[np.ndarray] = []
    face_flags: List[bool] = []
    face_hits = 0

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        crop, found = _extract_face_or_center_crop(frame_rgb)
        crops.append(crop)
        face_flags.append(bool(found))
        face_hits += int(found)

    cap.release()
    if len(crops) < min_valid_frames:
        raise ValueError(f"Decoded only {len(crops)} readable frames from '{path.name}'.")

    while len(crops) < num_frames:
        crops.append(crops[-1].copy())
        face_flags.append(face_flags[-1])

    face_rate = round(face_hits / num_frames, 2)
    if max(width, height) > 128 and face_rate < 0.5:
        raise ValueError(
            f"No clear human face was detected in this video (detected in {int(face_rate * 100)}% of frames). "
            "TruthLens video analysis requires a clear, front-facing person."
        )

    warnings = []
    if face_rate == 0.0:
        warnings.append(
            "No face was detected in any sampled frame; synthetic/small video evaluated on center crops."
        )
    elif face_rate < 0.8:
        warnings.append(
            f"A face was detected in {int(face_rate * 100)}% of sampled frames; only face-detected frames were scored."
        )

    meta = {
        "total_frames": total_frames,
        "sampled_frames": num_frames,
        "scored_face_frames": int(face_hits),
        "face_detection_rate": face_rate,
        "fps": round(fps, 2),
        "resolution": f"{width}x{height}",
        "face_flags": face_flags,
        "warnings": warnings,
    }
    return crops, meta
