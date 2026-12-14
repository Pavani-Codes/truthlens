from pathlib import Path
from typing import Tuple
import numpy as np
import librosa
import soundfile as sf
import torch

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
TARGET_SAMPLE_RATE = 16000
TARGET_DURATION_SEC = 2.0
TARGET_NUM_SAMPLES = int(TARGET_SAMPLE_RATE * TARGET_DURATION_SEC)
MIN_DURATION_SEC = 0.3
SILENCE_RMS_THRESHOLD = 1e-4


def load_and_normalize_audio(audio_path: Path) -> Tuple[np.ndarray, dict]:
    """
    Validate audio integrity, reject silent or ultra-short clips,
    resample to 16kHz mono, and pad/center-crop to fixed 2.0s duration.
    """
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{path.suffix}'. Allowed: {sorted(SUPPORTED_AUDIO_EXTENSIONS)}"
        )

    try:
        if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
            y, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            if sr != TARGET_SAMPLE_RATE:
                y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
        else:
            y, sr = librosa.load(str(path), sr=TARGET_SAMPLE_RATE, mono=True)
    except Exception as exc:
        raise ValueError(f"Corrupted or unreadable audio file: {path.name} ({exc})") from exc

    if y is None or len(y) == 0:
        raise ValueError(f"Empty audio waveform in '{path.name}'.")

    orig_duration = float(len(y) / TARGET_SAMPLE_RATE)
    if orig_duration < MIN_DURATION_SEC:
        raise ValueError(
            f"Audio duration ({orig_duration:.2f}s) is shorter than minimum {MIN_DURATION_SEC}s."
        )

    rms = float(np.sqrt(np.mean(y**2)))
    if rms < SILENCE_RMS_THRESHOLD:
        raise ValueError(f"Audio file '{path.name}' is silent or near-silent (RMS={rms:.2e}).")

    # Peak-normalize amplitude safely
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak

    # Center-crop or zero-pad to exact TARGET_NUM_SAMPLES (32,000)
    if len(y) > TARGET_NUM_SAMPLES:
        start = (len(y) - TARGET_NUM_SAMPLES) // 2
        y = y[start : start + TARGET_NUM_SAMPLES]
    elif len(y) < TARGET_NUM_SAMPLES:
        pad_total = TARGET_NUM_SAMPLES - len(y)
        pad_left = pad_total // 2
        y = np.pad(y, (pad_left, pad_total - pad_left), mode="constant")

    warnings = []
    if orig_duration > TARGET_DURATION_SEC + 0.05:
        warnings.append(
            f"Only the central {TARGET_DURATION_SEC:.0f} seconds of this {orig_duration:.1f}s clip "
            "were analyzed; the rest of the audio was ignored."
        )
    elif orig_duration < TARGET_DURATION_SEC - 0.05:
        warnings.append(
            f"Clip is shorter than {TARGET_DURATION_SEC:.0f}s ({orig_duration:.1f}s); it was zero-padded."
        )

    meta = {
        "sample_rate": TARGET_SAMPLE_RATE,
        "original_duration_sec": round(orig_duration, 3),
        "analyzed_duration_sec": TARGET_DURATION_SEC,
        "rms_energy": round(rms, 5),
        "warnings": warnings,
    }
    return y.astype(np.float32), meta


def extract_mfcc_summary_features(y: np.ndarray) -> np.ndarray:
    """Baseline feature vector (126-dim): MFCC + Delta + Delta2 mean/std + spectral stats."""
    mfcc = librosa.feature.mfcc(y=y, sr=TARGET_SAMPLE_RATE, n_mfcc=20)
    delta1 = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    centroid = librosa.feature.spectral_centroid(y=y, sr=TARGET_SAMPLE_RATE)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=TARGET_SAMPLE_RATE)
    zcr = librosa.feature.zero_crossing_rate(y=y)

    feats = np.concatenate(
        [
            mfcc.mean(axis=1),
            mfcc.std(axis=1),
            delta1.mean(axis=1),
            delta1.std(axis=1),
            delta2.mean(axis=1),
            delta2.std(axis=1),
            [centroid.mean(), centroid.std(), rolloff.mean(), rolloff.std(), zcr.mean(), zcr.std()],
        ]
    )
    return feats.astype(np.float32)


def extract_log_mel_spectrogram(y: np.ndarray) -> np.ndarray:
    """2D time-frequency representation [64, 63] preserving temporal & harmonic structure."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=TARGET_SAMPLE_RATE, n_fft=1024, hop_length=512, n_mels=64
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # Per-utterance standardization
    mean = float(log_mel.mean())
    std = float(log_mel.std()) + 1e-6
    return ((log_mel - mean) / std).astype(np.float32)


def preprocess_audio_for_cnn(audio_path: Path) -> Tuple[torch.Tensor, dict]:
    y, meta = load_and_normalize_audio(audio_path)
    spec = extract_log_mel_spectrogram(y)
    # Shape: [1, 1, 64, 63]
    tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor, meta