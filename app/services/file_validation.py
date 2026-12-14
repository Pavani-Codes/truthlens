import os
import uuid
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".webp"},
    "video": {".mp4", ".avi", ".mov", ".mkv", ".webm"},
    "audio": {".wav", ".flac", ".ogg", ".mp3"},
}

# Magic-byte header signatures to reject spoofed file extensions
MAGIC_SIGNATURES = {
    ".jpg": [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
    ".png": [b"\x89PNG\r\n\x1a\n"],
    ".webp": [b"RIFF"],
    ".wav": [b"RIFF"],
    ".flac": [b"fLaC"],
    ".ogg": [b"OggS"],
    ".mp3": [b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"],
    ".avi": [b"RIFF"],
    ".mkv": [b"\x1a\x45\xdf\xa3"],
    ".webm": [b"\x1a\x45\xdf\xa3"],
    ".mp4": [b"ftyp"],  # Appears at byte offset 4 in ISO BMFF containers
    ".mov": [b"ftyp", b"moov", b"mdat", b"wide"],
}


def validate_magic_bytes(header: bytes, ext: str) -> bool:
    if len(header) < 12:
        return False
    if ext in {".mp4", ".mov"}:
        return header[4:8] in MAGIC_SIGNATURES[ext]
    if ext == ".webp":
        return header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    if ext == ".wav":
        return header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    if ext == ".avi":
        return header[:4] == b"RIFF" and header[8:12] == b"AVI "
    return any(header.startswith(sig) for sig in MAGIC_SIGNATURES.get(ext, []))


@contextmanager
def safe_temporary_upload(
    file_storage: FileStorage, modality: str, max_bytes: int
) -> Iterator[tuple[Path, str]]:
    """
    Validate extension, file size, and magic bytes; write to an isolated
    UUID filename inside a temporary directory; guarantee cleanup on exit.
    """
    if modality not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unknown media modality: {modality}")

    if not file_storage or not file_storage.filename:
        raise ValueError("No file was selected for upload.")

    safe_display_name = secure_filename(file_storage.filename) or f"upload_{modality}"
    ext = Path(safe_display_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS[modality]:
        raise ValueError(
            f"Unsupported {modality} extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS[modality])}"
        )

    header = file_storage.stream.read(16)
    file_storage.stream.seek(0)
    if not validate_magic_bytes(header, ext):
        raise ValueError(
            f"File header bytes do not match claimed '{ext}' format."
        )

    with tempfile.TemporaryDirectory(prefix="truthlens_") as tmp_dir:
        temp_path = Path(tmp_dir) / f"{uuid.uuid4().hex}{ext}"
        file_storage.save(temp_path)

        size_bytes = temp_path.stat().st_size
        if size_bytes == 0:
            raise ValueError("Uploaded file is empty (0 bytes).")
        if size_bytes > max_bytes:
            raise ValueError(
                f"File exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)."
            )

        yield temp_path, safe_display_name