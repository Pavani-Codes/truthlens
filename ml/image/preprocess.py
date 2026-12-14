from pathlib import Path
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torchvision import transforms

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _detect_frontal_faces(gray: np.ndarray):
    """Run OpenCV Haar frontal-face detection (isolated helper for deterministic testing)."""
    return _FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48)
    )


def load_and_validate_rgb(image_path: Path, min_size: int = 16) -> Image.Image:
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension '{path.suffix}'.")

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size
            if width < min_size or height < min_size:
                raise ValueError(f"Image dimensions ({width}x{height}) below minimum {min_size}x{min_size}.")
            return rgb_img
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Corrupted or unreadable image file: {path.name}") from exc


def extract_face_crop_with_metadata(
    rgb_img: Image.Image, strict_face_required: bool = False
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Detect primary face with 45% square margin (1.45x box size) and return crop plus explicit Haar telemetry."""
    rgb_np = np.asarray(rgb_img, dtype=np.uint8)
    h, w, _ = rgb_np.shape
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
    faces = _detect_frontal_faces(gray)
    face_count = int(len(faces))
    face_detected = bool(face_count > 0)
    warnings: List[str] = []

    # Skip re-cropping if image is already a near-square close-up crop (<= 300px)
    if (0.85 <= (w / max(h, 1)) <= 1.18) and max(h, w) <= 300:
        accepted_unverified = not face_detected
        if not face_detected:
            warnings.append(
                "Unverified small square image: OpenCV Haar frontal-face detector found 0 faces; "
                "full image was retained without re-cropping."
            )
        elif face_count > 1:
            warnings.append(
                f"Multiple faces detected ({face_count}); small near-square image was retained in full."
            )
        telemetry: Dict[str, Any] = {
            "haar_detection_performed": True,
            "haar_face_detected": face_detected,
            "haar_face_count": face_count,
            "crop_mode": "full_square_retained",
            "accepted_unverified": accepted_unverified,
            "warnings": warnings,
        }
        return rgb_img, telemetry

    if face_count > 0:
        x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        x, y, fw, fh = int(x), int(y), int(fw), int(fh)
        side = min(min(h, w), int(1.45 * max(fw, fh)))
        cx, cy = x + fw // 2, y + fh // 2
        half = side // 2
        x1 = max(0, min(w - side, cx - half))
        y1 = max(0, min(h - side, cy - half))
        x2 = min(w, x1 + side)
        y2 = min(h, y1 + side)
        if side < 160:
            warnings.append(
                f"The detected face region is small ({side}px) and was enlarged to {DEFAULT_IMAGE_SIZE[0]}px; "
                "enlargement blur can push real photos toward MANIPULATED."
            )
        if face_count > 1:
            warnings.append(
                f"Multiple faces detected ({face_count}); authenticity score reflects only the largest detected face region."
            )
        telemetry = {
            "haar_detection_performed": True,
            "haar_face_detected": True,
            "haar_face_count": face_count,
            "crop_mode": "haar_face_roi",
            "accepted_unverified": False,
            "warnings": warnings,
        }
        return Image.fromarray(rgb_np[y1:y2, x1:x2]), telemetry

    if strict_face_required:
        raise ValueError(
            "No frontal face detected by OpenCV Haar cascade (crop_mode=no_haar_face_rejected). "
            "Upload a clearer front-facing portrait."
        )

    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    warnings.append(
        "Unverified crop: OpenCV Haar frontal-face detector found 0 faces; "
        "prediction was computed on a center square crop and may be unreliable if no face is centered."
    )
    telemetry = {
        "haar_detection_performed": True,
        "haar_face_detected": False,
        "haar_face_count": 0,
        "crop_mode": "unverified_center_crop",
        "accepted_unverified": True,
        "warnings": warnings,
    }
    return Image.fromarray(rgb_np[y1 : y1 + side, x1 : x1 + side]), telemetry


def extract_aspect_safe_face_crop(rgb_img: Image.Image) -> Image.Image:
    """Detect primary face with 45% square margin (1.45x box size); fallback to aspect-preserving center square crop."""
    cropped, _ = extract_face_crop_with_metadata(rgb_img, strict_face_required=False)
    return cropped


def get_cnn_post_crop_transform(
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE, is_train: bool = False
) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize(image_size, antialias=True),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.35),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_cnn_transform(
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE, is_train: bool = False
) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.Lambda(extract_aspect_safe_face_crop),
                transforms.Resize(image_size, antialias=True),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.20),
                transforms.RandomAutocontrast(p=0.30),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.35),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Lambda(extract_aspect_safe_face_crop),
            transforms.Resize(image_size, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_rgb_with_metadata(
    rgb_img: Image.Image,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    strict_face_required: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    cropped, telemetry = extract_face_crop_with_metadata(
        rgb_img, strict_face_required=strict_face_required
    )
    post_transform = get_cnn_post_crop_transform(image_size=image_size, is_train=False)
    return post_transform(cropped).unsqueeze(0), telemetry


def preprocess_image_with_metadata(
    image_path: Path,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    strict_face_required: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    rgb_img = load_and_validate_rgb(image_path)
    return preprocess_rgb_with_metadata(
        rgb_img, image_size=image_size, strict_face_required=strict_face_required
    )


def preprocess_image_for_cnn(
    image_path: Path, image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE
) -> torch.Tensor:
    tensor, _ = preprocess_image_with_metadata(
        image_path, image_size=image_size, strict_face_required=False
    )
    return tensor
