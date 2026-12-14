import io
import json
import wave
import zlib
from pathlib import Path
import cv2
import numpy as np
import pytest
from PIL import Image

from app import create_app
from app.core.schemas import ModelArtifactMetadata
from app.models.db import db, User, DetectionRecord
from app.services.file_validation import validate_magic_bytes
from ml.image.preprocess import load_and_validate_rgb
from ml.video.preprocess import sample_uniform_frames
from ml.audio.preprocess import load_and_normalize_audio
from ml.image.predict import ImageAuthenticityPredictor
from ml.video.predict import VideoAuthenticityPredictor
from ml.audio.predict import AudioAuthenticityPredictor


@pytest.fixture
def client(tmp_path):
    db_file = tmp_path / "test_truthlens.db"
    app = create_app(
        {
            "TESTING": True,
            "WTF_CSRF_ENABLED": False,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{db_file}",
        }
    )
    with app.test_client() as client:
        yield client


def test_metadata_schema_rejects_inverted_labels():
    bad_meta = ModelArtifactMetadata(
        modality="image",
        model_name="bad_model",
        architecture="Test",
        class_to_idx={"MANIPULATED": 0, "AUTHENTIC": 1},  # Inverted!
        positive_class="MANIPULATED",
        decision_threshold=0.5,
        preprocessing={},
        validation_metrics={},
        test_metrics={},
        dataset_info={},
        limitations=[],
    )
    with pytest.raises(ValueError, match="Label mapping mismatch"):
        bad_meta.validate()


def test_magic_byte_validation_blocks_spoofed_files():
    fake_exe_as_png = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff"
    assert validate_magic_bytes(fake_exe_as_png, ".png") is False
    assert validate_magic_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", ".png") is True


def test_corrupt_image_and_silent_audio_rejected(tmp_path):
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"\x89PNG\r\n\x1a\nnot_a_real_image")
    with pytest.raises(ValueError):
        load_and_validate_rgb(bad_img)

    silent_wav = tmp_path / "silent.wav"
    with wave.open(str(silent_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(32000, dtype=np.int16).tobytes())
    with pytest.raises(ValueError, match="silent"):
        load_and_normalize_audio(silent_wav)


def test_end_to_end_predictors_on_valid_media(tmp_path):
    # 1. Valid PNG image
    img_path = tmp_path / "sample.png"
    arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path)
    img_res = ImageAuthenticityPredictor().predict(img_path)
    assert img_res.predicted_label in {"AUTHENTIC", "MANIPULATED"}
    assert 0.0 <= img_res.manipulation_score <= 1.0

    # 2. Valid short MP4 video (12 frames)
    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (96, 96))
    for _ in range(12):
        writer.write(np.random.randint(0, 255, (96, 96, 3), dtype=np.uint8))
    writer.release()
    frames, meta = sample_uniform_frames(vid_path, num_frames=10)
    assert len(frames) == 10
    vid_res = VideoAuthenticityPredictor().predict(vid_path)
    assert vid_res.predicted_label in {"AUTHENTIC", "MANIPULATED"}

    # 3. Valid non-silent WAV audio
    wav_path = tmp_path / "sample.wav"
    t = np.linspace(0, 2.0, 32000, endpoint=False)
    tone = (0.3 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(tone.tobytes())
    aud_res = AudioAuthenticityPredictor().predict(wav_path)
    assert aud_res.predicted_label in {"AUTHENTIC", "MANIPULATED"}


def test_auth_upload_and_user_isolation(client):
    # Register User A & login
    client.post("/register", data={"username": "alice", "email": "alice@test.com", "password": "Password123"})
    resp = client.post("/login", data={"username": "alice", "password": "Password123"}, follow_redirects=True)
    assert b"Analysis Overview" in resp.data

    # Invalid file upload rejected cleanly
    bad_resp = client.post(
        "/analyze/image",
        data={"media_file": (io.BytesIO(b"not_png_bytes"), "evil.png")},
        content_type="multipart/form-data",
    )
    assert bad_resp.status_code == 400

    # Valid PNG upload succeeds and persists record
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    ok_resp = client.post(
        "/analyze/image",
        data={"media_file": (buf, "valid.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert ok_resp.status_code == 200
    assert b"Detection Result" in ok_resp.data

    # Logout Alice, register & login Bob, verify Bob cannot access Alice's record #1
    client.post("/logout")
    client.post("/register", data={"username": "bob", "email": "bob@test.com", "password": "Password123"})
    client.post("/login", data={"username": "bob", "password": "Password123"})
    forbidden = client.get("/results/1")
    assert forbidden.status_code == 404

# === Stage 1 (A1) Image Preprocessing, Telemetry, Warning & Compatibility Tests ===

import torch
from torchvision import transforms
from ml.image.preprocess import (
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    extract_face_crop_with_metadata,
    preprocess_image_for_cnn,
    preprocess_rgb_with_metadata,
)


def _legacy_extract_crop(rgb_img: Image.Image, faces) -> Image.Image:
    """Exact pre-A1 reference implementation of extract_aspect_safe_face_crop."""
    rgb_np = np.asarray(rgb_img, dtype=np.uint8)
    h, w, _ = rgb_np.shape
    if (0.85 <= (w / max(h, 1)) <= 1.18) and max(h, w) <= 300:
        return rgb_img
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        side = min(min(h, w), int(1.45 * max(fw, fh)))
        cx, cy = x + fw // 2, y + fh // 2
        half = side // 2
        x1 = max(0, min(w - side, cx - half))
        y1 = max(0, min(h - side, cy - half))
        x2 = min(w, x1 + side)
        y2 = min(h, y1 + side)
        return Image.fromarray(rgb_np[y1:y2, x1:x2])
    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    return Image.fromarray(rgb_np[y1 : y1 + side, x1 : x1 + side])


def _legacy_tensor(rgb_img: Image.Image, faces) -> torch.Tensor:
    cropped = _legacy_extract_crop(rgb_img, faces)
    tf = transforms.Compose(
        [
            transforms.Resize(DEFAULT_IMAGE_SIZE, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return tf(cropped).unsqueeze(0)


def _make_deterministic_image(width: int, height: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr)


@pytest.mark.parametrize(
    "case_name, width, height, mocked_faces, exp_crop_mode, exp_face_det, exp_face_cnt, exp_unverified, exp_warn_sub",
    [
        ("square_224_no_haar", 224, 224, (), "full_square_retained", False, 0, True, "Unverified small square"),
        ("square_224_with_haar", 224, 224, np.array([[40, 40, 120, 120]]), "full_square_retained", True, 1, False, None),
        ("small_square_64", 64, 64, (), "full_square_retained", False, 0, True, "Unverified small square"),
        ("small_square_256", 256, 256, (), "full_square_retained", False, 0, True, "Unverified small square"),
        ("large_single_face", 640, 480, np.array([[180, 120, 140, 140]]), "haar_face_roi", True, 1, False, None),
        ("large_no_face_fallback", 640, 480, (), "unverified_center_crop", False, 0, True, "Unverified crop"),
        (
            "large_multi_face",
            800,
            600,
            np.array([[40, 40, 80, 80], [300, 150, 160, 160]]),
            "haar_face_roi",
            True,
            2,
            False,
            "Multiple faces detected (2)",
        ),
        ("boundary_top_left_face", 600, 400, np.array([[5, 10, 120, 120]]), "haar_face_roi", True, 1, False, None),
        ("boundary_bottom_right_face", 600, 400, np.array([[470, 270, 120, 120]]), "haar_face_roi", True, 1, False, None),
    ],
)
def test_a1_pixel_tensor_and_v2_prediction_equivalence(
    monkeypatch,
    tmp_path,
    case_name,
    width,
    height,
    mocked_faces,
    exp_crop_mode,
    exp_face_det,
    exp_face_cnt,
    exp_unverified,
    exp_warn_sub,
):
    rgb_img = _make_deterministic_image(width, height, seed=zlib.crc32(case_name.encode()) % 10000)
    img_path = tmp_path / f"{case_name}.png"
    rgb_img.save(img_path, format="PNG")

    monkeypatch.setattr("ml.image.preprocess._detect_frontal_faces", lambda gray: mocked_faces)

    # 1. Exact pixel equivalence
    legacy_crop = _legacy_extract_crop(rgb_img, mocked_faces)
    new_crop, telemetry = extract_face_crop_with_metadata(rgb_img, strict_face_required=False)
    assert np.array_equal(np.asarray(new_crop), np.asarray(legacy_crop))

    # 2. Exact tensor equivalence
    legacy_t = _legacy_tensor(rgb_img, mocked_faces)
    new_t, telemetry_t = preprocess_rgb_with_metadata(rgb_img, strict_face_required=False)
    wrapper_t = preprocess_image_for_cnn(img_path)
    assert torch.equal(new_t, legacy_t)
    assert torch.equal(wrapper_t, legacy_t)
    assert telemetry == telemetry_t

    # 3. Telemetry semantics
    assert telemetry["haar_detection_performed"] is True
    assert telemetry["haar_face_detected"] is exp_face_det
    assert telemetry["haar_face_count"] == exp_face_cnt
    assert telemetry["crop_mode"] == exp_crop_mode
    assert telemetry["accepted_unverified"] is exp_unverified
    if exp_warn_sub is None:
        assert telemetry["warnings"] == []
    else:
        assert any(exp_warn_sub in w for w in telemetry["warnings"])

    # 4. Exact v2 model prediction compatibility (score & label identical)
    predictor = ImageAuthenticityPredictor()
    with torch.no_grad():
        expected_score = round(float(torch.sigmoid(predictor.model(legacy_t).squeeze()).item()), 6)
    expected_label = "MANIPULATED" if expected_score >= predictor.threshold else "AUTHENTIC"

    res = predictor.predict(img_path)
    assert res.manipulation_score == expected_score
    assert res.predicted_label == expected_label
    assert res.decision_threshold == predictor.threshold
    assert res.processing_metadata["crop_mode"] == exp_crop_mode
    assert res.processing_metadata["haar_face_detected"] is exp_face_det
    assert res.processing_metadata["haar_face_count"] == exp_face_cnt
    assert res.processing_metadata["accepted_unverified"] is exp_unverified
    assert res.processing_metadata["warnings"] == telemetry["warnings"]
    for w in telemetry["warnings"]:
        assert w in res.limitations
    # Confirm JSON serializability
    roundtrip = json.loads(json.dumps(res.processing_metadata))
    assert roundtrip == res.processing_metadata


def test_a1_strict_mode_raises_value_error_on_haar_miss(monkeypatch, tmp_path):
    rgb_img = _make_deterministic_image(500, 400, seed=99)
    img_path = tmp_path / "strict_no_face.png"
    rgb_img.save(img_path, format="PNG")

    monkeypatch.setattr("ml.image.preprocess._detect_frontal_faces", lambda gray: ())

    with pytest.raises(ValueError, match="no_haar_face_rejected"):
        extract_face_crop_with_metadata(rgb_img, strict_face_required=True)

    strict_predictor = ImageAuthenticityPredictor(strict_face_required=True)
    with pytest.raises(ValueError, match="no_haar_face_rejected"):
        strict_predictor.predict(img_path)


def test_a1_result_template_warnings_visible_once_and_legacy_records_compatible(client, monkeypatch):
    client.post("/register", data={"username": "a1user", "email": "a1@test.com", "password": "Password123"})
    client.post("/login", data={"username": "a1user", "password": "Password123"})

    # 1. Larger faceless upload -> unverified center-crop warning rendered exactly once
    monkeypatch.setattr("ml.image.preprocess._detect_frontal_faces", lambda gray: ())
    buf1 = io.BytesIO()
    _make_deterministic_image(420, 360, seed=11).save(buf1, format="PNG")
    buf1.seek(0)
    resp1 = client.post(
        "/analyze/image",
        data={"media_file": (buf1, "faceless_large.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp1.status_code == 200
    html1 = resp1.data.decode("utf-8")
    assert "Preprocessing Warnings:" in html1
    assert html1.count("Unverified crop: OpenCV Haar frontal-face detector found 0 faces") == 1

    # 2. Larger multi-face upload -> multi-face warning rendered exactly once
    monkeypatch.setattr(
        "ml.image.preprocess._detect_frontal_faces",
        lambda gray: np.array([[20, 20, 80, 80], [200, 120, 120, 120]]),
    )
    buf2 = io.BytesIO()
    _make_deterministic_image(420, 360, seed=22).save(buf2, format="PNG")
    buf2.seek(0)
    resp2 = client.post(
        "/analyze/image",
        data={"media_file": (buf2, "multiface_large.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp2.status_code == 200
    html2 = resp2.data.decode("utf-8")
    assert "Preprocessing Warnings:" in html2
    assert html2.count("Multiple faces detected (2)") == 1

    # 3. Legacy DB record without new A1 metadata fields renders cleanly
    with client.application.app_context():
        user = User.query.filter_by(username="a1user").first()
        legacy_rec = DetectionRecord(
            user_id=user.id,
            modality="image",
            original_filename="legacy_old.jpg",
            predicted_label="AUTHENTIC",
            manipulation_score=0.123456,
            decision_threshold=0.46,
            model_name="image_mobilenet_v3_small_faces_v2",
            processing_metadata_json=json.dumps({"original_width": 224, "original_height": 224}),
        )
        db.session.add(legacy_rec)
        db.session.commit()
        legacy_id = legacy_rec.id

    resp_legacy = client.get(f"/results/{legacy_id}")
    assert resp_legacy.status_code == 200
    html_legacy = resp_legacy.data.decode("utf-8")
    assert "legacy_old.jpg" in html_legacy
    assert "original_width" in html_legacy
    assert "Preprocessing Warnings:" not in html_legacy
