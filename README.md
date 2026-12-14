# TruthLens — Multimodal Media Authenticity & Deepfake Detection System

TruthLens is an end-to-end multimodal media forensics web application built with **Flask**, **PyTorch**, **Librosa**, **OpenCV**, and **scikit-learn**. Authenticated users can upload images, audio clips, and videos for per-modality authenticity inference (`AUTHENTIC` vs. `MANIPULATED`), inspect decision thresholds and model limitations, and track private detection history in SQLite.

---

## Model Architectures & Available Benchmark Results

All modalities use the canonical binary label contract (`{"AUTHENTIC": 0, "MANIPULATED": 1}`). Dataset splitting and threshold selection methods differ by modality; see the notes below. Reported results are limited to the stated datasets and evaluation procedures.

| Modality | Model Architecture | Dataset & Leakage Prevention | Reported ROC-AUC | Reported Accuracy | Decision Threshold |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Image** | `MobileNetV3-Small` (`224x224` RGB, blocks 0-4 frozen, face-ROI crop, balanced loss + blur/contrast augmentation) | `Thien0103/DeepFake_Extracted_Face_Images` (`768` faces; 64-bit perceptual `dHash` grouped) | **0.9791** | **92.90%** | `0.31` |
| **Audio** | 3-Layer 2D-CNN on `[1, 64, 63]` standardized Log-Mel Spectrograms (`16 kHz`, `2.0s`) | `UncovAI/FOR-2sec` (`760` clips; split at clip level by filename ID; no speaker IDs, so speaker overlap is possible) | **0.9682** | **94.49%** | `0.56` |
| **Video** | Image `MobileNetV3-Small` face model on 10 uniformly sampled Haar face crops, median frame score (no video-specific training) | `Hemgg/SDFVD-video-dataset` (`42` clips; `37` accepted, `5` rejected for no clear face) | **0.6491** | **59.46%** *(37 clips, not held-out)* | `0.65` *(manual)* |

---

## Security & Engineering Highlights

* **Upload Hardening (`app/services/file_validation.py`):** Validates extension allowlists, 16-byte magic-header signatures (`JPEG`, `PNG`, `WebP`, `WAV`, `FLAC`, `OGG`, `MP3`, `MP4`, `AVI`, `MKV`, `WebM`, `MOV`), and `MAX_CONTENT_LENGTH`; writes uploads to isolated UUID filenames inside `tempfile.TemporaryDirectory` with guaranteed cleanup.
* **Authentication & Access Control (`app/routes/`):** PBKDF2-SHA256 password hashing via Werkzeug, CSRF-protected forms (`Flask-WTF`), sanitized user-facing error flashes, and strict `user_id` ownership filtering on `/results/<id>` and `/history`.
* **Contract Validation & Tests (`tests/test_truthlens.py`):** Automated `pytest` suite covering inverted-label rejection, magic-byte spoofing defense, corrupt/silent media rejection, end-to-end predictor inference, and multi-user route isolation.

---

## Known Limitations

* **Uncalibrated Probabilities:** Output `manipulation_score` values are uncalibrated sigmoid/logistic scores and must be interpreted relative to each modality's `decision_threshold`, not as literal posterior probabilities.
* **Image Domain Scope:** `image_mobilenet_v3_small_faces_v3` is trained on `224x224` extracted human face crops from one dataset (`768` images); real phone and webcam photos can still be misjudged because of domain shift. On the test split the validation-selected `0.31` threshold falsely flagged 6 of 53 real faces and missed 5 of 102 fakes.
* **Audio Window & Codec Scope:** `audio_logmel_cnn_v1` evaluates a center-cropped/padded `2.0s` `16 kHz` mono window trained on Fake-or-Real speech clips; noisy telephony audio or newer neural voice-cloning vocoders require further evaluation.
* **Audio Speaker Overlap:** Splits are at clip level (no speaker IDs in the data), so the same speaker or voice engine may appear in train and test; real-world accuracy on unseen speakers is likely lower.
* **Experimental Video Pipeline:** video reuses the image face model on sampled frames (median score) and has no video-specific training. On 37 accepted SDFVD clips (all clips, not a held-out test) it reached 59.46% accuracy and 0.65 AUC at a manual `0.65` threshold, flagging 14 of 18 real clips as manipulated, so treat it as a demonstration of the pipeline, not a reliable detector. Videos where a face is found in fewer than half the sampled frames are rejected.

---

## Local Setup & Execution (Windows PowerShell)

1. Create and activate a virtual environment: `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1`
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and set a strong `SECRET_KEY` (generate one with `python -c "import secrets; print(secrets.token_hex(32))"`)
4. Run automated tests: `$env:NUMBA_DISABLE_JIT = "1"; python -m pytest -v`
5. Start the TruthLens server: `python run.py` and open http://127.0.0.1:5000

### Retraining (optional)

Datasets are not committed. To rebuild them and retrain:

* Video + audio data: `python -m ml.common.inspect_manifests` then `python -m ml.common.download_datasets`
* Image (face) data: `python -m ml.common.extract_face_parquet`, then `python -m ml.image.dataset`
* Train: `python -m ml.image.train_mobilenet`, `python -m ml.audio.train_audio`
* Video: no training (it reuses the image model)
