import json
import logging
from flask import Blueprint, render_template, redirect, url_for, flash, request, current_app, abort
from flask_login import login_required, current_user

from app.models.db import db, DetectionRecord
from app.services.file_validation import safe_temporary_upload
from app.services.inference_service import model_registry

logger = logging.getLogger("truthlens.inference")
main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    return redirect(url_for("auth.login"))


@main_bp.route("/dashboard")
@login_required
def dashboard():
    user_records = DetectionRecord.query.filter_by(user_id=current_user.id)
    total_count = user_records.count()
    image_count = user_records.filter_by(modality="image").count()
    video_count = user_records.filter_by(modality="video").count()
    audio_count = user_records.filter_by(modality="audio").count()
    recent = user_records.order_by(DetectionRecord.created_at.desc()).limit(8).all()

    return render_template(
        "dashboard.html",
        total_count=total_count,
        image_count=image_count,
        video_count=video_count,
        audio_count=audio_count,
        recent_records=recent,
    )


def _handle_modality_upload(modality: str, template_name: str):
    if request.method == "POST":
        uploaded = request.files.get("media_file")
        max_bytes = current_app.config["MAX_CONTENT_LENGTH"]

        try:
            with safe_temporary_upload(uploaded, modality=modality, max_bytes=max_bytes) as (
                temp_path,
                clean_name,
            ):
                result = model_registry.analyze_file(modality=modality, file_path=temp_path)

            record = DetectionRecord(
                user_id=current_user.id,
                modality=modality,
                original_filename=clean_name,
                predicted_label=result.predicted_label,
                manipulation_score=result.manipulation_score,
                decision_threshold=result.decision_threshold,
                model_name=result.model_name,
                processing_metadata_json=json.dumps(result.processing_metadata),
            )
            db.session.add(record)
            db.session.commit()
            logger.info(
                "user=%s modality=%s label=%s score=%.4f",
                current_user.id,
                modality,
                result.predicted_label,
                result.manipulation_score,
            )
            return redirect(url_for("main.result_detail", record_id=record.id))

        except ValueError as exc:
            flash(str(exc), "danger")
            return render_template(template_name), 400
        except Exception as exc:
            logger.exception("Inference failure for modality=%s", modality)
            flash("An unexpected error occurred while processing your file. Please try again.", "danger")
            return render_template(template_name), 500

    return render_template(template_name)


@main_bp.route("/analyze/image", methods=["GET", "POST"])
@login_required
def analyze_image():
    return _handle_modality_upload("image", "analyze_image.html")


@main_bp.route("/analyze/video", methods=["GET", "POST"])
@login_required
def analyze_video():
    return _handle_modality_upload("video", "analyze_video.html")


@main_bp.route("/analyze/audio", methods=["GET", "POST"])
@login_required
def analyze_audio():
    return _handle_modality_upload("audio", "analyze_audio.html")


@main_bp.route("/results/<int:record_id>")
@login_required
def result_detail(record_id: int):
    # Strict per-user isolation: prevents horizontal privilege escalation
    record = DetectionRecord.query.filter_by(
        id=record_id, user_id=current_user.id
    ).first()
    if record is None:
        abort(404)

    all_meta = model_registry.get_all_model_metadata()
    mod_meta = all_meta.get(record.modality, {})
    limitations = mod_meta.get("limitations", [])
    proc_meta = json.loads(record.processing_metadata_json or "{}")

    return render_template(
        "result.html",
        record=record,
        proc_meta=proc_meta,
        limitations=limitations,
    )


@main_bp.route("/history")
@login_required
def history():
    records = (
        DetectionRecord.query.filter_by(user_id=current_user.id)
        .order_by(DetectionRecord.created_at.desc())
        .all()
    )
    return render_template("history.html", records=records)


@main_bp.route("/models")
@login_required
def models_info():
    all_meta = model_registry.get_all_model_metadata()
    return render_template("models.html", models_meta=all_meta)