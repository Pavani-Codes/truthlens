from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(
        db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    records = db.relationship(
        "DetectionRecord", backref="owner", lazy="dynamic", cascade="all, delete-orphan"
    )

    def set_password(self, raw_password: str) -> None:
        if len(raw_password) < 8:
            raise ValueError("Password must be at least 8 characters long.")
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)


class DetectionRecord(db.Model):
    __tablename__ = "detection_records"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer, db.ForeignKey("users.id"), nullable=False, index=True
    )
    modality = db.Column(db.String(16), nullable=False, index=True)  # image | video | audio
    original_filename = db.Column(db.String(255), nullable=False)
    predicted_label = db.Column(db.String(32), nullable=False)       # AUTHENTIC | MANIPULATED
    manipulation_score = db.Column(db.Float, nullable=False)
    decision_threshold = db.Column(db.Float, nullable=False)
    model_name = db.Column(db.String(128), nullable=False)
    processing_metadata_json = db.Column(db.Text, nullable=False, default="{}")
    created_at = db.Column(
        db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False, index=True
    )