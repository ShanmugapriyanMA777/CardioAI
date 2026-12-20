"""SQLAlchemy database models (SQLite default, PostgreSQL/Supabase ready via DATABASE_URL)."""
from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from src.utils import PROJECT_ROOT

DEFAULT_DB = f"sqlite:///{(PROJECT_ROOT / 'cardioai.db').as_posix()}"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


class UserRecord(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    full_name = Column(String(255), nullable=False, default="Researcher")
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False, default="researcher")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


class ECGAnalysisRecord(Base):
    __tablename__ = "ecg_analyses"

    id = Column(String(64), primary_key=True, index=True)
    filename = Column(String(255), nullable=True)
    source = Column(String(64), nullable=False, default="upload")
    user_email = Column(String(255), nullable=True)
    model_used = Column(String(100), nullable=False)
    sampling_rate_hz = Column(Float, nullable=False, default=100.0)
    duration_sec = Column(Float, nullable=False, default=10.0)
    signal_quality_score = Column(Float, nullable=False, default=0.0)
    signal_quality_status = Column(String(32), nullable=False, default="UNKNOWN")
    reliability_level = Column(String(32), nullable=False, default="LOW")
    abstained = Column(Boolean, nullable=False, default=False)
    predicted_labels_json = Column(Text, nullable=False, default="[]")
    result_json = Column(Text, nullable=False)
    raw_signal_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
