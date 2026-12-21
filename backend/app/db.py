"""Tables PostgreSQL (SQLAlchemy 2)."""
import time
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

JSONType = JSON().with_variant(JSONB(), "postgresql")


def now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Inspection(Base):
    __tablename__ = "inspections"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    piece_id: Mapped[str] = mapped_column(String(100), index=True)
    batch_id: Mapped[str] = mapped_column(String(100), index=True)
    camera_id: Mapped[str] = mapped_column(String(50), default="cam1")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    auto_status: Mapped[str] = mapped_column(String(20))       # CONFORME / A_VERIFIER / REJET
    final_status: Mapped[str] = mapped_column(String(20))      # décision automatique ou de l'opérateur
    anomaly_score: Mapped[float] = mapped_column(Float)
    yolo_max_conf: Mapped[float] = mapped_column(Float, default=0.0)
    image_path: Mapped[str] = mapped_column(String(300))
    annotated_path: Mapped[str] = mapped_column(String(300))
    heatmap_path: Mapped[str] = mapped_column(String(300))
    model_version: Mapped[str] = mapped_column(String(100))
    latency_ms: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(20), default="api")
    defects: Mapped[list["DetectedDefect"]] = relationship(back_populates="inspection", cascade="all, delete-orphan")
    reviews: Mapped[list["Review"]] = relationship(back_populates="inspection", cascade="all, delete-orphan",
                                                   order_by="Review.id")


class DetectedDefect(Base):
    __tablename__ = "detected_defects"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id", ondelete="CASCADE"), index=True)
    defect_type: Mapped[str] = mapped_column(String(50))
    confidence: Mapped[float] = mapped_column(Float)
    bbox: Mapped[list] = mapped_column(JSONType)               # [x1, y1, x2, y2] en pixels
    model_source: Mapped[str] = mapped_column(String(30), default="yolo")
    inspection: Mapped[Inspection] = relationship(back_populates="defects")


class Review(Base):
    __tablename__ = "reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id", ondelete="CASCADE"), index=True)
    reviewer: Mapped[str] = mapped_column(String(100))
    decision: Mapped[str] = mapped_column(String(20))          # CONFORME ou REJET
    comment: Mapped[str] = mapped_column(Text, default="")
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    inspection: Mapped[Inspection] = relationship(back_populates="reviews")


class QualityReport(Base):
    __tablename__ = "quality_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    batch_id: Mapped[str] = mapped_column(String(100), index=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    status: Mapped[str] = mapped_column(String(20), default="pending")    # pending / done / error
    total_inspected: Mapped[int] = mapped_column(Integer, default=0)
    rejected_count: Mapped[int] = mapped_column(Integer, default=0)
    review_count: Mapped[int] = mapped_column(Integer, default=0)
    defect_rate: Mapped[float] = mapped_column(Float, default=0.0)
    llm_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary_source: Mapped[str | None] = mapped_column(String(20), nullable=True)   # llm / modele_fixe
    report_path: Mapped[str | None] = mapped_column(String(300), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


def make_engine(url: str, retries: int = 30):
    engine = create_engine(url, pool_pre_ping=True, future=True)
    for attempt in range(retries):                 # PostgreSQL peut démarrer après l'API
        try:
            with engine.connect():
                break
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2)
    Base.metadata.create_all(engine)
    return engine


def make_session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)
