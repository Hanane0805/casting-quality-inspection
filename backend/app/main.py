"""API FastAPI du système d'inspection visuelle."""
from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import cv2
import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import reporting
from .config import get_settings
from .db import DetectedDefect, Inspection, QualityReport, Review, make_engine, make_session_factory
from .mqtt_client import MqttBridge
from .schemas import InspectionOut, ReportOut, ReportRequest, ReviewIn
from .service import InspectionService
from .vision import Inspector

logging.basicConfig(level=logging.INFO)
STATUSES = {"CONFORME", "A_VERIFIER", "REJET"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    engine = make_engine(s.database_url)
    sessions = make_session_factory(engine)
    inspector = None
    try:
        inspector = Inspector(s.models_dir, s.patchcore_backbone, s.patchcore_layers)
    except Exception:
        if s.require_models:
            raise
        logging.exception("Modèles non chargés : /api/v1/inspections répondra 503")
    mqtt = MqttBridge(s)
    service = InspectionService(s, inspector, sessions, mqtt) if inspector else None
    mqtt.on_trigger = service.handle_trigger if service else None
    mqtt.start()
    app.state.settings, app.state.sessions, app.state.service, app.state.mqtt = s, sessions, service, mqtt
    yield
    mqtt.stop()
    engine.dispose()


app = FastAPI(title="Inspection visuelle des pièces de fonderie", version="1.0.0", lifespan=lifespan)


def get_db():
    with app.state.sessions() as db:
        yield db


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = app.state.settings.api_key
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(401, "Clé API absente ou incorrecte (en-tête X-API-Key)")


@app.get("/health")
def health():
    ok_models = app.state.service is not None
    return {"status": "ok" if ok_models else "degraded", "models_loaded": ok_models,
            "mqtt": app.state.mqtt.enabled}


api = [Depends(require_key)]


@app.post("/api/v1/inspections", response_model=InspectionOut, dependencies=api)
def create_inspection(file: UploadFile = File(...), piece_id: str = Form(""), batch_id: str = Form(""),
                      camera_id: str = Form("cam1"), db: Session = Depends(get_db)):
    service: InspectionService | None = app.state.service
    if service is None:
        raise HTTPException(503, "Modèles non chargés")
    limit = app.state.settings.max_upload_mb * 1024 * 1024
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, f"Image trop grande (maximum {app.state.settings.max_upload_mb} Mo)")
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "Fichier illisible : image JPEG ou PNG attendue")
    stamp = datetime.now(timezone.utc)
    return service.process(db, raw, bgr, piece_id.strip() or f"PIECE-{stamp:%H%M%S%f}",
                           batch_id.strip() or f"BATCH-{stamp:%Y%m%d}", camera_id.strip() or "cam1", "api")


@app.get("/api/v1/inspections", response_model=list[InspectionOut], dependencies=api)
def list_inspections(batch_id: str | None = None, status: str | None = None,
                     pending_review: bool = False, limit: int = Query(50, ge=1, le=500),
                     offset: int = Query(0, ge=0), db: Session = Depends(get_db)):
    q = select(Inspection).order_by(Inspection.id.desc()).limit(limit).offset(offset)
    if batch_id:
        q = q.where(Inspection.batch_id == batch_id)
    if status:
        if status not in STATUSES:
            raise HTTPException(422, f"status doit être l'une de {sorted(STATUSES)}")
        q = q.where(Inspection.final_status == status)
    if pending_review:
        q = q.where(Inspection.auto_status == "A_VERIFIER", Inspection.id.not_in(select(Review.inspection_id)))
    return list(db.scalars(q))


def _get(db: Session, inspection_id: int) -> Inspection:
    insp = db.get(Inspection, inspection_id)
    if insp is None:
        raise HTTPException(404, "Inspection introuvable")
    return insp


@app.get("/api/v1/inspections/{inspection_id}", response_model=InspectionOut, dependencies=api)
def get_inspection(inspection_id: int, db: Session = Depends(get_db)):
    return _get(db, inspection_id)


@app.get("/api/v1/inspections/{inspection_id}/image", dependencies=api)
def get_image(inspection_id: int, kind: str = Query("annotated", pattern="^(original|annotated|heatmap)$"),
              db: Session = Depends(get_db)):
    insp = _get(db, inspection_id)
    path = {"original": insp.image_path, "annotated": insp.annotated_path, "heatmap": insp.heatmap_path}[kind]
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/v1/inspections/{inspection_id}/review", response_model=InspectionOut, dependencies=api)
def review_inspection(inspection_id: int, body: ReviewIn, db: Session = Depends(get_db)):
    insp = _get(db, inspection_id)
    insp.reviews.append(Review(reviewer=body.reviewer, decision=body.decision, comment=body.comment))
    insp.final_status = body.decision              # la décision automatique reste dans auto_status
    db.commit()
    return insp


@app.get("/api/v1/stats", dependencies=api)
def stats(batch_id: str | None = None, db: Session = Depends(get_db)):
    where = [Inspection.batch_id == batch_id] if batch_id else []
    rows = list(db.execute(select(Inspection.auto_status, Inspection.final_status, Inspection.latency_ms).where(*where)))
    total = len(rows)
    lat = sorted(r[2] for r in rows)
    pending = db.scalar(select(func.count()).select_from(Inspection).where(
        *where, Inspection.auto_status == "A_VERIFIER", Inspection.id.not_in(select(Review.inspection_id)))) or 0
    types = dict(db.execute(select(DetectedDefect.defect_type, func.count())
                            .join(Inspection, Inspection.id == DetectedDefect.inspection_id)
                            .where(*where).group_by(DetectedDefect.defect_type)).all())
    final_rej = sum(1 for r in rows if r[1] == "REJET")
    return {
        "batch_id": batch_id, "total": total,
        "auto": {k: sum(1 for r in rows if r[0] == k) for k in sorted(STATUSES)},
        "final": {k: sum(1 for r in rows if r[1] == k) for k in sorted(STATUSES)},
        "reject_rate_pct": round(100 * final_rej / total, 1) if total else 0.0,
        "pending_review": pending, "defect_types": types,
        "latency_ms_mean": round(sum(lat) / total, 1) if total else None,
        "latency_ms_p95": round(lat[min(int(0.95 * total), total - 1)], 1) if total else None,
    }


@app.post("/api/v1/reports", response_model=ReportOut, status_code=202, dependencies=api)
def create_report(body: ReportRequest, background: BackgroundTasks, db: Session = Depends(get_db)):
    report = QualityReport(batch_id=body.batch_id)
    db.add(report)
    db.commit()

    def job(report_id: int):
        with app.state.sessions() as session:
            reporting.generate_report(session, report_id, app.state.settings)

    background.add_task(job, report.id)
    return report


@app.get("/api/v1/reports", response_model=list[ReportOut], dependencies=api)
def list_reports(db: Session = Depends(get_db)):
    return list(db.scalars(select(QualityReport).order_by(QualityReport.id.desc()).limit(50)))


@app.get("/api/v1/reports/{report_id}", response_model=ReportOut, dependencies=api)
def get_report(report_id: int, db: Session = Depends(get_db)):
    report = db.get(QualityReport, report_id)
    if report is None:
        raise HTTPException(404, "Rapport introuvable")
    return report


@app.get("/api/v1/reports/{report_id}/html", dependencies=api)
def get_report_html(report_id: int, db: Session = Depends(get_db)):
    report = db.get(QualityReport, report_id)
    if report is None or not report.report_path:
        raise HTTPException(404, "Rapport non disponible")
    return FileResponse(report.report_path, media_type="text/html")
