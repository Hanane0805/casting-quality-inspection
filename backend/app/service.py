"""Traitement d'une image : inférence, fichiers, base de données, MQTT."""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import DetectedDefect, Inspection
from .vision import REJET, Inspector

log = logging.getLogger("service")


class InspectionService:
    def __init__(self, settings, inspector: Inspector, session_factory, mqtt):
        self.s, self.inspector, self.session_factory, self.mqtt = settings, inspector, session_factory, mqtt
        self._last_batch_alert: float | None = None

    def process(self, db: Session, raw: bytes, bgr: np.ndarray, piece_id: str, batch_id: str,
                camera_id: str, source: str) -> Inspection:
        r = self.inspector.inspect(bgr)
        stem = uuid.uuid4().hex
        self.s.storage_dir.mkdir(parents=True, exist_ok=True)
        orig, annot, heat = (self.s.storage_dir / f"{stem}_{k}.jpg" for k in ("orig", "annot", "heat"))
        orig.write_bytes(raw)
        cv2.imwrite(str(annot), self.inspector.draw_annotated(bgr, r))
        cv2.imwrite(str(heat), self.inspector.draw_heatmap(bgr, r))
        insp = Inspection(
            piece_id=piece_id, batch_id=batch_id, camera_id=camera_id, auto_status=r.status,
            final_status=r.status, anomaly_score=r.score, yolo_max_conf=r.yolo_max,
            image_path=str(orig), annotated_path=str(annot), heatmap_path=str(heat),
            model_version=self.s.model_version, latency_ms=r.latency_ms, source=source,
            defects=[DetectedDefect(defect_type=d.defect_type, confidence=d.confidence, bbox=d.bbox)
                     for d in r.detections])
        db.add(insp)
        db.commit()
        self._publish(db, insp)
        return insp

    # ---- MQTT -------------------------------------------------------------------------------
    def _publish(self, db: Session, insp: Inspection) -> None:
        defects = [{"type": d.defect_type, "confidence": round(d.confidence, 3)} for d in insp.defects]
        self.mqtt.publish(self.s.topic_result, {
            "inspection_id": insp.id, "piece_id": insp.piece_id, "batch_id": insp.batch_id,
            "status": insp.auto_status, "score": round(insp.anomaly_score, 3), "defects": defects})
        if insp.auto_status == REJET:
            self.mqtt.publish(self.s.topic_alert, {
                "level": "critical", "reason": "Pièce rejetée", "inspection_id": insp.id,
                "piece_id": insp.piece_id, "batch_id": insp.batch_id,
                "score": round(insp.anomaly_score, 3), "defects": defects,
                "timestamp": insp.created_at.isoformat()})
        self._check_batch_alert(db, insp)

    def _check_batch_alert(self, db: Session, insp: Inspection) -> None:
        last = list(db.scalars(select(Inspection.auto_status).order_by(Inspection.id.desc())
                               .limit(self.s.batch_alert_window)))
        if len(last) < self.s.batch_alert_min:
            return
        rate = last.count(REJET) / len(last)
        now = time.monotonic()
        cooled = self._last_batch_alert is None or now - self._last_batch_alert > self.s.batch_alert_cooldown_s
        if rate > self.s.batch_alert_rate and cooled:
            self._last_batch_alert = now
            self.mqtt.publish(self.s.topic_alert, {
                "level": "warning", "reason": "Taux de rejets élevé",
                "batch_id": insp.batch_id, "rejets_sur_fenetre": last.count(REJET),
                "fenetre": len(last), "taux_pct": round(100 * rate, 1)})

    def handle_trigger(self, payload: dict) -> None:
        """Message line1/trigger : {"piece_id", "batch_id", "camera_id", "image_path"}."""
        path = Path(str(payload.get("image_path", ""))).resolve()
        demo = self.s.demo_dir.resolve()
        if not path.is_relative_to(demo) or not path.is_file():   # pas de lecture hors du dossier de démonstration
            log.warning("image_path refusé : %s", payload.get("image_path"))
            return
        raw = path.read_bytes()
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            log.warning("image illisible : %s", path)
            return
        with self.session_factory() as db:
            self.process(db, raw, bgr, str(payload.get("piece_id") or path.stem),
                         str(payload.get("batch_id") or "BATCH-MQTT"),
                         str(payload.get("camera_id") or "cam1"), "mqtt")
