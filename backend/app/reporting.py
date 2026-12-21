"""Rapports qualité : chiffres calculés en SQL, texte rédigé par un LLM local puis contrôlé."""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .db import DetectedDefect, Inspection, QualityReport, Review

NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def batch_stats(db: Session, batch_id: str) -> dict:
    """Tous les chiffres du rapport viennent d'ici (jamais du LLM)."""
    base = Inspection.batch_id == batch_id
    total = db.scalar(select(func.count()).select_from(Inspection).where(base)) or 0
    rejected = db.scalar(select(func.count()).select_from(Inspection)
                         .where(base, Inspection.final_status == "REJET")) or 0
    to_check = db.scalar(select(func.count()).select_from(Inspection)
                         .where(base, Inspection.auto_status == "A_VERIFIER")) or 0
    reviewed_ids = select(Review.inspection_id)
    pending = db.scalar(select(func.count()).select_from(Inspection)
                        .where(base, Inspection.auto_status == "A_VERIFIER",
                               Inspection.id.not_in(reviewed_ids))) or 0
    corrected = 0                                      # décision de l'opérateur différente de l'automatique
    for insp in db.scalars(select(Inspection).where(base)):
        if insp.reviews and insp.reviews[-1].decision != insp.auto_status:
            corrected += 1
    types = dict(db.execute(
        select(DetectedDefect.defect_type, func.count())
        .join(Inspection, Inspection.id == DetectedDefect.inspection_id)
        .where(base).group_by(DetectedDefect.defect_type)
        .order_by(func.count().desc())).all())
    return {
        "batch_id": batch_id, "total": total, "rejected": rejected, "to_check": to_check,
        "pending": pending, "corrected": corrected,
        "defect_rate_pct": round(100 * rejected / total, 1) if total else 0.0,
        "defect_types": types,
    }


def fixed_summary(s: dict) -> str:
    if s["total"] == 0:
        return f"Aucune pièce n'a été inspectée pour le lot {s['batch_id']}."
    txt = (f"Le lot {s['batch_id']} compte {s['total']} pièces inspectées, dont {s['rejected']} rejetées "
           f"(taux de rebut {s['defect_rate_pct']} %). {s['to_check']} pièces ont été signalées à vérifier, "
           f"dont {s['pending']} en attente de décision de l'opérateur. "
           f"L'opérateur a corrigé {s['corrected']} décisions automatiques.")
    if s["defect_types"]:
        txt += " Défauts localisés : " + ", ".join(f"{k} ({v})" for k, v in s["defect_types"].items()) + "."
    return txt


def _allowed_numbers(s: dict) -> set[str]:
    values = [s["total"], s["rejected"], s["to_check"], s["pending"], s["corrected"], s["defect_rate_pct"],
              *s["defect_types"].values()]
    out: set[str] = set()
    for v in values:
        out.add(str(v).replace(",", "."))
        out.add(str(v).replace(".", ","))
        if isinstance(v, float) and v == int(v):
            out.add(str(int(v)))
    for token in NUMBER.findall(s["batch_id"]):        # numéros contenus dans le nom du lot
        out.add(token)
    return out


def numbers_are_consistent(text: str, s: dict) -> bool:
    allowed = _allowed_numbers(s)
    return all(n in allowed or n.replace(",", ".") in allowed for n in NUMBER.findall(text))


def llm_summary(s: dict, settings) -> str | None:
    prompt = (
        "Tu es un assistant qualité en fonderie. Rédige en français un résumé de 4 à 6 phrases, sans liste ni "
        "titre, à partir des seuls chiffres ci-dessous. N'invente aucun chiffre et n'en ajoute aucun. "
        "Présente les causes possibles comme des hypothèses et propose deux actions de contrôle.\n\n"
        f"Lot : {s['batch_id']}\nPièces inspectées : {s['total']}\nPièces rejetées : {s['rejected']}\n"
        f"Taux de rebut : {s['defect_rate_pct']} %\nPièces signalées à vérifier : {s['to_check']}\n"
        f"En attente de l'opérateur : {s['pending']}\nDécisions corrigées par l'opérateur : {s['corrected']}\n"
        f"Défauts localisés par type : {s['defect_types'] or 'aucun'}\n")
    try:
        r = httpx.post(f"{settings.ollama_url}/api/generate", timeout=settings.ollama_timeout_s,
                       json={"model": settings.ollama_model, "prompt": prompt, "stream": False,
                             "options": {"temperature": 0.2}})
        r.raise_for_status()
        return str(r.json().get("response", "")).strip() or None
    except Exception:
        return None


def render_html(s: dict, summary: str, source: str) -> str:
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in s["defect_types"].items()) \
        or "<tr><td colspan='2'>Aucun défaut localisé</td></tr>"
    label = "rédigé par le LLM local, chiffres contrôlés" if source == "llm" else "modèle de texte fixe"
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<title>Rapport qualité {html.escape(s['batch_id'])}</title>
<style>body{{font-family:Arial,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}td,th{{border:1px solid #ccc;padding:.4rem .6rem;text-align:left}}
.note{{color:#666;font-size:.85rem}}</style></head><body>
<h1>Rapport qualité : lot {html.escape(s['batch_id'])}</h1>
<p class="note">Généré le {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC</p>
<table><tr><th>Indicateur</th><th>Valeur</th></tr>
<tr><td>Pièces inspectées</td><td>{s['total']}</td></tr>
<tr><td>Pièces rejetées (décision finale)</td><td>{s['rejected']}</td></tr>
<tr><td>Taux de rebut</td><td>{s['defect_rate_pct']} %</td></tr>
<tr><td>Pièces signalées à vérifier</td><td>{s['to_check']}</td></tr>
<tr><td>Encore en attente de l'opérateur</td><td>{s['pending']}</td></tr>
<tr><td>Décisions corrigées par l'opérateur</td><td>{s['corrected']}</td></tr></table>
<h2>Défauts localisés par type</h2><table><tr><th>Type</th><th>Nombre</th></tr>{rows}</table>
<h2>Commentaire</h2><p>{html.escape(summary)}</p>
<p class="note">Commentaire : {label}. Les causes évoquées sont des hypothèses à vérifier.</p></body></html>"""


def generate_report(db: Session, report_id: int, settings) -> None:
    report = db.get(QualityReport, report_id)
    try:
        s = batch_stats(db, report.batch_id)
        text, source = fixed_summary(s), "modele_fixe"
        if s["total"] > 0:
            candidate = llm_summary(s, settings)
            if candidate and numbers_are_consistent(candidate, s):
                text, source = candidate, "llm"
        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        path = Path(settings.reports_dir) / f"rapport_{report_id}.html"
        path.write_text(render_html(s, text, source), encoding="utf-8")
        report.total_inspected, report.rejected_count = s["total"], s["rejected"]
        report.review_count, report.defect_rate = s["to_check"], s["defect_rate_pct"]
        report.llm_summary, report.summary_source = text, source
        report.report_path, report.status = str(path), "done"
    except Exception as exc:
        report.status, report.error = "error", str(exc)[:500]
    db.commit()
