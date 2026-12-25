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
    rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td class='num'><strong>{v}</strong></td></tr>"
        for k, v in s["defect_types"].items()
    ) or "<tr><td colspan='2' class='muted'>Aucun défaut localisé sur ce lot.</td></tr>"
    is_llm = source == "llm"
    label = "Rédigé par le LLM local (Ollama), chiffres contrôlés" if is_llm else "Modèle de texte déterministe (fallback)"
    badge_cls = "badge-ok" if is_llm else "badge-warn"
    rate = float(s["defect_rate_pct"])
    rate_cls = "crit" if rate >= 20 else ("warn" if rate >= 10 else "ok")
    stamp = datetime.now(timezone.utc).strftime("%d/%m/%Y à %H:%M UTC")
    return f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Rapport qualité — {html.escape(s['batch_id'])}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    background: #f1f5f9; color: #0f172a; margin: 0; padding: 24px 16px; line-height: 1.5;
  }}
  .sheet {{
    max-width: 820px; margin: 0 auto; background: #ffffff; border-radius: 14px;
    box-shadow: 0 12px 32px rgba(15, 23, 42, .08); overflow: hidden; border: 1px solid #e2e8f0;
  }}
  .hero {{
    background: linear-gradient(135deg, #0b1220 0%, #1e293b 70%, #0369a1 100%);
    color: #f8fafc; padding: 28px 32px; display: flex; justify-content: space-between;
    align-items: flex-start; gap: 16px; flex-wrap: wrap;
  }}
  .eyebrow {{ font-size: 11px; letter-spacing: .16em; text-transform: uppercase; color: #7dd3fc; font-weight: 700; }}
  .hero h1 {{ margin: 6px 0 4px; font-size: 26px; letter-spacing: -.015em; }}
  .hero .meta {{ font-size: 13px; color: #cbd5e1; }}
  .badge {{
    display: inline-block; padding: 5px 12px; border-radius: 999px; font-size: 11.5px;
    font-weight: 700; background: rgba(56, 189, 248, .18); color: #bae6fd; border: 1px solid rgba(56, 189, 248, .35);
  }}
  .badge-ok {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
  .body {{ padding: 28px 32px 32px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
  .kpi {{
    border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; background: #f8fafc;
    border-top: 3px solid #0284c7;
  }}
  .kpi.crit {{ border-top-color: #e11d48; }}
  .kpi.warn {{ border-top-color: #d97706; }}
  .kpi.ok {{ border-top-color: #059669; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: #64748b; font-weight: 600; }}
  .kpi .val {{ font-size: 24px; font-weight: 800; color: #0f172a; margin-top: 4px; }}
  h2 {{
    font-size: 15px; text-transform: uppercase; letter-spacing: .06em; color: #0f172a;
    margin: 22px 0 10px; padding-bottom: 6px; border-bottom: 2px solid #e2e8f0;
  }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0 4px; font-size: 13.5px; }}
  th {{ background: #f1f5f9; color: #334155; text-align: left; padding: 9px 12px; font-weight: 700; border-bottom: 2px solid #cbd5e1; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #e2e8f0; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .muted {{ color: #64748b; font-style: italic; }}
  .summary {{
    background: #f0f9ff; border: 1px solid #bae6fd; border-left: 4px solid #0284c7;
    border-radius: 10px; padding: 14px 18px; font-size: 14px; color: #0f172a;
  }}
  .footer {{
    margin-top: 24px; padding-top: 12px; border-top: 1px solid #e2e8f0;
    display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
    font-size: 12px; color: #64748b;
  }}
  @media (max-width: 640px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
  @media print {{ body {{ background: #fff; padding: 0; }} .sheet {{ box-shadow: none; border: none; }} }}
</style>
</head>
<body>
  <div class="sheet">
    <div class="hero">
      <div>
        <div class="eyebrow">Contrôle qualité · Fonderie IA</div>
        <h1>Lot {html.escape(s['batch_id'])}</h1>
        <div class="meta">Rapport généré le {stamp}</div>
      </div>
      <span class="badge">PatchCore + YOLO11</span>
    </div>
    <div class="body">
      <div class="kpis">
        <div class="kpi"><div class="lbl">Inspectées</div><div class="val">{s['total']}</div></div>
        <div class="kpi crit"><div class="lbl">Rejets</div><div class="val">{s['rejected']}</div></div>
        <div class="kpi {rate_cls}"><div class="lbl">Taux de rebut</div><div class="val">{s['defect_rate_pct']} %</div></div>
        <div class="kpi warn"><div class="lbl">À vérifier</div><div class="val">{s['to_check']}</div></div>
      </div>

      <h2>Indicateurs détaillés</h2>
      <table>
        <thead><tr><th>Indicateur</th><th class="num">Valeur</th></tr></thead>
        <tbody>
          <tr><td>Pièces inspectées</td><td class="num"><strong>{s['total']}</strong></td></tr>
          <tr><td>Pièces rejetées (décision finale)</td><td class="num"><strong>{s['rejected']}</strong></td></tr>
          <tr><td>Taux de rebut</td><td class="num"><strong>{s['defect_rate_pct']} %</strong></td></tr>
          <tr><td>Pièces signalées à vérifier</td><td class="num"><strong>{s['to_check']}</strong></td></tr>
          <tr><td>En attente de décision opérateur</td><td class="num"><strong>{s['pending']}</strong></td></tr>
          <tr><td>Décisions corrigées par l'opérateur</td><td class="num"><strong>{s['corrected']}</strong></td></tr>
        </tbody>
      </table>

      <h2>Défauts localisés par type (YOLO11)</h2>
      <table>
        <thead><tr><th>Type de défaut</th><th class="num">Occurrences</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>

      <h2>Commentaire de synthèse</h2>
      <div class="summary">{html.escape(summary)}</div>

      <div class="footer">
        <span class="badge {badge_cls}">{label}</span>
        <span>Les causes possibles évoquées constituent des hypothèses à vérifier sur ligne.</span>
      </div>
    </div>
  </div>
</body>
</html>"""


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
