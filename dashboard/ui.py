"""Styles et composants communs aux pages : CSS, en-tête, pastilles, cartes, graphiques Plotly."""
from __future__ import annotations

import html
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import api

LABELS = {"CONFORME": "Conforme", "A_VERIFIER": "À vérifier", "REJET": "Rejet"}
STATUS = {"CONFORME": "ok", "A_VERIFIER": "warn", "REJET": "crit"}       # tons CSS
COLORS = {"CONFORME": "#34d399", "A_VERIFIER": "#fbbf24", "REJET": "#fb7185"}   #couleurs des décisions
LIGHT = {"CONFORME": "#a7f3d0", "A_VERIFIER": "#fde68a", "REJET": "#fecdd3"}
MUTED, ACCENT, BG = "#94a3b8", "#38bdf8", "#0b1220"
ORDER = ("REJET", "A_VERIFIER", "CONFORME")

CSS = """
/* ---------- structure ---------- */
#stApp, [data-testid="stAppViewContainer"] {background: #0b1220;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMainBlockContainer"] {max-width: 1280px; padding: 1.5rem 2.25rem 3rem;}
[data-testid="stSidebar"] {background: #0a101c; border-right: 1px solid rgba(148,163,184,.14);}
[data-testid="stSidebarContent"] {padding-top: .7rem;}
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"], footer {display: none;}

/* ---------- barre latérale ---------- */
/* st.logo(size="large") ne réserve que 40 px de haut : la marque (format 2:1) est agrandie pour rester lisible. */
[data-testid="stSidebarHeader"] {height: auto !important; min-height: 6.6rem; padding-bottom: .4rem;}
[data-testid="stSidebarHeader"] > div:first-child {height: auto;}
[data-testid="stSidebarHeader"] > div:first-child > div {height: 6.25rem;}
[data-testid="stSidebarLogo"] {height: 6.25rem !important; width: auto !important; max-width: 100%;}
.qv-side {margin-top: 1.1rem; padding-top: .9rem; border-top: 1px solid rgba(148,163,184,.14); font-size: .82rem; color: #94a3b8;}

/* ---------- navigation ---------- */
[data-testid="stSidebarNav"] a {border-radius: 10px; font-weight: 500;}
[data-testid="stSidebarNav"] a:hover {background: rgba(56,189,248,.10); color: #e2e8f0;}
[data-testid="stSidebarNav"] a[aria-current="page"] {background: rgba(56,189,248,.15); color: #7dd3fc; font-weight: 650;}

/* ---------- en-tête de page ---------- */
.qv-header {display: flex; justify-content: space-between; align-items: flex-end; gap: .6rem 1.5rem; flex-wrap: wrap;
    padding: .9rem 1.15rem .95rem; margin-bottom: .9rem; border-radius: 14px;
    background: linear-gradient(135deg, rgba(56,189,248,.10), rgba(15,23,42,.65) 55%);
    border: 1px solid rgba(148,163,184,.16);}
.qv-eyebrow {font-size: .72rem; letter-spacing: .18em; text-transform: uppercase; color: #38bdf8; font-weight: 700;}
.qv-title {font-size: 1.95rem; font-weight: 750; color: #f8fafc; line-height: 1.15; margin-top: .14rem; letter-spacing: -.015em;}
.qv-subtitle {color: #a3b3c6; font-size: .92rem; margin-top: .24rem; max-width: 65ch;}
.qv-chips {display: flex; gap: .5rem; flex-wrap: wrap; padding-bottom: .3rem;}
.qv-chip {display: inline-flex; align-items: center; gap: .45rem; padding: 4px 11px; border-radius: 999px;
    font-size: .78rem; font-weight: 600; border: 1px solid rgba(255,255,255,.08); background: rgba(255,255,255,.04);
    color: #e2e8f0; white-space: nowrap;}
.qv-chip::before {content: ""; width: 8px; height: 8px; border-radius: 50%; background: #64748b; flex: none;}
.qv-chip.qv-ok::before {background: #34d399; box-shadow: 0 0 0 3px rgba(52,211,153,.22);}
.qv-chip.qv-warn::before {background: #fbbf24; box-shadow: 0 0 0 3px rgba(251,191,36,.22);}
.qv-chip.qv-crit::before {background: #fb7185; box-shadow: 0 0 0 3px rgba(251,113,133,.25);}
.qv-chip.qv-off {color: #cbd5e1;}
.qv-chip.qv-off::before {background: transparent; border: 2px solid #94a3b8; box-sizing: border-box; width: 7px; height: 7px;}

/* ---------- bandeaux ---------- */
.qv-banner {display: flex; gap: .7rem; align-items: flex-start; padding: 12px 16px; border-radius: 12px;
    font-size: .92rem; line-height: 1.45; margin: 0 0 .7rem; border: 1px solid;}
.qv-banner.qv-warn {background: rgba(251,191,36,.10); border-color: rgba(251,191,36,.38); color: #fde68a;}
.qv-banner.qv-crit {background: rgba(251,113,133,.10); border-color: rgba(251,113,133,.40); color: #fecdd3;}
.qv-banner.qv-info {background: rgba(56,189,248,.08); border-color: rgba(56,189,248,.32); color: #bae6fd;}
.qv-banner code {color: inherit; background: rgba(255,255,255,.10); padding: 1px 5px; border-radius: 5px; font-size: .85em;}

/* ---------- titres de section ---------- */
.qv-section {display: flex; align-items: baseline; justify-content: space-between; gap: .3rem 1rem; flex-wrap: wrap;
    margin: .5rem 0 -.4rem;}
.qv-section-title {font-size: 1.1rem; font-weight: 650; color: #f1f5f9;}
.qv-section-sub {font-size: .85rem; color: #9dadc2;}

/* ---------- cartes indicateurs : rangées toujours pleines, quelle que soit la largeur ---------- */
.qv-kpi-row {display: flex; flex-wrap: wrap; gap: 14px; margin: .35rem 0 1.05rem;}
.qv-kpi {position: relative; flex: 1 1 176px; min-width: 0; padding: 16px 18px 14px 20px; border-radius: 14px; overflow: hidden;
    background: linear-gradient(145deg, rgba(30,41,59,.72), rgba(15,23,42,.82));
    border: 1px solid rgba(148,163,184,.16);
    box-shadow: 0 8px 22px rgba(2,6,23,.28);
    transition: transform .16s ease, border-color .16s ease, box-shadow .16s ease;}
.qv-kpi:hover {transform: translateY(-2px); border-color: rgba(56,189,248,.35); box-shadow: 0 12px 28px rgba(2,6,23,.38);}
.qv-kpi::before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: #64748b;}
.qv-kpi.qv-ok::before {background: #34d399; box-shadow: 0 0 10px rgba(52,211,153,.45);}
.qv-kpi.qv-warn::before {background: #fbbf24; box-shadow: 0 0 10px rgba(251,191,36,.45);}
.qv-kpi.qv-crit::before {background: #fb7185; box-shadow: 0 0 10px rgba(251,113,133,.45);}
.qv-kpi.qv-info::before {background: #38bdf8; box-shadow: 0 0 10px rgba(56,189,248,.45);}
.qv-kpi-label {font-size: .8rem; color: #a8b7cb; font-weight: 600; letter-spacing: .02em; text-transform: uppercase;}
.qv-kpi-value {font-size: 2.05rem; font-weight: 750; color: #f8fafc; line-height: 1.18; margin-top: 4px; font-variant-numeric: tabular-nums;
    white-space: nowrap; letter-spacing: -.015em;}
.qv-kpi-foot {font-size: .78rem; color: #8fa0b5; margin-top: 5px;}

/* ---------- pastilles et jauges ---------- */
.qv-pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .8rem; font-weight: 700; white-space: nowrap;}
.qv-pill.qv-ok {background: rgba(52,211,153,.16); color: #6ee7b7;}
.qv-pill.qv-warn {background: rgba(251,191,36,.18); color: #fde047;}
.qv-pill.qv-crit {background: rgba(251,113,133,.18); color: #fda4af;}
.qv-decisions {display: flex; flex-wrap: wrap; gap: .4rem 1.6rem; margin-bottom: .45rem;}
.qv-decisions > div {display: flex; align-items: center; gap: .55rem; font-size: .9rem; color: #a3b3c6;}
.qv-gauge {margin: .2rem 0 .55rem;}
.qv-gauge-head {display: flex; justify-content: space-between; font-size: .86rem; color: #cbd5e1; margin-bottom: 4px;}
.qv-gauge-head b {color: #f8fafc; font-variant-numeric: tabular-nums;}
.qv-track {height: 8px; border-radius: 99px; background: rgba(255,255,255,.08); overflow: hidden;}
.qv-fill {height: 100%; border-radius: 99px; background: #38bdf8;}
.qv-fill.qv-ok {background: #34d399;} .qv-fill.qv-warn {background: #fbbf24;} .qv-fill.qv-crit {background: #fb7185;}

/* ---------- cartes de contenu ---------- */
[class*="st-key-qv-card"] {border: 1px solid rgba(148,163,184,.16); border-radius: 16px;
    background: linear-gradient(180deg, rgba(30,41,59,.42), rgba(15,23,42,.52));
    box-shadow: 0 8px 24px rgba(2,6,23,.26);
    padding: 16px 20px 8px; margin-bottom: .9rem;}
[class*="st-key-qv-card"] img {border-radius: 10px; border: 1px solid rgba(148,163,184,.18); background: #060a12;}
.qv-side-title {font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: #8b9bb0; font-weight: 600; margin-bottom: 6px;}
.qv-side-row {display: flex; align-items: center; gap: .5rem; padding: 2px 0; color: #cbd5e1;}
.qv-side-row::before {content: ""; width: 7px; height: 7px; border-radius: 50%; background: #64748b; flex: none;}
.qv-side-row.qv-ok::before {background: #34d399;} .qv-side-row.qv-warn::before {background: #fbbf24;}
.qv-side-row.qv-crit::before {background: #fb7185;}
.qv-side-row.qv-off::before {background: transparent; border: 2px solid #64748b; box-sizing: border-box; width: 6px; height: 6px;}
.qv-side-row b {margin-left: auto; font-weight: 500; color: #a3b3c6; font-size: .78rem;}
.qv-side-url {margin-top: .55rem; font-size: .72rem; color: #8b9bb0; word-break: break-all;}
.st-key-reviewer {margin-top: .5rem;}
.qv-facts {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px 18px; margin: .1rem 0 .7rem;}
.qv-fact span {display: block; font-size: .76rem; color: #a3b3c6;}
.qv-fact b {display: block; font-size: 1rem; color: #f1f5f9; font-weight: 600; font-variant-numeric: tabular-nums; word-break: break-word;}

/* ---------- onglets, boutons, champs ---------- */
[data-testid="stTabs"] [role="tablist"] {gap: 2px; border-bottom: 1px solid rgba(255,255,255,.08);}
[data-testid="stTabs"] [role="tablist"] button {font-weight: 600; font-size: .9rem; color: #94a3b8; padding: 8px 14px;}
[data-testid="stTabs"] [role="tablist"] button:hover {color: #e2e8f0;}
[data-testid="stTabs"] [role="tablist"] button[aria-selected="true"] {color: #7dd3fc;}
[data-baseweb="tab-highlight"] {background-color: #38bdf8 !important; height: 2px !important; bottom: -1px !important;}
[data-testid="stBaseButton-primary"] button {border-radius: 10px; font-weight: 600; box-shadow: 0 6px 16px rgba(56,189,248,.25);}
[data-testid="stBaseButton-secondary"] button, [data-testid="stBaseButton-tertiary"] button,
[data-testid="stBaseButton-minimal"] button {border-radius: 10px; font-weight: 550;}
.st-key-qv-reject [data-testid="stBaseButton-secondary"] button {background: rgba(251,113,133,.16); color: #fda4af;
    border-color: rgba(251,113,133,.45);}
.st-key-qv-accept [data-testid="stBaseButton-secondary"] button {background: rgba(52,211,153,.16); color: #6ee7b7;
    border-color: rgba(52,211,153,.45);}
[data-testid="stAlert"] {border-radius: 12px;}
[data-testid="stFileUploaderDropzone"] {border-radius: 14px; border-color: rgba(56,189,248,.45); background: rgba(56,189,248,.05);}
[data-testid="stFileUploaderDropzone"] button {background: rgba(56,189,248,.16); border-radius: 8px; color: #7dd3fc;}
[data-testid="stMarkdownContainer"] blockquote {border-left: 3px solid #38bdf8; padding-left: 14px; color: #e2e8f0;}

/* ---------- écrans étroits : colonnes empilées ---------- */
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] {padding-top: .8rem; padding-left: .9rem; padding-right: .9rem;}
    [data-testid="stHorizontalBlock"] {flex-wrap: wrap; gap: .75rem;}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width: 100% !important; flex: 0 0 100% !important; max-width: 100%;}
    .qv-title {font-size: 1.5rem;}
    .qv-kpi-row {gap: 10px;} .qv-kpi {flex: 1 1 calc(50% - 7px);}
    .qv-kpi-value {font-size: 1.55rem;} .qv-kpi {padding: 12px 12px 10px 16px;}
    .qv-header {align-items: flex-start;}
}
@media (max-width: 420px) {.qv-kpi {flex: 1 1 100%;}}
"""


def start(title: str, subtitle: str = "") -> dict | None:
    """Injecte le CSS, affiche l'en-tête avec l'état des services ; renvoie l'état de santé de l'API."""
    st.html(f"<style>{CSS}</style>")
    health, err = api.health()
    chips = []
    if health is None:
        chips.append(f'<span class="qv-chip qv-crit" title="{html.escape(err or "")}">API injoignable</span>')
    else:
        chips.append('<span class="qv-chip qv-ok">API en ligne</span>')
        chips.append(f'<span class="qv-chip qv-{"ok" if health.get("models_loaded") else "warn"}">'
                     f'{"Modèles chargés" if health.get("models_loaded") else "Modèles non chargés"}</span>')
        chips.append(f'<span class="qv-chip qv-{"ok" if health.get("mqtt") else "off"}">'
                     f'{"MQTT actif" if health.get("mqtt") else "MQTT inactif"}</span>')
    st.html(f'<div class="qv-header"><div><div class="qv-eyebrow">Contrôle qualité · fonderie</div>'
            f'<div class="qv-title">{html.escape(title)}</div>'
            f'<div class="qv-subtitle">{html.escape(subtitle)}</div></div>'
            f'<div class="qv-chips">{"".join(chips)}</div></div>')
    if health is not None and not health.get("models_loaded"):
        banner("warn", "Les modèles ne sont pas chargés : les inspections sont indisponibles. Placez "
                       "<code>patchcore.ckpt</code>, <code>yolo.pt</code> et <code>decision.yaml</code> dans "
                       "<code>models/</code> puis redémarrez le service <code>api</code>.")
    return health


def banner(tone: str, text_html: str) -> None:
    st.html(f'<div class="qv-banner qv-{tone}">{text_html}</div>')


def section(title: str, sub: str = "") -> None:
    st.html(f'<div class="qv-section"><span class="qv-section-title">{html.escape(title)}</span>'
            f'<span class="qv-section-sub">{html.escape(sub)}</span></div>')


def kpi_row(items: list[dict]) -> None:
    """items : label, value, tone (ok|warn|crit|info), foot."""
    cards = "".join(
        f'<div class="qv-kpi qv-{it.get("tone", "info")}"><div class="qv-kpi-label">{html.escape(str(it["label"]))}</div>'
        f'<div class="qv-kpi-value">{it["value"]}</div>'
        f'<div class="qv-kpi-foot">{html.escape(str(it.get("foot", "")))}</div></div>' for it in items)
    st.html(f'<div class="qv-kpi-row">{cards}</div>')


def pill(status: str) -> str:
    return f'<span class="qv-pill qv-{STATUS.get(status, "warn")}">{LABELS.get(status, status)}</span>'


def gauge(label: str, value: float, pct: float, tone: str, note: str = "") -> None:
    """Jauge horizontale ; pct en pourcentage (0 à 100)."""
    pct = max(0.0, min(100.0, pct))
    st.html(f'<div class="qv-gauge"><div class="qv-gauge-head"><span>{html.escape(label)}<span style="color:#8b9bb0">'
            f' {html.escape(note)}</span></span><b>{value:.1f}</b></div>'
            f'<div class="qv-track"><div class="qv-fill qv-{tone}" style="width:{pct:.0f}%"></div></div></div>')


def facts(pairs: list[tuple[str, str]]) -> None:
    st.html('<div class="qv-facts">' + "".join(
        f'<div class="qv-fact"><span>{html.escape(k)}</span><b>{html.escape(str(v))}</b></div>'
        for k, v in pairs) + "</div>")


def card(key: str = "qv-card"):
    """Conteneur stylé : `with card(): ...`."""
    return st.container(key=key)


def when(iso: str) -> str:
    """Date ISO de l'API → heure locale lisible."""
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone().strftime("%d/%m/%Y %H:%M:%S")
    except (ValueError, AttributeError, TypeError):
        return iso or "-"


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f} %" if whole else "–"


def to_frame(items: list[dict]) -> pd.DataFrame:
    """Liste d'inspections de l'API → tableau pandas (défauts = nombre de défauts localisés)."""
    if not items:
        return pd.DataFrame(columns=["id", "created_at", "piece_id", "batch_id", "auto_status", "final_status",
                                    "anomaly_score", "yolo_max_conf", "latency_ms", "source", "defauts"])
    rows = [{"id": i["id"], "created_at": when(i["created_at"]), "created_ts": i["created_at"],
             "piece_id": i["piece_id"], "batch_id": i["batch_id"], "auto_status": LABELS.get(i["auto_status"], i["auto_status"]),
             "final_status": LABELS.get(i["final_status"], i["final_status"]), "anomaly_score": round(i["anomaly_score"], 1),
             "yolo_max_conf": round(i["yolo_max_conf"], 2), "latency_ms": round(i["latency_ms"]),
             "source": i["source"], "defauts": len(i["defects"]), "en_attente": i["auto_status"] == "A_VERIFIER" and not i["reviews"],
             "revue": i["reviews"][-1]["reviewer"] if i["reviews"] else ""} for i in items]
    return pd.DataFrame(rows)


def style(fig: go.Figure, height: int = 300, legend: bool = True, bottom: int = 40) -> go.Figure:
    """Habillage commun des graphiques : fond transparent, légende horizontale en haut dans le cadre.

    Les marges latérales ne sont pas fixées : Plotly les élargit automatiquement pour les titres d'axe
    (automargin). `bottom` réserve la place des étiquettes de l'axe X et de son titre.
    """
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#cbd5e1", size=13), height=height, separators="\u202f,",
                      margin=dict(t=46 if legend else 18, b=bottom),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                                  title=None, font=dict(size=12)) if legend else None,
                      hoverlabel=dict(bgcolor="#111a2e", bordercolor="#38bdf8", font=dict(color="#f1f5f9")))
    for axes in ("xaxes", "yaxes"):
        getattr(fig, "update_" + axes)(gridcolor="rgba(148,163,184,.14)", zerolinecolor="rgba(148,163,184,.25)",
                                       linecolor="rgba(148,163,184,.3)")
    return fig


def donut(counts: dict, center_label: str) -> go.Figure:
    """Répartition des décisions finales."""
    keys = [k for k in ORDER if counts.get(k)]
    fig = go.Figure(go.Pie(values=[counts[k] for k in keys], labels=[LABELS[k] for k in keys], hole=.62, sort=False,
                           marker=dict(colors=[COLORS[k] for k in keys], line=dict(color=BG, width=3)),
                           textinfo="value", textfont=dict(size=15, color="#0b1220"),
                           hovertemplate="%{label} : %{value} pièces (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{sum(counts.values())}</b><br><span style='font-size:12px;color:#9dadc2'>"
                          f"{center_label}</span>", x=0.5, y=0.5, showarrow=False, font=dict(color="#f8fafc", size=22))
    return style(fig, 300, legend=True, bottom=8)


def decision_bars(auto: dict, final: dict) -> go.Figure:
    """Décisions automatiques et finales, côte à côte."""
    names = [LABELS[k] for k in ORDER]
    fig = go.Figure([
        go.Bar(name="Automatique", x=names, y=[auto.get(k, 0) for k in ORDER],
               marker_color=[LIGHT[k] for k in ORDER], hovertemplate="%{x}<br>%{y} pièces<extra>Automatique</extra>"),
        go.Bar(name="Finale", x=names, y=[final.get(k, 0) for k in ORDER],
               marker_color=[COLORS[k] for k in ORDER], hovertemplate="%{x}<br>%{y} pièces<extra>Finale</extra>")])
    fig.update_layout(barmode="group", bargap=.32, bargroupgap=.08, yaxis_title="Pièces")
    return style(fig, 300)


def defects_bar(defect_types: dict) -> go.Figure:
    """Nombre de défauts localisés par type (la marge de droite laisse lire l'étiquette de valeur)."""
    items = sorted(defect_types.items(), key=lambda kv: kv[1])
    top = max(v for _, v in items)
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h",
                           marker_color=ACCENT, text=[v for _, v in items], textposition="outside",
                           cliponaxis=False,
                           hovertemplate="%{y} : %{x} défaut(s)<extra></extra>"))
    fig.update_layout(xaxis_title="Nombre de défauts", yaxis_title=None, bargap=.35)
    fig.update_xaxes(range=[0, top * 1.22 if top else 1])
    return style(fig, max(200, 46 * len(items) + 70), legend=False)


def score_chart(frame: pd.DataFrame, width: int = 60) -> go.Figure:
    """Carte de contrôle : score d'anomalité des `width` dernières pièces, colorée par décision finale."""
    frame = frame.iloc[-width:].reset_index(drop=True) if len(frame) else frame
    tone = {"Rejet": COLORS["REJET"], "À vérifier": COLORS["A_VERIFIER"], "Conforme": COLORS["CONFORME"]}
    fig = go.Figure(go.Scatter(x=frame.index + 1 if len(frame) else [], y=frame["anomaly_score"], mode="lines+markers",
                               line=dict(color="rgba(148,163,184,.55)", width=1.5),
                               marker=dict(color=[tone.get(s, MUTED) for s in frame["final_status"]], size=10,
                                            line=dict(color=BG, width=1.5)),
                               customdata=frame[["id", "piece_id", "final_status", "latency_ms", "batch_id"]],
                               hovertemplate=("Pièce %{customdata[1]} (lot %{customdata[4]})<br>Score d'anomalité %{y:.1f}"
                                              "<br>Décision %{customdata[2]}<br>%{customdata[3]:.0f} ms"
                                              "<extra>Inspection #%{customdata[0]}</extra>")))
    fig.update_layout(xaxis_title="Pièces inspectées (de la plus ancienne à la plus récente)",
                      yaxis_title="Score d'anomalité PatchCore", hovermode="x unified")
    return style(fig, 310, legend=False)


def _bucket_step(span_s: float) -> str:
    """Fréquence pandas (« min », « 10min », « 3h »…) donnant une dizaine de points sur la période."""
    target = max(span_s / 10, 60)                          # au moins une minute par tranche
    for unit_s, unit in ((86400, "D"), (3600, "h"), (60, "min")):
        if target >= unit_s:
            count = max(1, round(target / unit_s))
            return f"{next(n for n in (1, 2, 5, 10, 15, 30, 60) if n >= count)}{unit}"
    return "1min"


def trend_chart(frame: pd.DataFrame) -> go.Figure:
    """Volume d'inspections et taux de rebut par tranche de temps (heures locales du tableau de bord)."""
    local = datetime.now().astimezone().tzinfo
    stamps = pd.to_datetime(frame["created_ts"], utc=True, format="ISO8601").dt.tz_convert(local)
    span = (stamps.max() - stamps.min()).total_seconds() if len(stamps) else 0
    buckets = stamps.dt.floor(_bucket_step(span))
    grouped = frame.groupby(buckets, observed=True)["final_status"]
    volume = grouped.size()
    rate = (100 * grouped.apply(lambda s: int((s == "Rejet").sum())) / volume).fillna(0)
    fig = go.Figure([
        go.Bar(x=volume.index, y=volume.values, name="Pièces inspectées", marker_color=ACCENT,
              hovertemplate="%{x|%d/%m %H:%M}<br>%{y} pièces<extra></extra>"),
        go.Scatter(x=rate.index, y=rate.values, name="Taux de rebut (%)", yaxis="y2", mode="lines+markers",
                   line=dict(color=COLORS["REJET"], width=2.5), marker=dict(size=7),
                   hovertemplate="%{x|%d/%m %H:%M}<br>%{y:.1f} % de rejets<extra></extra>")])
    fig.update_layout(yaxis_title="Pièces", yaxis2=dict(title="Taux de rebut (%)", overlaying="y", side="right",
                                                       range=[0, 100], showgrid=False),
                      xaxis_title="Heure de l'inspection (locale)", bargap=.25, hovermode="x unified")
    fig.update_xaxes(tickformat="%H:%M" if span <= 86400 else "%d/%m %H:%M")
    return style(fig, 300)


def batch_bars(frame: pd.DataFrame) -> go.Figure:
    """Décisions finales par lot (barres empilées)."""
    counts = pd.crosstab(frame["batch_id"], frame["final_status"])
    counts = counts.reindex(counts.sum(axis=1).sort_values(ascending=False).index) if len(counts) else counts
    fig = go.Figure()
    for label in ("Rejet", "À vérifier", "Conforme"):
        key = next(k for k, v in LABELS.items() if v == label)
        fig.add_bar(name=label, x=counts.index, y=counts[label] if label in counts else [0] * len(counts),
                    marker_color=COLORS[key], hovertemplate="%{x}<br>%{y} pièces<extra>" + label + "</extra>")
    fig.update_layout(barmode="stack", yaxis_title="Pièces", xaxis_title=None, bargap=.35)
    return style(fig, 300)


def latency_hist(frame: pd.DataFrame) -> go.Figure:
    """Répartition des temps d'inférence."""
    fig = go.Figure(go.Histogram(x=frame["latency_ms"], marker_color="#a78bfa", nbinsx=20,
                                 hovertemplate="%{x} ms<br>%{y} pièces<extra></extra>"))
    fig.update_layout(xaxis_title="Temps de traitement (ms)", yaxis_title="Pièces", bargap=.06)
    return style(fig, 300, legend=False)
