"""Pages du tableau de bord : vue d'ensemble, pièces à vérifier, historique, statistiques, rapports, test."""
from __future__ import annotations

import html
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import api
import ui

ALL = "Tous les lots"
CFG = {"displayModeBar": False}                      # pas de barre d'outils Plotly : l'info-bulle suffit
REVERSE = {label: key for key, label in ui.LABELS.items()}
SOURCE = {"api": "Envoi manuel", "mqtt": "Ligne 1 (MQTT)"}
SCORE_SCALE = 25.0                                   # largeur de la jauge de score (0 à 25, à titre indicatif)
DEMO_DIR = os.environ.get("DEMO_DIR", str(Path(__file__).resolve().parent.parent / "data" / "demo"))
COLUMNS = {"id": "N°", "created_at": "Date", "piece_id": "Pièce", "batch_id": "Lot", "auto_status": "Automatique",
           "final_status": "Décision finale", "anomaly_score": "Score", "latency_ms": "Temps (ms)",
           "defauts": "Défauts", "revue": "Revue par"}
KINDS = (("annotated", "Image annotée · YOLO11"), ("heatmap", "Carte d'anomalie · PatchCore"),
         ("original", "Image d'origine"))


def nb(value, decimals: int | None = None) -> str:
    """Nombre à la française : espace fine pour les milliers, virgule décimale (entier arrondi si pas de décimales)."""
    text = f"{value:,.{decimals}f}" if decimals is not None else f"{value:,.0f}"
    return text.replace(",", "\u202f").replace(".", ",")


def chart(fig) -> None:
    st.plotly_chart(fig, theme=None, config=CFG, width="stretch")


def lot_select(key: str, label: str = "Lot", all_lots: bool = True, **kwargs) -> tuple[str, str | None]:
    """Sélecteur de lot : renvoie (identifiant de lot, vide = tous ; erreur).

    Par défaut « Tous les lots » est proposé en premier ; all_lots=False force le choix d'un lot réel
    (pages qui travaillent sur un lot : rapports).
    """
    lots, err = api.batches()
    options = (lots if not all_lots else [ALL] + lots) or ["—"]
    if st.session_state.get(key) not in options:     # le lot choisi a disparu des 500 inspections récentes
        st.session_state[key] = options[0]
    choice = st.selectbox(label, options, key=key, **kwargs)
    return ("" if not choice or choice in (ALL, "—") else choice), err


def samples() -> list[Path]:
    """Images d'exemple du jeu de démonstration (DEMO_DIR ; liste vide si le dossier n'est pas accessible)."""
    try:
        return sorted(p for p in Path(DEMO_DIR).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:30]
    except OSError:
        return []


# ----------------------------------------------------------------------------------------------
# pièces : détail, revue, galerie
# ----------------------------------------------------------------------------------------------
def review_form(item: dict) -> None:
    with st.form(f"review-{item['id']}"):
        st.text_area("Commentaire (facultatif)", key=f"comment-{item['id']}", height=68,
                     placeholder="Observation, cause probable, action de contrôle…")
        a, b = st.columns([1, 1], gap="medium")
        with a, st.container(key="qv-accept"):
            ok = st.form_submit_button("Conforme", icon=":material/check:", type="secondary", width="stretch")
        with b, st.container(key="qv-reject"):
            ko = st.form_submit_button("Rejet", icon=":material/close:", type="secondary", width="stretch")
    if not (ok or ko):
        return
    reviewer = (st.session_state.get("reviewer") or "").strip()
    if not reviewer:
        ui.banner("warn", "Indiquez votre nom d'opérateur dans la barre latérale avant de prendre une décision.")
        return
    decision = "CONFORME" if ok else "REJET"
    err = api.create_review(item["id"], reviewer, decision, st.session_state.get(f"comment-{item['id']}", "") or "")
    if api.show_error(err):
        return
    st.session_state["qv_index"] = 0
    st.toast(f"Pièce {item['piece_id']} : décision « {ui.LABELS[decision]} » enregistrée.", icon=":material/task_alt:")
    st.rerun()


def detail(item: dict, review: bool = False) -> None:
    """Fiche d'une inspection : trois images, caractéristiques, jauges, défauts, revues."""
    with ui.card(f"qv-card-{item['id']}"):
        for col, (kind, caption) in zip(st.columns(3), KINDS):
            with col:
                data, err = api.image(item["id"], kind)
                if data:
                    st.image(data, caption=caption, width="stretch")
                else:
                    st.error(err or f"Image « {kind} » indisponible.")
        ui.facts([("Pièce", item["piece_id"]), ("Lot", item["batch_id"]), ("Caméra", item["camera_id"]),
                  ("Date", ui.when(item["created_at"])), ("Origine", SOURCE.get(item["source"], item["source"])),
                  ("Traitement", f"{nb(item['latency_ms'])} ms")])
        a, _, b = st.columns([1.2, .12, 1])
        with a:
            st.html('<div class="qv-decisions">'
                    f'<div><span>Décision automatique</span>{ui.pill(item["auto_status"])}</div>'
                    f'<div><span>Décision finale</span>{ui.pill(item["final_status"])}</div></div>')
        with b:
            ui.gauge("Score d'anomalité", item["anomaly_score"], 100 * item["anomaly_score"] / SCORE_SCALE, "info",
                     f"échelle indicative 0–{SCORE_SCALE:.0f}")
            ui.gauge("Meilleure détection YOLO", item["yolo_max_conf"], 100 * item["yolo_max_conf"], "info", "0 à 1")
        if item["defects"]:
            st.dataframe(pd.DataFrame([{"Type": d["defect_type"], "Confiance": round(d["confidence"], 3),
                                        "Modèle": d["model_source"],
                                        "Boîte (x1, y1, x2, y2)": ", ".join(str(int(v)) for v in d["bbox"])}
                                       for d in item["defects"]]),
                         hide_index=True, width="stretch",
                         column_config={"Confiance": st.column_config.ProgressColumn("Confiance", min_value=0, max_value=1,
                                                                                  format="percent")})
        else:
            st.caption("Aucun défaut localisé par YOLO.")
        if item["reviews"]:
            st.markdown("**Revues de l'opérateur**")
            for rev in item["reviews"]:
                st.markdown(f"- {ui.when(rev['reviewed_at'])} — **{html.escape(rev['reviewer'])}** : "
                            f"{ui.pill(rev['decision'])} {('· ' + html.escape(rev['comment'])) if rev['comment'] else ''}",
                            unsafe_allow_html=True)
        if review:
            review_form(item)


def gallery(items: list[dict], columns: int = 4) -> None:
    """Dernières pièces en vignettes ; chaque vignette ouvre sa fiche dans l'historique."""
    cols = st.columns(columns)
    for i, item in enumerate(items):
        with cols[i % columns]:
            data, _ = api.image(item["id"], "annotated")
            if data:
                st.image(data, width="stretch")
            st.html(f'<div style="display:flex;justify-content:space-between;align-items:center;gap:.4rem;margin:.15rem 0 .1rem">'
                    f'<b style="font-size:.88rem;color:#f1f5f9">{html.escape(item["piece_id"])}</b>'
                    f'{ui.pill(item["final_status"])}</div>'
                    f'<div class="qv-kpi-foot">score {nb(item["anomaly_score"], 1)} · '
                    f'{len(item["defects"])} défaut(s) · {ui.when(item["created_at"])[11:16]}</div>')
            if st.button("Ouvrir la fiche", icon=":material/arrow_outward:", key=f"open-{item['id']}", width="stretch",
                          help="Images annotées, défauts localisés et décisions de cette pièce"):
                open_in_history(item["id"])


# ----------------------------------------------------------------------------------------------
# pages
# ----------------------------------------------------------------------------------------------
def accueil() -> None:
    ui.start("Vue d'ensemble", "Contrôle automatique des pièces moulées : décisions, alertes et activité de la ligne")
    lot, err = lot_select("accueil_lot", "Périmètre", help="Toutes les inspections, ou un seul lot (500 inspections les plus récentes)")
    if err:
        st.caption(err)
    stats, err = api.stats(lot)
    if api.show_error(err):
        return
    total, final, auto, types = stats["total"], stats["final"], stats["auto"], stats["defect_types"]
    pending, rejected = stats["pending_review"], final["REJET"]
    if total == 0:
        ui.banner("info", "Aucune inspection en base. Lancez le simulateur, effectuez un contrôle dans "
                          "<b>Tester une image</b>, ou déclenchez une pièce par MQTT sur <code>line1/trigger</code>.")
    ui.kpi_row([
        {"label": "Pièces inspectées", "value": nb(total), "tone": "info",
         "foot": f"lot {lot}" if lot else "toutes les inspections"},
        {"label": "À vérifier", "value": nb(pending), "tone": "warn" if pending else "ok", "foot": "en attente de l'opérateur"},
        {"label": "Rejets", "value": nb(rejected), "tone": "crit", "foot": f"{nb(stats['reject_rate_pct'], 1)} % de rebut"},
        {"label": "Défauts localisés", "value": nb(sum(types.values())), "tone": "info",
         "foot": f"{len(types)} type(s) détecté(s)"},
        {"label": "Temps de traitement", "value": f"{nb(stats['latency_ms_mean'])} ms" if stats["latency_ms_mean"] is not None else "–",
         "tone": "info", "foot": f"P95 : {nb(stats['latency_ms_p95'])} ms" if stats["latency_ms_p95"] is not None else ""},
    ])
    if total == 0:
        return
    ui.section("Décisions", "répartition finale et comparaison avec la décision automatique")
    c1, c2 = st.columns([1, 1.3], gap="large")
    with c1:
        chart(ui.donut(final, "pièces"))
    with c2:
        chart(ui.decision_bars(auto, final))

    items, err = api.inspections(limit=200)
    if api.show_error(err):
        return
    frame = ui.to_frame(items or [])
    if lot:
        frame = frame[frame["batch_id"] == lot].reset_index(drop=True)
    ui.section("Carte de contrôle", "score d'anomalité des 60 dernières pièces, couleur = décision finale")
    if len(frame):
        chart(ui.score_chart(frame))
    c1, c2 = st.columns([1.5, 1], gap="large")
    with c1:
        ui.section("Activité et taux de rebut", "volume inspecté et part de rejets dans le temps")
        chart(ui.trend_chart(frame))
    with c2:
        ui.section("Défauts par type", "nombre de défauts localisés")
        if types:
            chart(ui.defects_bar(types))
        else:
            st.caption("Aucun défaut localisé pour ce périmètre.")

    ui.section("Dernières pièces", "les plus récentes du périmètre ; « Ouvrir la fiche » affiche le détail dans l'historique")
    shown = [i for i in items or [] if not lot or i["batch_id"] == lot][:8]
    gallery(shown)


def a_verifier() -> None:
    ui.start("Pièces à vérifier", "L'opérateur tranche : valider ou rejeter les pièces signalées par les modèles")
    items, err = api.inspections(limit=100, pending_review=True)
    if api.show_error(err):
        return
    if not items:
        st.success("Aucune pièce n'attend de décision : la file est vide.", icon=":material/check_circle:")
        st.page_link(HISTORY_PAGE, label="Consulter l'historique", icon=":material/history:")
        return
    index = min(st.session_state.get("qv_index", 0), len(items) - 1)
    item = items[index]
    ui.section(f"Pièce {index + 1} sur {len(items)} en attente", "file triée de la plus récente à la plus ancienne")
    detail(item, review=True)
    if st.button("Passer à la pièce suivante", icon=":material/skip_next:", width="stretch"):
        st.session_state["qv_index"] = (index + 1) % len(items)
        st.rerun()


def historique() -> None:
    ui.start("Historique", "Toutes les inspections : filtres, fiche détaillée d'une pièce et tableau")
    c1, c2, c3 = st.columns([1.6, 1.1, 1.3])
    with c1:
        lot, err = lot_select("hist_lot")
    with c2:
        statut = st.selectbox("Statut final", ["Tous", *ui.LABELS.values()], key="hist_statut")
    with c3:
        texte = st.text_input("Repère de pièce", placeholder="ex. cast_def_1_8", key="hist_texte")
    items, err2 = api.inspections(limit=300, batch_id=lot, status=REVERSE.get(statut, ""))
    error = err or err2
    if error:
        api.show_error(error)
        return
    items = [i for i in items or [] if not texte or texte.lower() in i["piece_id"].lower()]
    if not items:
        st.info("Aucune inspection ne correspond à ces filtres.", icon=":material/search_off:")
        return
    labels = {i["id"]: f"n° {i['id']} · {i['piece_id']} · {ui.LABELS[i['final_status']]}" for i in items}
    if st.session_state.get("hist_pick") not in labels:      # pièce ouverte depuis une autre page, ou écartée par un filtre
        st.session_state["hist_pick"] = items[0]["id"]
    chosen = st.selectbox("Ouvrir la fiche d'une inspection", list(labels), key="hist_pick",
                          format_func=lambda i: labels[i],
                          help="La liste suit les filtres ci-dessus, de la plus récente à la plus ancienne. "
                               "Saisissez le début d'un repère pour naviguer plus vite dans la liste.")
    item = next(i for i in items if i["id"] == chosen)
    ui.section(f"Inspection n° {item['id']}", "images, défauts localisés, décisions et revue de l'opérateur")
    detail(item, review=True)
    frame = ui.to_frame(items).rename(columns=COLUMNS)
    st.caption(f"{len(frame)} inspection(s) affichée(s) sur les 300 plus récentes" if not (lot or statut != "Tous" or texte)
              else f"{len(frame)} inspection(s) après filtrage, parmi les 300 plus récentes")
    tone = {label: ui.COLORS[key] for key, label in ui.LABELS.items()}
    table = [c for c in COLUMNS.values() if c != "Temps (ms)"]       # le temps figure dans la fiche détaillée
    styled = frame[table].style.map(
        lambda s: f"color: {tone.get(s, '#f1f5f9')}", subset=["Automatique", "Décision finale"])
    st.dataframe(styled, hide_index=True, width="stretch", height=max(150, min(300, 35 * len(frame) + 38)),
                 column_config={"N°": st.column_config.NumberColumn("N°", format="%d", width="small"),
                                "Score": st.column_config.NumberColumn("Score", format="%.1f", width="small"),
                                "Défauts": st.column_config.NumberColumn("Défauts", format="%d", width="small"),
                                "Revue par": st.column_config.TextColumn("Revue par", width="medium")})


HISTORY_PAGE = st.Page(historique, url_path="historique")   # même fonction et même chemin que dans app.py : st.switch_page l'exige


def open_in_history(inspection_id: int) -> None:
    """Ouvre la fiche d'une inspection dans l'historique (vignette de la galerie)."""
    st.session_state["hist_pick"] = inspection_id
    st.switch_page(HISTORY_PAGE)


def statistiques() -> None:
    ui.start("Statistiques", "Défauts, lots, temps de traitement et tendance du taux de rebut")
    lot, _ = lot_select("stats_lot")
    stats, err = api.stats(lot)
    if api.show_error(err):
        return
    total = stats["total"]
    if total == 0:
        ui.banner("info", "Aucune inspection pour ce périmètre.")
        return
    ui.kpi_row([
        {"label": "Pièces inspectées", "value": nb(total), "tone": "info", "foot": f"lot {lot}" if lot else "tous lots"},
        {"label": "Taux de rebut", "value": f"{nb(stats['reject_rate_pct'], 1)} %", "tone": "crit",
         "foot": f"{nb(stats['final']['REJET'])} rejet(s)"},
        {"label": "Signalées à vérifier", "value": nb(stats["auto"]["A_VERIFIER"]), "tone": "warn",
         "foot": f"{nb(stats['pending_review'])} en attente"},
        {"label": "Défauts localisés", "value": nb(sum(stats["defect_types"].values())), "tone": "info",
         "foot": f"{len(stats['defect_types'])} type(s)"},
        {"label": "Temps de traitement", "value": f"{nb(stats['latency_ms_mean'])} ms" if stats["latency_ms_mean"] is not None else "–",
         "tone": "info", "foot": f"P95 : {nb(stats['latency_ms_p95'])} ms" if stats["latency_ms_p95"] is not None else ""},
    ])
    items, err = api.inspections(limit=500, batch_id=lot)
    if api.show_error(err):
        return
    frame = ui.to_frame(items or [])
    note = f"500 inspections les plus récentes du lot {lot}" if lot else "500 inspections les plus récentes"
    ui.section("Décisions automatiques et finales", note)
    chart(ui.decision_bars(stats["auto"], stats["final"]))
    c1, c2 = st.columns(2, gap="large")
    with c1:
        ui.section("Décision finale par lot", "barres empilées")
        chart(ui.batch_bars(frame))
    with c2:
        ui.section("Défauts par type", "nombre de défauts localisés")
        if stats["defect_types"]:
            chart(ui.defects_bar(stats["defect_types"]))
        else:
            st.caption("Aucun défaut localisé pour ce périmètre.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        ui.section("Activité et taux de rebut", "volume inspecté et part de rejets dans le temps")
        chart(ui.trend_chart(frame))
    with c2:
        ui.section("Temps de traitement", "répartition des durées d'inférence")
        chart(ui.latency_hist(frame))
    ui.section("Par lot", "synthèse calculée sur le tableau ci-dessus")
    per_lot = (frame.groupby("batch_id")
               .agg(Pièces=("id", "size"), Rejets=("final_status", lambda s: int((s == "Rejet").sum())),
                    À_vérifier=("final_status", lambda s: int((s == "À vérifier").sum())),
                    Score_moyen=("anomaly_score", "mean"), Temps_moyen_ms=("latency_ms", "mean"))
               .reset_index().rename(columns={"batch_id": "Lot"})
               .sort_values("Pièces", ascending=False))
    per_lot["Taux de rebut (%)"] = (100 * per_lot["Rejets"] / per_lot["Pièces"]).round(1)
    st.dataframe(per_lot.round(1), hide_index=True, width="stretch",
                 column_config={"Lot": st.column_config.TextColumn("Lot"), "Pièces": st.column_config.NumberColumn("Pièces", format="%d"),
                                 "Rejets": st.column_config.NumberColumn("Rejets", format="%d"),
                                 "À_vérifier": st.column_config.NumberColumn("À vérifier", format="%d"),
                                 "Score_moyen": st.column_config.NumberColumn("Score moyen", format="%.1f"),
                                 "Temps_moyen_ms": st.column_config.NumberColumn("Temps moyen (ms)", format="%d"),
                                 "Taux de rebut (%)": st.column_config.NumberColumn("Taux de rebut (%)", format="%.1f%%")})


def wait_report(report_id: int, seconds: int = 240) -> dict | None:
    """Attend la fin de la génération d'un rapport (le LLM local peut être long)."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        report, _ = api.report(report_id)
        if report is None or report.get("status") in ("done", "error"):
            return report
        time.sleep(1)
    return report


def rapports() -> None:
    ui.start("Rapports qualité", "Rapport HTML par lot : chiffres calculés en base, commentaire rédigé par le LLM local "
                                 "ou de secours")
    c1, c2 = st.columns([1.8, 1], vertical_alignment="bottom")
    with c1:
        lot, err = lot_select("rapport_lot", "Lot à synthétiser", all_lots=False,
                              help="Un rapport porte sur un lot entier : il faut au moins une inspection dans ce lot.")
    with c2:
        go = st.button("Générer le rapport", icon=":material/summarize:", type="primary", width="stretch",
                       disabled=bool(err) or not lot)
    if err:
        api.show_error(err)
    if go:
        created, err = api.create_report(lot)
        if api.show_error(err):
            pass
        else:
            with st.spinner("Génération en cours… le commentaire du LLM local peut prendre jusqu'à 3 minutes."):
                done = wait_report(created["id"])
            if done and done.get("status") == "done":
                st.toast(f"Rapport n° {done['id']} du lot {done['batch_id']} prêt.", icon=":material/task_alt:")
                st.session_state["rapport_choisi"] = created["id"]     # le rapport affiché devient le rapport neuf
            elif done and done.get("status") == "error":
                st.error(f"Le rapport a échoué : {done.get('error')}", icon=":material/error:")
            else:
                st.warning("Le rapport est encore en génération : rechargez la page dans un instant.", icon=":material/hourglass:")
    reports, err = api.reports()
    if api.show_error(err):
        return
    if not reports:
        with ui.card("qv-card-rapports"):
            st.markdown("**Ce que contient un rapport de lot**\n\n"
                        "- Les volumes contrôlés, la répartition des décisions et le taux de rebut du lot.\n"
                        "- Les types de défauts localisés et les performances des modèles sur ce lot.\n"
                        "- Un commentaire de synthèse rédigé par le LLM local (Ollama), dont les chiffres sont "
                        "vérifiés contre la base ; un texte fixe le remplace si le LLM est indisponible.\n"
                        "- Une mise en page HTML imprimable, téléchargeable pour archivage qualité.")
        ui.banner("info", "Aucun rapport pour l'instant : choisissez un lot puis « Générer le rapport ».")
        return
    state = {"pending": "En cours", "done": "Prêt", "error": "Échec"}
    source = {"llm": "LLM local", "modele_fixe": "Texte de secours"}
    rows = [{"N°": r["id"], "Lot": r["batch_id"], "Généré le": ui.when(r["generated_at"]),
             "Pièces": r["total_inspected"], "Rejets": r["rejected_count"],
             "Taux de rebut (%)": round(r["defect_rate"], 1) if r["defect_rate"] is not None else None,
             "Commentaire": source.get(r["summary_source"], r["summary_source"] or "—"),
             "Statut": state.get(r["status"], r["status"])} for r in reports]
    ui.section("Rapports enregistrés", "du plus récent au plus ancien")
    st.dataframe(pd.DataFrame(rows, dtype=object), hide_index=True, width="stretch",
                 height=max(70, min(260, 35 * len(rows) + 40)),
                 column_config={"N°": st.column_config.NumberColumn("N°", format="%d"),
                                "Pièces": st.column_config.NumberColumn("Pièces", format="%d"),
                                "Rejets": st.column_config.NumberColumn("Rejets", format="%d"),
                                "Taux de rebut (%)": st.column_config.NumberColumn("Taux de rebut (%)", format="%.1f%%")})
    ids = [r["id"] for r in reports]
    if st.session_state.get("rapport_choisi") not in ids:     # premier affichage, ou rapport disparu de la liste
        st.session_state["rapport_choisi"] = ids[0]
    chosen = st.selectbox("Rapport affiché", ids, key="rapport_choisi",
                          format_func=lambda i: f"n° {i} · {next((r['batch_id'] for r in reports if r['id'] == i), '')}"
                          f" · {ui.when(next((r['generated_at'] for r in reports if r['id'] == i), ''))[:16]}")
    report = next(r for r in reports if r["id"] == chosen)
    comment = {"llm": "rédigé par le LLM local, chiffres contrôlés",
               "modele_fixe": "modèle de texte fixe (LLM local indisponible ou texte incohérent)"}.get(
        report["summary_source"], report["summary_source"] or "-")
    ui.facts([("Lot", report["batch_id"]), ("Généré le", ui.when(report["generated_at"])),
              ("Statut", state.get(report["status"], report["status"])), ("Pièces inspectées", nb(report["total_inspected"])),
              ("Rejets", nb(report["rejected_count"])), ("Taux de rebut", f"{nb(report['defect_rate'], 1)} %"),
              ("Source du commentaire", comment)])
    if report["status"] == "error":
        st.error(f"Le rapport a échoué : {report.get('error') or 'erreur inconnue'}", icon=":material/error:")
        return
    if report["status"] != "done":
        st.info("Rapport en cours de génération : rechargez la page dans un instant.", icon=":material/hourglass:")
        return
    if report["summary_source"] != "llm":
        ui.banner("info", "Le commentaire est un texte de secours : le serveur Ollama est injoignable "
                          "(<code>OLLAMA_URL</code>) ou le texte du LLM contenait des chiffres absents des statistiques. "
                          "Les chiffres du rapport restent exacts.")
    ui.section("Commentaire de synthèse", source.get(report["summary_source"], ""))
    st.markdown(report["llm_summary"] or "")
    content, err = api.report_html(chosen)
    if api.show_error(err):
        return
    st.download_button("Télécharger le rapport (HTML)", data=content, mime="text/html", icon=":material/download:",
                       file_name=f"rapport_{chosen}_{report['batch_id']}.html", width="stretch")
    ui.section("Aperçu du rapport", "document HTML complet")
    st.components.v1.html(content.decode("utf-8"), height=560, scrolling=True)


def tester() -> None:
    health = ui.start("Tester une image", "Analyse ponctuelle d'une image JPEG ou PNG par les modèles chargés")
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        file = st.file_uploader("Image à contrôler", type=["jpg", "jpeg", "png"], key="test_file")
        data, name = (file.getvalue(), file.name) if file else (None, None)
        bank = samples()
        if not file and bank:
            choice = st.selectbox("Ou une image d'exemple du jeu de démonstration", ["—"] + [p.name for p in bank],
                                  key="test_sample")
            if choice != "—":
                data, name = Path(DEMO_DIR, choice).read_bytes(), choice
    with c2:
        piece = st.text_input("Repère de la pièce", value="", placeholder="PIECE-001", key="test_piece")
        lot = st.text_input("Lot", value="", placeholder="LOT-20261219", key="test_lot")
        ready = bool(data) and bool(health and health.get("models_loaded"))
        go = st.button("Analyser l'image", icon=":material/image_search:", type="primary", width="stretch",
                       disabled=not ready, key="test_go")
        st.caption("Les champs vides prennent un repère et un lot automatiques. L'inspection est enregistrée "
                   "comme un envoi manuel et devient vérifiable.")
        with ui.card("qv-card-etapes"):
            st.markdown("**Comment ça marche**\n\n"
                        "1. Déposez une image, ou choisissez un exemple, puis précisez le repère et le lot.\n"
                        "2. PatchCore produit un score d'anomalie et une carte de chaleur ; YOLO11 localise les défauts.\n"
                        "3. La règle de `models/decision.yaml` donne la décision automatique et l'inspection est "
                        "enregistrée dans la base.\n"
                        "4. Vous tranchez : votre validation ou votre rejet devient la décision finale de la pièce.")
    if not data:
        return
    st.image(data, caption=f"Image à analyser : {name}", width=340)
    if go:
        result, err = api.create_inspection(data, name, piece.strip(), lot.strip())
        if api.show_error(err):
            return
        st.session_state["test_result"] = {"id": result["id"], "name": name, "size": len(data)}
        st.toast(f"Pièce {result['piece_id']} : décision « {ui.LABELS[result['auto_status']]} ».",
                 icon=":material/task_alt:")
        st.rerun()
    done = st.session_state.get("test_result")
    if not (done and (done["name"], done["size"]) == (name, len(data))):
        return
    item, err = api.inspection(done["id"])
    if api.show_error(err):
        return
    if item:
        ui.section(f"Résultat · inspection n° {item['id']}", "cartes produites par les modèles")
        detail(item, review=True)
