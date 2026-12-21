"""Tableau de bord du système d'inspection visuelle : contrôle qualité des pièces de fonderie.

Lancement depuis la racine du projet (API_URL et API_KEY lues dans l'environnement ou le fichier .env) :
    python run_local.py dashboard            (ou : docker compose up -d --build, puis http://localhost:8501)
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                        # utile quand l'app est lancée depuis un autre dossier

import api  # noqa: E402
import views  # noqa: E402

PAGES = [
    st.Page(views.accueil, title="Vue d'ensemble", icon=":material/space_dashboard:", url_path="accueil", default=True),
    st.Page(views.a_verifier, title="À vérifier", icon=":material/rule:", url_path="a-verifier"),
    st.Page(views.historique, title="Historique", icon=":material/history:", url_path="historique"),
    st.Page(views.statistiques, title="Statistiques", icon=":material/monitoring:", url_path="statistiques"),
    st.Page(views.rapports, title="Rapports", icon=":material/description:", url_path="rapports"),
    st.Page(views.tester, title="Tester une image", icon=":material/image_search:", url_path="tester"),
]


def sidebar_footer() -> None:
    health, _ = api.health()

    def row(name: str, tone: str, text: str) -> str:
        return f'<div class="qv-side-row qv-{tone}">{name}<b>{text}</b></div>'

    models = bool(health and health.get("models_loaded"))
    mqtt = bool(health and health.get("mqtt"))
    with st.sidebar:
        st.text_input("Opérateur", key="reviewer", placeholder="Nom ou matricule",
                      help="Enregistré avec chaque décision prise dans l'application")
        st.html('<div class="qv-side"><div class="qv-side-title">État des services</div>'
                + row("API", "ok" if health else "crit", "en ligne" if health else "injoignable")
                + row("Modèles", "ok" if models else "warn", "chargés" if models else "non chargés")
                + row("MQTT", "ok" if mqtt else "off", "actif" if mqtt else "inactif")
                + f'<div class="qv-side-url">API : {html.escape(api.API)}</div></div>')


def main() -> None:
    st.set_page_config(page_title="Casting · Contrôle qualité", page_icon=":material/factory:", layout="wide")
    st.logo(str(HERE / "brand.png"), size="large")
    pages = st.navigation(PAGES, position="sidebar", expanded=True)
    sidebar_footer()
    pages.run()


main()
