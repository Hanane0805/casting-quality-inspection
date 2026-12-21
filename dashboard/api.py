"""Client HTTP du tableau de bord : appels à l'API FastAPI avec la clé API.

Chaque fonction de lecture renvoie (données, erreur) : données=None si l'appel a échoué et erreur est
le message à afficher. Les lectures sont mises en cache quelques secondes pour naviguer sans recharger.
"""
from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.environ.get("API_URL", "http://api:8000").rstrip("/")
HEADERS = {"X-API-Key": os.environ.get("API_KEY", "")}
STATUSES = ("CONFORME", "A_VERIFIER", "REJET")


def call(method: str, path: str, timeout: float = 30, **kwargs) -> tuple[httpx.Response | None, str | None]:
    """Requête vers l'API ; renvoie (réponse, None) ou (None, message d'erreur)."""
    try:
        r = httpx.request(method, f"{API}{path}", headers=HEADERS, timeout=timeout, **kwargs)
    except httpx.HTTPError as exc:
        return None, f"API injoignable sur `{API}` ({exc.__class__.__name__}). Vérifiez que le service `api` tourne."
    if r.status_code == 401:
        return None, "Clé API refusée (401) : `API_KEY` du tableau de bord diffère de celle de l'API."
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", "")
        except ValueError:
            detail = ""
        return None, f"L'API a répondu {r.status_code} sur `{path}`{f' : {detail}' if detail else ''}."
    return r, None


def _fetch(path: str, params: dict | None = None, timeout: float = 30) -> tuple | None:
    """GET → (données, None) ou (None, erreur) ; une image ou un document HTML est renvoyé en octets."""
    r, err = call("GET", path, timeout=timeout, params=params)
    if r is None:
        return None, err
    kind = r.headers.get("content-type", "")
    if kind.startswith(("image/", "text/html")):
        return r.content, None
    try:
        return r.json(), None
    except ValueError:
        return None, f"L'API a renvoyé un contenu illisible sur `{path}` ({kind or 'type inconnu'})."


def show_error(error: str | None) -> bool:
    """Affiche un encadré d'erreur ; renvoie True s'il y avait une erreur."""
    if error:
        st.error(error, icon=":material/error:")
        return True
    return False


def invalidate() -> None:
    """Vide les caches après une écriture (revue, inspection, rapport)."""
    st.cache_data.clear()


@st.cache_data(ttl=5, show_spinner=False)
def health() -> tuple[dict | None, str | None]:
    return _fetch("/health")


@st.cache_data(ttl=10, show_spinner=False)
def stats(batch_id: str = "") -> tuple[dict | None, str | None]:
    return _fetch("/api/v1/stats", {"batch_id": batch_id} if batch_id else None)


@st.cache_data(ttl=10, show_spinner=False)
def inspections(limit: int = 200, offset: int = 0, batch_id: str = "", status: str = "",
                pending_review: bool = False) -> tuple[list | None, str | None]:
    params = {"limit": limit, "offset": offset}
    for key, value in (("batch_id", batch_id), ("status", status), ("pending_review", pending_review)):
        if value:
            params[key] = "true" if value is True else value
    return _fetch("/api/v1/inspections", params)


@st.cache_data(ttl=600, show_spinner=False)
def image(inspection_id: int, kind: str) -> tuple[bytes | None, str | None]:
    return _fetch(f"/api/v1/inspections/{inspection_id}/image", {"kind": kind})


@st.cache_data(ttl=10, show_spinner=False)
def reports() -> tuple[list | None, str | None]:
    return _fetch("/api/v1/reports")


def report(report_id: int) -> tuple[dict | None, str | None]:
    """Pas de cache : sert à suivre l'état d'un rapport en cours de génération."""
    return _fetch(f"/api/v1/reports/{report_id}")


def inspection(inspection_id: int) -> tuple[dict | None, str | None]:
    """Pas de cache : lu juste après une inspection manuelle."""
    return _fetch(f"/api/v1/inspections/{inspection_id}")


@st.cache_data(ttl=600, show_spinner=False)
def report_html(report_id: int) -> tuple[bytes | None, str | None]:
    return _fetch(f"/api/v1/reports/{report_id}/html")


@st.cache_data(ttl=15, show_spinner=False)
def batches() -> tuple[list[str], str | None]:
    """Identifiants de lot des 500 dernières inspections, du plus récent au plus ancien."""
    items, err = inspections(500)
    if err:
        return [], err
    return list(dict.fromkeys(i["batch_id"] for i in items or [])), None


def create_review(inspection_id: int, reviewer: str, decision: str, comment: str) -> str | None:
    r, err = call("POST", f"/api/v1/inspections/{inspection_id}/review",
                  json={"reviewer": reviewer, "decision": decision, "comment": comment})
    invalidate()
    return err


def create_inspection(content: bytes, name: str, piece_id: str, batch_id: str) -> tuple[dict | None, str | None]:
    if not content:
        return None, "Fichier vide."
    mime = "image/png" if name.lower().endswith(".png") else "image/jpeg"
    r, err = call("POST", "/api/v1/inspections", timeout=180,
                  files={"file": (name, content, mime)},
                  data={"piece_id": piece_id, "batch_id": batch_id, "camera_id": "manuel"})
    invalidate()
    if r is None:
        if err and "503" in err:
            err = ("Les modèles ne sont pas chargés par l'API. Placez `patchcore.ckpt`, `yolo.pt` et "
                   "`decision.yaml` dans `models/`, puis `docker compose restart api`.")
        return None, err
    return r.json(), None


def create_report(batch_id: str) -> tuple[dict | None, str | None]:
    r, err = call("POST", "/api/v1/reports", json={"batch_id": batch_id})
    invalidate()
    return (r.json(), None) if r is not None else (None, err)
