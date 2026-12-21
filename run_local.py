"""Lancement sans Docker (API, tableau de bord, simulateur) : python run_local.py {api|dashboard|simulator}

Utile pour tester ou développer sur sa machine. Moins de services qu'avec Docker :
base SQLite au lieu de PostgreSQL, MQTT et Ollama désactivés sauf s'ils sont déjà installés
sur la machine. Les variables déjà définies dans l'environnement sont prioritaires sur .env.

  python run_local.py api --port 8000             API FastAPI (SQLite, modèles de ./models)
  python run_local.py dashboard --port 8501       tableau de bord (il appelle l'API sur --api-port)
  python run_local.py simulator -- --batch LOT-1  images de data/demo envoyées à l'API
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_env(path: Path) -> dict:
    """Lecture minimale d'un fichier .env (KEY=VALUE, # pour un commentaire)."""
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def native_env(api_port: int, mqtt: str | None) -> None:
    """Applique .env (sans écraser l'environnement) puis les réglages valables hors Docker."""
    for key, value in load_env(ROOT / ".env").items():
        os.environ.setdefault(key, value)
    data = ROOT / "data"
    for key, value in {
        "DATABASE_URL": f"sqlite:///{data / 'casting_local.db'}",
        "MODELS_DIR": str(ROOT / "models"),
        "STORAGE_DIR": str(data / "storage"),
        "REPORTS_DIR": str(data / "reports"),
        "DEMO_DIR": str(data / "demo"),
        "OLLAMA_URL": "http://127.0.0.1:11434",
    }.items():
        os.environ.setdefault(key, value)
    if mqtt:                                   # MQTT désactivé sauf demande explicite
        host, _, port = mqtt.partition(":")
        os.environ["MQTT_HOST"], os.environ["MQTT_PORT"] = host, port or "1883"
    else:
        os.environ["MQTT_HOST"] = ""
    os.environ["API_URL"] = f"http://127.0.0.1:{api_port}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=["api", "dashboard", "simulator"])
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--api-port", type=int, default=8000, help="port de l'API appelée par le tableau de bord")
    parser.add_argument("--mqtt", default=None, metavar="HOTE[:PORT]", help="active MQTT (ex. 127.0.0.1:1883)")
    args, simulator_args = parser.parse_known_args()
    if simulator_args[:1] == ["--"]:             # « -- » sert à séparer, il n'est pas transmis au simulateur
        simulator_args = simulator_args[1:]
    if args.target == "api":
        native_env(args.port or 8000, args.mqtt)
        import uvicorn
        uvicorn.run("app.main:app", host=args.host or "127.0.0.1", port=args.port or 8000, app_dir=str(ROOT / "backend"))
        return 0
    if args.target == "dashboard":
        native_env(args.api_port, None)
        cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard" / "app.py"),
               "--server.address", args.host or "127.0.0.1", "--server.port", str(args.port or 8501),
               "--server.headless", "true", "--browser.gatherUsageStats", "false"]
        return subprocess.call(cmd, cwd=ROOT / "dashboard")   # lit dashboard/.streamlit/config.toml (thème)
    native_env(args.api_port, args.mqtt)
    cmd = [sys.executable, str(ROOT / "simulator" / "simulator.py"), "--api", f"http://127.0.0.1:{args.api_port}",
           *simulator_args]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
