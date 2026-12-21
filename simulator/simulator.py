"""Simulateur de ligne de production : envoie une par une les images de data/demo à l'API.

  docker compose run --rm simulator --batch LOT-1 --count 20 --interval 1      (par MQTT)
  docker compose run --rm simulator --mode http --batch LOT-1 --count 20       (par HTTP)

Les images sont reprises en boucle si --count dépasse leur nombre. Le résumé s'affiche à la fin.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx

SORTABLE = re.compile(r"(\d+)")
EXTENSIONS = {".jpg", ".jpeg", ".png"}
LABELS = {"CONFORME": "conforme", "A_VERIFIER": "à vérifier", "REJET": "rejet"}


def natural_key(path: Path) -> list:
    """cast_def_0_1046.jpeg après cast_def_0_773.jpeg (tri naturel des numéros)."""
    return [int(t) if t.isdigit() else t for t in SORTABLE.split(path.name)]


def demo_images(demo_dir: str) -> list[Path]:
    files = sorted((p for p in Path(demo_dir).iterdir() if p.suffix.lower() in EXTENSIONS), key=natural_key)
    if not files:
        sys.exit(f"Aucune image dans {demo_dir}")
    return files


def send_http(client: httpx.Client, api: str, path: Path, args, index: int) -> dict:
    r = client.post(f"{api}/api/v1/inspections", data={"piece_id": path.stem, "batch_id": args.batch,
                                                       "camera_id": args.camera},
                    files={"file": (path.name, path.read_bytes(), "image/jpeg")})
    if r.status_code != 200:
        sys.exit(f"API en erreur ({r.status_code}) : {r.text[:200]}")
    return r.json()


def main() -> int:
    env = os.environ.get
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["mqtt", "http"], default="mqtt" if env("MQTT_HOST") else "http",
                        help="par défaut : mqtt si MQTT_HOST est défini, sinon http")
    parser.add_argument("--batch", default=f"LOT-{datetime.now():%Y%m%d-%H%M}", help="identifiant du lot")
    parser.add_argument("--count", type=int, default=20, help="nombre de pièces à envoyer (0 = toutes les images)")
    parser.add_argument("--interval", type=float, default=1.0, help="secondes entre deux pièces")
    parser.add_argument("--camera", default="cam1")
    parser.add_argument("--shuffle", action="store_true", help="ordre des images aléatoire")
    parser.add_argument("--api", default=env("API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--mqtt", default=None, metavar="HOTE[:PORT]", help="remplace MQTT_HOST")
    args = parser.parse_args()

    demo_dir = env("DEMO_DIR", str(Path(__file__).resolve().parents[1] / "data" / "demo"))
    images = demo_images(demo_dir)
    if args.shuffle:
        random.shuffle(images)
    if args.count > 0:
        images = [images[i % len(images)] for i in range(args.count)]
    headers = {"X-API-Key": env("API_KEY", "")}

    if args.mode == "http":                                 # l'API doit avoir chargé ses modèles
        try:
            health = httpx.get(f"{args.api}/health", timeout=10).json()
        except httpx.HTTPError as exc:
            sys.exit(f"API injoignable sur {args.api} : {exc}")
        if not health.get("models_loaded"):
            sys.exit("Les modèles ne sont pas chargés par l'API (voir docker compose logs api).")

    mqtt, connected = None, threading.Event()
    if args.mode == "mqtt":
        import paho.mqtt.client as mqtt_lib

        host, _, port = (args.mqtt or env("MQTT_HOST")).partition(":")
        mqtt = mqtt_lib.Client(mqtt_lib.CallbackAPIVersion.VERSION2,
                               client_id=f"casting-simulator-{os.getpid()}")
        if env("MQTT_USER"):
            mqtt.username_pw_set(env("MQTT_USER"), env("MQTT_PASSWORD"))
        mqtt.on_connect = lambda *_: connected.set()
        mqtt.connect(host, int(port or 1883), keepalive=30)
        mqtt.loop_start()

    statuses, total_ms, failures = Counter(), 0.0, 0
    print(f"{len(images)} pièces du lot {args.batch} à envoyer en mode {args.mode} ({images[0].parent})")
    try:
        with httpx.Client(timeout=120, headers=headers) as client:
            for index, path in enumerate(images, start=1):
                try:
                    if args.mode == "http":
                        out = send_http(client, args.api, path, args, index)
                        statuses[out["auto_status"]] += 1
                        total_ms += out["latency_ms"]
                        print(f"  {index}/{len(images)}  {path.name:28s} {out['auto_status']:10s} "
                              f"score {out['anomaly_score']:.1f}  {out['latency_ms']:.0f} ms")
                    else:
                        if not connected.wait(30):
                            sys.exit(f"Broker MQTT {args.mqtt or env('MQTT_HOST')} injoignable")
                        payload = {"piece_id": path.stem, "batch_id": args.batch,
                                   "camera_id": args.camera, "image_path": str(path)}
                        mqtt.publish(env("TOPIC_TRIGGER", "line1/trigger"), json.dumps(payload), qos=1) \
                            .wait_for_publish(timeout=30)
                        print(f"  {index}/{len(images)}  déclenchement envoyé pour {path.name}")
                except Exception as exc:
                    failures += 1
                    print(f"  {index}/{len(images)}  {path.name} : échec ({exc})")
                if index < len(images):
                    time.sleep(args.interval)
    finally:
        if mqtt is not None:
            mqtt.loop_stop()
            mqtt.disconnect()

    print(f"\nRésumé : {len(images) - failures} pièces traitées, {failures} échec(s)")
    for status, label in LABELS.items():
        if statuses[status]:
            print(f"  {label:12s} {statuses[status]}")
    if statuses:
        print(f"  temps moyen d'inférence : {total_ms / sum(statuses.values()):.0f} ms")
    if args.mode == "mqtt":
        print("Résultats : sujet MQTT line1/result, tableau de bord http://localhost:8501")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
