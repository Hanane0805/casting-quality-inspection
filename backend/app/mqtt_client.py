"""Pont MQTT : reçoit les déclenchements, publie résultats et alertes. Désactivé si MQTT_HOST est vide."""
from __future__ import annotations

import json
import logging
import queue
import threading
from typing import Callable

log = logging.getLogger("mqtt")


class MqttBridge:
    def __init__(self, settings, on_trigger: Callable[[dict], None] | None = None):
        self.s = settings
        self.enabled = bool(settings.mqtt_host)
        self.on_trigger = on_trigger
        self.client = None
        self.jobs: queue.Queue = queue.Queue(maxsize=1000)
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        if not self.enabled:
            log.info("MQTT désactivé (MQTT_HOST vide)")
            return
        import paho.mqtt.client as mqtt

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="casting-api")
        if self.s.mqtt_user:
            self.client.username_pw_set(self.s.mqtt_user, self.s.mqtt_password)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        self.client.connect_async(self.s.mqtt_host, self.s.mqtt_port, keepalive=30)
        self.client.loop_start()
        self._worker = threading.Thread(target=self._work, daemon=True)
        self._worker.start()

    def stop(self) -> None:
        if self.client is not None:
            self.client.loop_stop()
            self.client.disconnect()

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        log.info("MQTT connecté (%s)", reason_code)
        client.subscribe(self.s.topic_trigger, qos=1)

    def _on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("objet JSON attendu")
            self.jobs.put_nowait(payload)
        except Exception as exc:                       # message mal formé : on l'ignore
            log.warning("Message MQTT ignoré : %s", exc)

    def _work(self):                                   # traitement hors de la boucle réseau
        while True:
            payload = self.jobs.get()
            try:
                if self.on_trigger:
                    self.on_trigger(payload)
            except Exception:
                log.exception("Erreur de traitement d'un déclenchement")

    def publish(self, topic: str, payload: dict) -> bool:
        if not self.enabled or self.client is None:
            return False
        info = self.client.publish(topic, json.dumps(payload, default=str), qos=1)
        return info.rc == 0
