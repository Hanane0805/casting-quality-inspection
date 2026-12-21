"""Configuration lue dans les variables d'environnement (voir .env.example)."""
import os
from pathlib import Path


def _bool(name: str, default: str = "false") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "oui"}


class Settings:
    def __init__(self) -> None:
        env = os.environ.get
        self.database_url = env("DATABASE_URL", "sqlite:///./local.db")
        self.api_key = env("API_KEY", "")                      # vide = pas d'authentification (tests locaux)
        self.models_dir = Path(env("MODELS_DIR", "/models"))
        self.storage_dir = Path(env("STORAGE_DIR", "/data/storage"))
        self.reports_dir = Path(env("REPORTS_DIR", "/data/reports"))
        self.demo_dir = Path(env("DEMO_DIR", "/data/demo"))     # seul dossier lisible via MQTT
        self.patchcore_backbone = env("PATCHCORE_BACKBONE", "wide_resnet50_2")
        self.patchcore_layers = env("PATCHCORE_LAYERS", "layer2,layer3").split(",")
        self.model_version = env("MODEL_VERSION", "patchcore+yolo11n-v1")
        self.max_upload_mb = int(env("MAX_UPLOAD_MB", "10"))
        # MQTT (MQTT_HOST vide = désactivé)
        self.mqtt_host = env("MQTT_HOST", "")
        self.mqtt_port = int(env("MQTT_PORT", "1883"))
        self.mqtt_user = env("MQTT_USER", "")
        self.mqtt_password = env("MQTT_PASSWORD", "")
        self.topic_trigger = env("TOPIC_TRIGGER", "line1/trigger")
        self.topic_result = env("TOPIC_RESULT", "line1/result")
        self.topic_alert = env("TOPIC_ALERT", "line1/alert")
        # Alerte de lot : plus de 10 % de rejets sur les 50 dernières pièces
        self.batch_alert_window = int(env("BATCH_ALERT_WINDOW", "50"))
        self.batch_alert_rate = float(env("BATCH_ALERT_RATE", "0.10"))
        self.batch_alert_min = int(env("BATCH_ALERT_MIN", "10"))
        self.batch_alert_cooldown_s = int(env("BATCH_ALERT_COOLDOWN_S", "600"))
        # LLM local
        self.ollama_url = env("OLLAMA_URL", "http://ollama:11434")
        self.ollama_model = env("OLLAMA_MODEL", "qwen2.5:3b")
        self.ollama_timeout_s = int(env("OLLAMA_TIMEOUT_S", "180"))
        self.require_models = _bool("REQUIRE_MODELS", "true")


def get_settings() -> Settings:
    return Settings()
