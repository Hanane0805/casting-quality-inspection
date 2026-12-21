"""Inférence : PatchCore (anomalies) + YOLO11 (défauts localisés) + décision combinée.

Le prétraitement est identique à celui des notebooks (aucun CLAHE ni filtre) :
redimensionnement 256x256 puis normalisation ImageNet pour PatchCore, image brute pour YOLO.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torchvision.transforms import v2

CONFORME, A_VERIFIER, REJET = "CONFORME", "A_VERIFIER", "REJET"


def decide(score: float, yolo_max: float, cfg: dict) -> str:
    """Règle du cahier des charges (même fonction que le notebook 04)."""
    if score >= cfg["patchcore_haut"] or yolo_max >= cfg["yolo_haut"]:
        return REJET
    if score >= cfg["patchcore_bas"] or yolo_max >= cfg["yolo_bas"]:
        return A_VERIFIER
    return CONFORME


@dataclass
class Detection:
    defect_type: str
    confidence: float
    bbox: list[float]


@dataclass
class Result:
    status: str
    score: float
    yolo_max: float
    detections: list[Detection] = field(default_factory=list)
    anomaly_map: np.ndarray | None = None
    latency_ms: float = 0.0


class Inspector:
    def __init__(self, models_dir: Path, backbone: str, layers: list[str]):
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel
        from ultralytics import YOLO

        self.cfg = yaml.safe_load((models_dir / "decision.yaml").read_text())
        ck = torch.load(models_dir / "patchcore.ckpt", map_location="cpu", weights_only=False)
        state = {k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
        model = PatchcoreModel(layers=layers, backbone=backbone, pre_trained=False)
        model.memory_bank = state["memory_bank"]          # le tampon est vide à la création
        model.load_state_dict(state, strict=True)          # échoue si le backbone ne correspond pas
        self.patchcore = model.eval()
        size = int(self.cfg.get("patchcore_image_size", 256))
        self.transform = v2.Compose([
            v2.Resize((size, size), antialias=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.yolo = YOLO(str(models_dir / "yolo.pt"))
        self.lock = threading.Lock()                       # un seul calcul à la fois

    def inspect(self, bgr: np.ndarray) -> Result:
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        x = self.transform(x).unsqueeze(0)
        with self.lock, torch.no_grad():
            out = self.patchcore(x)
            res = self.yolo.predict(bgr, imgsz=int(self.cfg.get("yolo_imgsz", 640)),
                                    conf=float(self.cfg.get("yolo_conf_min", 0.05)),
                                    max_det=100, verbose=False)[0]
        score = float(out.pred_score.reshape(-1)[0])
        amap = out.anomaly_map.reshape(out.anomaly_map.shape[-2:]).cpu().numpy()
        boxes = res.boxes
        confs = boxes.conf.cpu().numpy() if len(boxes) else np.array([])
        yolo_max = float(confs.max()) if len(confs) else 0.0
        detections = [
            Detection(str(res.names[int(c)]), float(p), [float(v) for v in b])
            for b, p, c in zip(boxes.xyxy.cpu().numpy(), confs, boxes.cls.cpu().numpy())
            if p >= self.cfg["yolo_bas"]
        ]
        return Result(decide(score, yolo_max, self.cfg), score, yolo_max, detections, amap,
                      (time.perf_counter() - t0) * 1000)

    def draw_annotated(self, bgr: np.ndarray, r: Result) -> np.ndarray:
        img = bgr.copy()
        colour = {REJET: (0, 0, 255), A_VERIFIER: (0, 165, 255), CONFORME: (0, 160, 0)}[r.status]
        for d in r.detections:
            x1, y1, x2, y2 = (int(v) for v in d.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(img, f"{d.defect_type} {d.confidence:.2f}", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        cv2.putText(img, f"{r.status}  score {r.score:.1f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    colour, 2, cv2.LINE_AA)
        return img

    def draw_heatmap(self, bgr: np.ndarray, r: Result) -> np.ndarray:
        h, w = bgr.shape[:2]
        amap = cv2.resize(r.anomaly_map, (w, h))
        lo = 0.5 * self.cfg["patchcore_bas"]
        hi = max(1.2 * self.cfg["patchcore_haut"], float(amap.max()))
        norm = np.clip((amap - lo) / max(hi - lo, 1e-6), 0, 1)
        colour = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.addWeighted(bgr, 0.6, colour, 0.4, 0)
