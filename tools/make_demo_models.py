"""Construit un kit de modèles de démonstration dans models/ à partir des images de data/demo.

ATTENTION : c'est un kit de démonstration technique, pas un modèle de production. Il sert à lancer
l'application et à découvrir le tableau de bord quand les modèles entraînés (notebooks) ne sont pas
disponibles. PatchCore est ajusté sur les images elles-mêmes (banque de patchs par coreset), YOLO11n est
entraîné sur des pseudo-annotations déduites de la carte d'anomalie, et les seuils sont calibrés pour
obtenir un mélange de décisions sur ces images. N'en tirez aucune conclusion sur la qualité du contrôle.

Usage (depuis la racine du projet, dépendances du backend installées) :
    python tools/make_demo_models.py --demo-dir data/demo --out models
ou avec Docker Compose :
    docker compose run --rm demo-models
"""
from __future__ import annotations

import argparse
import shutil
import statistics
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
import yaml
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))                  # pour app.vision (Inspector, decide)

SIZE = 256                                                 # même prétraitement que backend/app/vision.py
TRANSFORM = v2.Compose([v2.Resize((SIZE, SIZE), antialias=True),
                       v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
TARGET = {"CONFORME": 0.55, "A_VERIFIER": 0.25, "REJET": 0.20}   # mélange recherché sur les images de démo
DEFECT_CLASS = "defaut"
# Poids ImageNet de torchvision (download.pytorch.org, déjà utilisé par l'image Docker pour PyTorch)
IMAGENET = {"wide_resnet50_2": torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1,
            "resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
            "resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V1}


def load(path: Path) -> tuple[np.ndarray, torch.Tensor]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Image illisible : {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = TRANSFORM(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255).unsqueeze(0)
    return bgr, x


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def build_bank(images: list[Path], backbone: str, layers: list[str], ratio: float):
    """Banque de patchs PatchCore (coreset) construite sur les images données."""
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    if backbone not in IMAGENET:
        raise SystemExit(f"Backbone de démonstration inconnu : {backbone} (choix : {sorted(IMAGENET)})")
    model = PatchcoreModel(layers=layers, backbone=backbone, pre_trained=False)
    model.feature_extractor.feature_extractor.load_state_dict(IMAGENET[backbone].get_state_dict(progress=True),
                                                              strict=False)
    model.train()
    with torch.no_grad():
        for path in images:
            _, x = load(path)
            model.embedding_store.append(model(x)[::2])     # 1 patch sur 2 : banque plus légère
        model.subsample_embedding(sampling_ratio=ratio)
    log(f"banque : {tuple(model.memory_bank.shape)[0]} patchs ({len(images)} images)")
    return model.eval()


def score(model, images: list[Path]) -> list[tuple[Path, float, np.ndarray]]:
    """Image, score d'anomalie et carte d'anomalie (256 x 256) de chaque image."""
    out = []
    with torch.no_grad():
        for path in images:
            _, x = load(path)
            result = model(x)
            out.append((path, float(result.pred_score.reshape(-1)[0]),
                        result.anomaly_map.reshape(result.anomaly_map.shape[-2:]).numpy()))
    return out


def pseudo_boxes(anomaly_map: np.ndarray, image_size: tuple[int, int]) -> list[list[int]]:
    """Boîtes (x1, y1, x2, y2) des plus grandes zones anomales de la carte, en pixels de l'image."""
    hot = (anomaly_map > np.quantile(anomaly_map, 0.985)).astype(np.uint8)
    hot = cv2.dilate(hot, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(hot)
    areas = sorted((area, x, y, w, h) for x, y, w, h, area in stats[1:] if area >= 12)
    height, width = image_size
    return [[int(x * width / SIZE), int(y * height / SIZE),
             int((x + w) * width / SIZE), int((y + h) * height / SIZE)]
            for area, x, y, w, h in sorted(areas, reverse=True)[:3]]


def write_yolo_dataset(work: Path, images: list[Path], maps: dict[Path, np.ndarray]) -> Path:
    """Jeu de données YOLO : images + étiquettes normalisées déduites des cartes d'anomalie."""
    for sub in ("images", "labels"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    with_boxes = 0
    for path in images:
        shutil.copy(path, work / "images" / f"{path.stem}.jpg")
        height, width = cv2.imread(str(path)).shape[:2]
        lines = []
        for x1, y1, x2, y2 in pseudo_boxes(maps[path], (height, width)):
            w, h = x2 - x1, y2 - y1
            lines.append(f"0 {(x1 + w / 2) / width:.4f} {(y1 + h / 2) / height:.4f} {w / width:.4f} {h / height:.4f}")
        with_boxes += bool(lines)
        (work / "labels" / f"{path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"pseudo-annotations : {with_boxes} images sur {len(images)} ont au moins une boîte « {DEFECT_CLASS} »")
    data = work / "data.yaml"
    data.write_text(f"path: {work.as_posix()}\ntrain: images\nval: images\nnames:\n  0: {DEFECT_CLASS}\n",
                    encoding="utf-8")
    return data


def calibrate(pairs: list[tuple[float, float]]) -> tuple[dict, dict]:
    """Seuils dont les décisions se rapprochent le plus du mélange recherché."""
    from app.vision import decide

    scores = [p[0] for p in pairs]
    confs = [p[1] for p in pairs if p[1] > 0] or [1.0]
    best = None
    for q_check in range(40, 90, 5):                        # percentile « à vérifier » de chaque modèle
        for q_reject in range(q_check + 5, 96, 5):           # percentile « rejet » de chaque modèle
            cfg = {"patchcore_bas": float(np.quantile(scores, q_check / 100)),
                   "patchcore_haut": float(np.quantile(scores, q_reject / 100)),
                   "yolo_bas": float(np.quantile(confs, q_check / 100)),
                   "yolo_haut": float(np.quantile(confs, q_reject / 100))}
            counts = {k: 0 for k in TARGET}
            for score, conf in pairs:
                counts[decide(score, conf, cfg)] += 1
            distance = sum(abs(counts[k] / len(pairs) - share) for k, share in TARGET.items())
            if best is None or distance < best[0]:
                best = (distance, cfg, counts)
    return best[1], best[2] | {"ecart_au_melange": round(best[0], 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo-dir", default=str(ROOT / "data" / "demo"))
    parser.add_argument("--out", default=str(ROOT / "models"))
    parser.add_argument("--backbone", default="wide_resnet50_2", help="doit valoir PATCHCORE_BACKBONE de l'API")
    parser.add_argument("--layers", default="layer2,layer3", help="doit valoir PATCHCORE_LAYERS de l'API")
    parser.add_argument("--epochs", type=int, default=12, help="époques d'entraînement de YOLO11n")
    parser.add_argument("--overwrite", action="store_true", help="remplace des fichiers existants")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    existing = [n for n in ("patchcore.ckpt", "yolo.pt", "decision.yaml") if (out / n).exists()]
    if existing and not args.overwrite:
        sys.exit(f"{out} contient déjà {', '.join(existing)} : ajoutez --overwrite pour les remplacer "
                 "(ou choisissez un autre --out : ce sont peut-être vos vrais modèles).")

    images = sorted(Path(args.demo_dir).glob("*.jp*g"))
    if len(images) < 20:
        sys.exit(f"Il faut au moins 20 images dans {args.demo_dir} pour construire un kit de démonstration.")
    fold_a, fold_b = images[::2], images[1::2]
    layers = args.layers.split(",")
    torch.manual_seed(0)

    log("1/5  deux banques de patchs PatchCore (backbone ImageNet + coreset sur la moitié des images)")
    bank_a = build_bank(fold_a, args.backbone, layers, 0.08)
    bank_b = build_bank(fold_b, args.backbone, layers, 0.08)

    log("2/5  scores croisés (chaque image est évaluée par la banque construite sans elle)")
    maps = {p: m for p, _, m in score(bank_a, fold_b)} | {p: m for p, _, m in score(bank_b, fold_a)}

    log("3/5  pseudo-annotations puis entraînement de YOLO11n (télécharge yolo11n.pt la première fois)")
    from ultralytics import YOLO

    work = out / "_demo_build"
    shutil.rmtree(work, ignore_errors=True)
    data = write_yolo_dataset(work, images, maps)
    yolo = YOLO("yolo11n.pt")
    yolo.train(data=str(data), epochs=args.epochs, imgsz=320, batch=4, device="cpu", workers=0, seed=0,
               project=str(work / "runs"), name="yolo_demo", exist_ok=True, verbose=False, plots=False)
    shutil.copy(Path(yolo.trainer.best), out / "yolo.pt")

    log("4/5  banque finale (réunion des deux), puis calibrage des seuils sur les images de démonstration")
    bank_b.memory_bank = torch.vstack([bank_a.memory_bank, bank_b.memory_bank])
    torch.save({"state_dict": {"model." + k: v for k, v in bank_b.state_dict().items()}}, out / "patchcore.ckpt")
    del bank_a, bank_b
    base = {"patchcore_image_size": SIZE, "yolo_imgsz": 320, "yolo_conf_min": 0.05}
    (out / "decision.yaml").write_text(yaml.safe_dump(
        {"patchcore_bas": 1e9, "patchcore_haut": 1e9, "yolo_bas": 1e9, "yolo_haut": 1e9, **base}), encoding="utf-8")
    from app.vision import Inspector

    inspector = Inspector(out, args.backbone, layers)
    pairs, latencies = [], []
    for path in images:
        result = inspector.inspect(load(path)[0])
        pairs.append((result.score, result.yolo_max))
        latencies.append(result.latency_ms)
    cfg, distribution = calibrate(pairs)
    (out / "decision.yaml").write_text(yaml.safe_dump({**cfg, **base}, sort_keys=False), encoding="utf-8")

    log("5/5  vérification avec les seuils définitifs")
    inspector = Inspector(out, args.backbone, layers)
    final: dict[str, int] = {}
    for path in images:
        status = inspector.inspect(load(path)[0]).status
        final[status] = final.get(status, 0) + 1
    shutil.rmtree(work, ignore_errors=True)
    (out / "MODELES_DEMO.txt").write_text(
        "KIT DE DÉMONSTRATION (pas un modèle de production)\n"
        f"Construit le {datetime.now():%Y-%m-%d %H:%M} par tools/make_demo_models.py\n"
        f"Images : {len(images)} de {args.demo_dir}\n"
        f"Backbone PatchCore : {args.backbone}, couches {layers}\n"
        f"YOLO11n : {args.epochs} époques, pseudo-annotations des cartes d'anomalie, classe « {DEFECT_CLASS} »\n"
        f"Décisions sur les images de démonstration : {final}\n"
        f"Temps d'inférence moyen sur la machine de construction : {statistics.mean(latencies):.0f} ms\n",
        encoding="utf-8")
    log(f"décisions obtenues : {final}")
    log(f"temps d'inférence moyen sur cette machine : {statistics.mean(latencies):.0f} ms")
    log(f"kit écrit dans {out} : patchcore.ckpt, yolo.pt, decision.yaml, MODELES_DEMO.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
