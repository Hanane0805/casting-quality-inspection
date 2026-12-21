"""Tests de la règle de décision et du texte de secours des rapports (sans modèles ni base de données).

Lancement depuis la racine du projet (mêmes variables que l'API pour l'import de vision.py) :
    PATCHCORE_BACKBONE=wide_resnet50_2 PATCHCORE_LAYERS=layer2,layer3 python -m pytest tests -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.reporting import fixed_summary, numbers_are_consistent  # noqa: E402
from app.vision import A_VERIFIER, CONFORME, REJET, decide  # noqa: E402

CFG = {"patchcore_haut": 12.0, "patchcore_bas": 6.0, "yolo_haut": 0.6, "yolo_bas": 0.3}
STATS = {"batch_id": "LOT-1", "total": 20, "rejected": 5, "to_check": 8, "pending": 3, "corrected": 1,
         "defect_rate_pct": 25.0, "defect_types": {"soufflure": 4}}


def test_decide():
    assert decide(15.0, 0.1, CFG) == REJET           # score PatchCore au-dessus du seuil haut
    assert decide(1.0, 0.9, CFG) == REJET             # confiance YOLO au-dessus du seuil haut
    assert decide(8.0, 0.1, CFG) == A_VERIFIER         # zone intermédiaire du score
    assert decide(1.0, 0.4, CFG) == A_VERIFIER         # zone intermédiaire de la confiance
    assert decide(2.0, 0.1, CFG) == CONFORME


def test_fixed_summary():
    text = fixed_summary(STATS)
    assert numbers_are_consistent(text, STATS)        # tous les chiffres du texte viennent des statistiques
    assert fixed_summary({**STATS, "total": 0}) == "Aucune pièce n'a été inspectée pour le lot LOT-1."


def test_invented_number_is_detected():
    assert not numbers_are_consistent("Le lot compte 20 pièces dont 7 rejetées.", STATS)
