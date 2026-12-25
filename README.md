# Inspection visuelle IA des pièces de fonderie

> Projet académique : *AI-Based Visual Quality Inspection & Automated Defect Detection*


Application locale : PatchCore (anomalies) + YOLO11 (défauts localisés) → décision CONFORME / À VÉRIFIER / REJET,
enregistrement PostgreSQL, alertes MQTT + n8n, rapports par lot rédigés par un LLM local, tableau de bord Streamlit.

```
Simulateur ──MQTT──▶ API FastAPI ──▶ PostgreSQL
                      │  ├─▶ MQTT line1/result, line1/alert ──▶ n8n ──▶ e-mail
                      │  └─▶ Ollama (Qwen) ──▶ rapport HTML
Tableau de bord ◀─────┘            MLflow : suivi des entraînements
```

## Répartition des rôles

| Membre | Rôle | Travail (IA + Backend/Frontend + Déploiement) | Dossiers principaux |
|---|---|---|---|
| **Morakib Hanane** (A) | Vision par ordinateur et modèles (Core IA) | Collecte et annotation des photos, entraînement de PatchCore et YOLO11, réglage des seuils de détection et mesure des performances (mAP, F1, matrice de confusion) | `backend/app/vision.py`, `notebooks/`, `models/` |
| **Lagmihi Hafsa** (B) | Backend, pipeline IA et automatisation (Full-Stack + MLOps) | **IA :** intégration de l'inférence dans l'API, logique de rapport par lot et suivi des métriques.<br>**Frontend :** page de monitoring technique, simulateur ou vue des alertes et des logs.<br>**Déploiement :** configuration des services backend, MQTT, workflows n8n, base de données PostgreSQL et tests d'intégration | `backend/app/` (autres fichiers), `simulator/`, `infra/`, partie monitoring de `dashboard/` |
| **Farid Farchi** (C) | IA explicable et évaluation, interface et déploiement (Full-Stack + AI/DevOps) | **IA :** visualisation des prédictions (boîtes YOLO, cartes thermiques PatchCore) et collecte du retour de l'opérateur pour améliorer les futurs modèles (réentraînement, faux positifs).<br>**Frontend :** interface principale, fiche de revue de l'opérateur et graphiques de performance.<br>**Déploiement :** orchestration globale avec Docker Compose, variables d'environnement et rédaction du guide d'utilisation (`README.md`) | `dashboard/` (interface principale), `docker-compose.yml`, `.env.example`, `README.md` |

## Attribution des données

Ce projet utilise des jeux de données publics. Merci à leurs auteurs.

**1. Real-life industrial dataset of casting product**
- Auteur : ravirajsinh45 (Kaggle)
- Source : https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product
- Licence : CC BY-NC-ND 4.0 (https://creativecommons.org/licenses/by-nc-nd/4.0/)
- Utilisation : entraînement et évaluation de PatchCore et de la décision combinée. Les images ont été
  réparties en train / validation / test, uniquement pour un usage local non commercial.
  Elles ne sont pas redistribuées dans ce dépôt.

**2. casing_defect_detection (version 2)**
- Auteur : detect casting defect (Roboflow Universe)
- Source : https://universe.roboflow.com/detect-casting-defect/casing_defect_detection
- Licence : CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Utilisation : entraînement de YOLO11n pour localiser les défauts. Les classes ont été regroupées (BlowHoles et Blowholes fusionnées, CastingProduct ignorée).
## Sommaire
1. [Prérequis](#1-prérequis)
2. [Démarrer](#2-démarrer)
3. [Essayer](#3-essayer)
4. [Alertes par e-mail (n8n)](#4-alertes-par-e-mail-n8n)
5. [Règles de décision](#5-règles-de-décision-modelsdecisionyaml)
6. [Notebooks d'entraînement](#6-notebooks-dentraînement-google-colab)
7. [Données, modèles, résultats et licences](#7-données-modèles-résultats-et-licences)
8. [Tests](#8-tests)
9. [Limites connues](#9-limites-connues)
10. [Dépannage](#10-dépannage)

## 1. Prérequis
- **Docker Desktop** (Windows : activer WSL 2). 8 Go de RAM libres au minimum.
- Vos modèles, issus des notebooks, dans le dossier `models/` :
  `patchcore.ckpt`, `yolo.pt`, `decision.yaml` (et `resultat_test.json` pour mémoire).
  Téléchargez-les depuis Google Drive : `casting-quality-inspection/models/`.
- Quelques images de démonstration (de préférence du dossier `data/splits/.../test` de Drive) dans `data/demo/`.

## 2. Démarrer
```bash
copy .env.example .env        # Windows (Linux/macOS : cp)
# ouvrez .env et changez les trois mots de passe et la clé API
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:3b     # une seule fois (~2 Go)
```
Le premier démarrage télécharge beaucoup de données (PyTorch, images Docker) : comptez plusieurs minutes.

**Windows, raccourcis :** double-cliquez sur `lancer.bat` (démarre et ouvre le tableau de bord),
`demo.bat` (envoie les images de `data/demo`) ou `arreter.bat` (arrête sans perdre les données).

| Service | Adresse |
|---|---|
| Tableau de bord | http://localhost:8501 |
| API (documentation Swagger) | http://localhost:8000/docs (bouton *Authorize* : votre `API_KEY`) |
| n8n | http://localhost:5678 |
| MLflow | http://localhost:5000 |

Vérification : `http://localhost:8000/health` doit répondre `"models_loaded": true`.

### Sans Docker (mode natif)
```bash
python -m venv .venv && . .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r backend/requirements.txt -r dashboard/requirements.txt
python run_local.py api --port 8000                 # API sur SQLite local, modèles de ./models
python run_local.py dashboard --port 8501           # tableau de bord sur http://localhost:8501
```
Sans Ollama ni MQTT sur la machine, les rapports utilisent un texte de secours et les alertes MQTT sont désactivées.

### Kit de démonstration
Si vous n'avez pas encore de modèles entraînés, le kit fournit `patchcore.ckpt`, `yolo.pt` et `decision.yaml` à placer
dans `models/` (entraînés sur les images de `data/demo` : résultats indicatifs, voir `models/MODELES_DEMO.txt`).
Avec Docker : `docker compose run --rm demo-models` reconstruit ce kit à partir de `data/demo`.

## 3. Essayer
```bash
# 20 images du dossier data/demo envoyées une par une par MQTT
docker compose run --rm simulator --batch LOT-1 --count 20 --interval 1
# ou directement par HTTP
docker compose run --rm simulator --mode http --batch LOT-1 --count 20
```
Dans le tableau de bord : **À vérifier** (validation par l'opérateur), **Historique**, **Statistiques**,
**Rapports** (génère le rapport du lot). Une seule image : page **Tester une image**.

Le tableau de bord comprend une barre latérale de navigation, des vignettes des dernières pièces
(« Ouvrir la fiche »), un sélecteur de fiche dans l'historique, des indicateurs, des graphiques interactifs,
la revue de l'opérateur et l'aperçu / téléchargement des rapports.

Appel direct de l'API :
```bash
curl -H "X-API-Key: VOTRE_CLE" -F "file=@piece.jpg" -F "batch_id=LOT-1" http://localhost:8000/api/v1/inspections
```

## 4. Alertes par e-mail (n8n)
1. Ouvrez http://localhost:5678 et créez le compte local.
2. Menu **… > Import from file** : fichier `infra/n8n/alerte_rejet.json`
   (le dossier est aussi monté dans le conteneur sous `/workflows`).
3. Nœud **MQTT** : créez les identifiants, hôte `mosquitto`, port `1883`, utilisateur et mot de passe de votre `.env`.
4. Nœud **E-mail** : créez les identifiants SMTP de votre messagerie et adaptez les adresses.
5. Activez le workflow (interrupteur **Active**).

Sujets MQTT : `line1/trigger` (entrée), `line1/result` (résultat de chaque pièce), `line1/alert` (rejet ou taux de rejets élevé).

## 5. Règles de décision (`models/decision.yaml`)
- REJET : score PatchCore ≥ `patchcore_haut` ou confiance YOLO ≥ `yolo_haut`.
- À VÉRIFIER : sinon, score ≥ `patchcore_bas` ou confiance ≥ `yolo_bas`.
- Seuils actuels : PatchCore bas 38,63 / haut 40,16 ; YOLO bas 0,25 / haut 0,50.
- Alerte de lot : plus de 10 % de rejets sur les 50 dernières pièces (variables `BATCH_ALERT_*`), au plus une fois par 10 min.
- Les seuils ont été réglés sur la validation (notebook 04) : ne les modifiez pas pour « améliorer » le test.

## 6. Notebooks d'entraînement (Google Colab)
Exécutez-les dans l'ordre `01` → `02` → `03` → `04`, avec un GPU Colab. Chaque notebook lit et écrit dans le dossier
`casting-quality-inspection/` de Google Drive. Les suivis d'entraînement sont enregistrés dans MLflow.

| Notebook | Rôle | Sorties |
|---|---|---|
| `01_preparation_donnees` | Téléchargement du dataset, regroupement des images quasi identiques, répartition train / validation / test (graine 42) | `data/splits/` |
| `02_patchcore` | PatchCore (`wide_resnet50_2`) entraîné sur les pièces conformes, seuils réglés sur la validation, cartes thermiques | `models/patchcore.ckpt`, `seuils_patchcore.yaml` |
| `03_yolo11` | YOLO11n sur le dataset Roboflow, sans les images de validation et de test, répartition par image d'origine | `models/yolo.pt`, `repartition_yolo.csv` |
| `04_decision_et_test` | Décision combinée, seuils figés, test évalué une seule fois | `models/decision.yaml`, `resultat_test.json` |

## 7. Données, modèles, résultats et licences

### 7.1 Jeux de données
| Usage | Jeu de données | Contenu | Licence |
|---|---|---|---|
| PatchCore et décision finale | [Real-life industrial dataset of casting product](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) (Kaggle, ravirajsinh45), version `casting_512x512` | 519 images conformes, 781 défectueuses (pompe submersible, vue de dessus) | **CC BY-NC-ND 4.0** : [texte de la licence](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| YOLO11 (localisation des défauts) | casing_defect_detection, version 2 (Roboflow Universe, lien dans « Attribution des données » en haut) | 5 742 images après augmentation ×3 (1 004 images d'origine) ; classes : blowholes, burr, mouldDefect, scratch, shrinkage | Voir « Attribution des données » en haut |

**Les images ne sont pas incluses dans ce dépôt.** Téléchargez-les depuis les liens ci-dessus et respectez les licences :
- CC BY-NC-ND 4.0 : attribution obligatoire, **usage non commercial uniquement**, **aucune version modifiée ne doit être republiée**
  (n'ajoutez donc pas d'images annotées ou transformées au dépôt public).
- Les images de `data/demo/` sont destinées à un usage local de démonstration et ne doivent pas être publiées.

Préparation : la classe `CastingProduct` du jeu Roboflow est ignorée, `BlowHoles` et `Blowholes` sont fusionnées, et
357 images dont le nom figure dans les jeux de validation ou de test du jeu Kaggle sont exclues de l'entraînement YOLO.

### 7.2 Modèles et bibliothèques
| Élément | Rôle | Licence |
|---|---|---|
| [Anomalib](https://github.com/openvinotoolkit/anomalib) 2.x | PatchCore | Apache 2.0 |
| Backbone `wide_resnet50_2` (poids ImageNet, torchvision) | extraction de caractéristiques | BSD-3 (code) ; poids pré-entraînés sur ImageNet |
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | détection des défauts | **AGPL-3.0** |
| [Qwen2.5-3B](https://ollama.com/library/qwen2.5) via [Ollama](https://ollama.com) | rédaction des rapports | licence Qwen (voir la fiche du modèle) |
| [FastAPI](https://fastapi.tiangolo.com), [Streamlit](https://streamlit.io), [SQLAlchemy](https://www.sqlalchemy.org) | application | MIT / Apache 2.0 / MIT |
| [PostgreSQL](https://www.postgresql.org), [Eclipse Mosquitto](https://mosquitto.org), [MLflow](https://mlflow.org) | base de données, MQTT, suivi | PostgreSQL / EPL-2.0 ou EDL-1.0 / Apache 2.0 |
| [n8n](https://n8n.io) | automatisation des alertes | Sustainable Use License (usage interne) |

Les modèles `patchcore.ckpt` et `yolo.pt` ont été entraînés sur les jeux de données ci-dessus : ils héritent de leurs restrictions
(usage non commercial). Vérifiez les licences exactes des versions que vous installez.

### 7.3 Résultats mesurés
Seuils réglés sur la validation puis figés ; le jeu de test (99 conformes, 341 défectueuses) est évalué **une seule fois**.

| Indicateur | Cible du cahier des charges | Résultat |
|---|---|---|
| Pièces défectueuses signalées (REJET + À VÉRIFIER) | ≥ 90 % | **100 %** |
| Pièces conformes rejetées à tort | ≤ 5 % | **2,02 %** |
| Pièces envoyées à la vérification humaine | ≤ 15 % | **4,55 %** |
| AUROC PatchCore (test) | ≥ 90 % | **0,997** |
| AUROC de la confiance YOLO (test) | — | 0,983 |
| mAP@50 YOLO11n (validation) | ≥ 85 % | **0,55 : cible non atteinte** |
| Temps par image (GPU Colab, chargement inclus) | ≤ 300 ms | ≈ 32 ms |

YOLO par classe (mAP@50, validation) : blowholes 0,71 · burr 0,74 · shrinkage 0,64 · scratch 0,36 · moulddefect 0,30.
La décision combinée compense cette faiblesse : PatchCore signale la pièce même quand YOLO la localise mal.

**Réserves :** le test contient peu de pièces conformes (99) et les images Roboflow et Kaggle ne sont pas garanties
disjointes (l'exclusion se fait par nom de fichier) : les chiffres sont probablement un peu optimistes.

### 7.4 Références
- Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022.
- Akcay et al., *Anomalib: A Deep Learning Library for Anomaly Detection*, 2022.
- Jocher et Qiu, *Ultralytics YOLO11*, 2024.


## 8. Tests
```bash
pip install -r backend/requirements.txt pytest
set PATCHCORE_BACKBONE=wide_resnet50_2      # Linux : export ...
python -m pytest tests -q
```
Les tests utilisent SQLite par défaut ; avec la variable `DATABASE_URL` ils s'exécutent sur PostgreSQL.
Ils sont ignorés si `models/` est vide.

## 9. Limites connues
- **Prétraitement :** aucun CLAHE ni filtre n'est appliqué : les modèles ont été
  entraînés sur les images brutes, en ajouter changerait les scores.
- **Temps de réponse :** la cible de 300 ms a été mesurée avec un GPU (≈ 30 ms). Sur le CPU de Docker, PatchCore
  (wide_resnet50_2) sera plus lent : mesurez-le avec la page Statistiques (moyenne et p95) .
- **YOLO :** mAP@50 de 0,55 (cible 0,85) ; les classes `scratch` et `moulddefect` sont mal détectées.
- **Rapport LLM :** les chiffres sont calculés en SQL. Si le texte du LLM contient un chiffre absent de la base, ou si
  Ollama est indisponible, un texte fixe est utilisé .
- **Sécurité :** clé API simple, MQTT avec mot de passe, ports publiés uniquement sur `127.0.0.1`. Pas de HTTPS ni de
  comptes utilisateurs : ne pas exposer tel quel sur Internet.

- **Données :** un seul type de pièce (pompe submersible) ; les modèles ne se généralisent pas à d'autres pièces sans réentraînement.

## 10. Dépannage
| Symptôme | Piste |
|---|---|
| L'API redémarre en boucle | `docker compose logs api` : modèles absents de `models/`, ou `PATCHCORE_BACKBONE` différent du notebook 02 |
| `Missing key(s) ... memory_bank` ou `size mismatch` | Mauvais backbone ou mauvaise couche : vérifiez `PATCHCORE_BACKBONE` / `PATCHCORE_LAYERS` |
| Mosquitto redémarre en boucle (`Unable to open pwfile`) | Utilisez le `docker-compose.yml` corrigé, puis `docker compose up -d --force-recreate mosquitto` |
| Le simulateur affiche `Name or service not known` | Mosquitto est arrêté : `docker compose ps -a`, puis `docker compose logs mosquitto` |
| Rapport « modèle de texte fixe » | `docker compose exec ollama ollama list` : le modèle est-il téléchargé ? |
| 401 sur l'API | En-tête `X-API-Key` différent de `API_KEY` dans `.env` |
| Aucun message MQTT traité | Les images doivent être dans `data/demo/` (seul dossier lisible via MQTT) |
