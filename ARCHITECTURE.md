# Architecture & Explication du Projet — Inspection visuelle IA des pièces de fonderie

Ce document présente le fonctionnement complet, l'architecture technique, le modèle de données et le guide d'utilisation du projet **`casting-quality-inspection`**.

---

## 1. Objectif du projet

L'application réalise un **contrôle qualité visuel automatisé** de pièces métalliques issues de la fonderie, entièrement en local (sans dépendre d'un cloud externe).

À partir de l'image d'une pièce, le système :
1. **Détecte les anomalies globales** grâce à **PatchCore** (score d'anomalie + carte de chaleur / *heatmap*).
2. **Localise et classifie les défauts précis** grâce à **YOLO11** (boîtes englobantes, type de défaut, confiance).
3. **Prend une décision automatique** en trois niveaux : `CONFORME`, `A_VERIFIER` ou `REJET`.
4. **Permet la validation humaine (*Human-in-the-loop*)** par un opérateur via le tableau de bord Streamlit.
5. **Enregistre toute la traçabilité** (images, scores, défauts, revues opérateur, rapports) dans **PostgreSQL**.
6. **Publie les résultats et alertes en temps réel** via **MQTT (Mosquitto)** vers **n8n** (notification e-mail).
7. **Génère des rapports qualité HTML par lot**, avec synthèse rédigée par un **LLM local (Ollama / Qwen 2.5)** protégé par un contrôle anti-hallucination sur les chiffres.
8. **Suit les entraînements** des modèles via **MLflow**.

---

## 2. Architecture globale

```mermaid
flowchart LR
    SIM["Simulateur / Caméra<br/>(data/demo)"] -- "MQTT line1/trigger" --> MOSQ["Mosquitto<br/>(Broker MQTT :1883)"]
    SIM -. "HTTP POST /api/v1/inspections" .-> API["API FastAPI<br/>(:8001 -> :8000)"]
    MOSQ -- "line1/trigger" --> API

    subgraph CORE["Coeur IA (backend/app/vision.py)"]
        PC["PatchCore<br/>(wide_resnet50_2)"]
        YO["YOLO11<br/>(yolo.pt)"]
        DEC["Règle de décision<br/>(decision.yaml)"]
        PC --> DEC
        YO --> DEC
    end

    API --> CORE
    API -- "SQLAlchemy" --> PG[("PostgreSQL 16<br/>(interne :5432)")]
    API -- "Images & HTML" --> VOL[("Volumes Docker<br/>api_storage / api_reports")]
    API -- "MQTT line1/result & line1/alert" --> MOSQ
    MOSQ -- "line1/alert" --> N8N["n8n<br/>(:5679 -> :5678)"]
    N8N --> MAIL["Alerte e-mail<br/>(SMTP)"]
    API -- "HTTP /api/generate" --> OLL["Ollama<br/>(qwen2.5:3b :11434)"]

    UI["Tableau de bord Streamlit<br/>(:8502 -> :8501)"] -- "REST + X-API-Key" --> API
    MLF["MLflow<br/>(:5000)"] --- MLDB[("mlflow/mlflow.db")]
```

---

## 3. Services Docker et ports exposés

> **Attention :** les ports exposés dans `docker-compose.yml` diffèrent de ceux cités par défaut dans `README.md` (`8001` au lieu de `8000`, `8502` au lieu de `8501`, `5679` au lieu de `5678`) afin d'éviter des conflits sur la machine hôte. Ils sont liés uniquement à `127.0.0.1`.

| Service | Image / Build | Port hôte → conteneur | Rôle |
| :--- | :--- | :--- | :--- |
| **`dashboard`** | `./dashboard` (Streamlit) | **`http://localhost:8502`** → `8501` | Interface opérateur et superviseur qualité (6 pages) |
| **`api`** | `./backend` (FastAPI + PyTorch CPU) | **`http://localhost:8001`** → `8000` | API REST, inférence PatchCore + YOLO11, pont MQTT, génération des rapports (Swagger : `/docs`) |
| **`postgres`** | `postgres:16` | Interne (`5432`) | Base de données relationnelle persistante (volume `pgdata`) |
| **`mosquitto`** | `eclipse-mosquitto:2` | **`127.0.0.1:1883`** → `1883` | Broker MQTT authentifié par mot de passe |
| **`n8n`** | `n8nio/n8n:latest` | **`http://localhost:5679`** → `5678` | Automatisation des alertes (écoute `line1/alert`, envoi e-mail) |
| **`mlflow`** | `ghcr.io/mlflow/mlflow:latest` | **`http://localhost:5000`** → `5000` | Interface de suivi des expérimentations ML (`./mlflow/mlflow.db`) |
| **`ollama`** | `ollama/ollama:latest` | Interne (`11434`) | Serveur LLM local (modèle `qwen2.5:3b` pour les résumés qualité) |
| **`simulator`** | `./simulator` (profil `demo`) | À la demande | Envoie les images de `data/demo` par MQTT ou HTTP pour tester la ligne |
| **`demo-models`** | `./tools/Dockerfile` (profil `demo`) | À la demande | Reconstruit un kit de modèles de démonstration dans `./models/` |

---

## 4. Pipeline d'inspection IA et logique de décision

```mermaid
sequenceDiagram
    participant C as Client / Simulateur
    participant M as Mosquitto (MQTT)
    participant A as FastAPI (service.py)
    participant V as Inspector (vision.py)
    participant DB as PostgreSQL
    participant N as n8n

    alt Déclenchement MQTT
        C->>M: Publish line1/trigger {piece_id, batch_id, image_path}
        M->>A: Forward message (file interne queue.Queue)
    else Envoi HTTP direct
        C->>A: POST /api/v1/inspections (image multipart + X-API-Key)
    end

    A->>V: inspect(image BGR)
    Note over V: Verrou threading.Lock (1 inférence à la fois)<br/>1. PatchCore : resize 256×256 + norm. ImageNet<br/>2. YOLO11 : image brute (imgsz=320 ou 640)<br/>3. Règle decide(score, yolo_max, cfg)
    V-->>A: Result (status, score, detections, anomaly_map, latency_ms)

    A->>A: Sauvegarde 3 JPEG (orig, annot, heat)
    A->>DB: Insert Inspection + DetectedDefect[]
    A->>M: Publish line1/result
    opt Si auto_status == REJET
        A->>M: Publish line1/alert (critical)
        M->>N: Déclenche workflow alerte_rejet.json
    end
    opt Si taux de rejets > 10 % sur les 50 dernières pièces
        A->>M: Publish line1/alert (warning, cooldown 10 min)
        M->>N: Déclenche workflow alerte_rejet.json
    end
```

### Prétraitement
Les images sont traitées **sans CLAHE ni filtrage** pour rester strictement alignées avec l'entraînement des modèles :
- **PatchCore (`anomalib`)** : conversion BGR → RGB, redimensionnement `256×256` (`patchcore_image_size`), normalisation ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **YOLO11 (`ultralytics`)** : image BGR brute. Seules les détections avec `conf >= yolo_bas` sont conservées comme défauts enregistrés.

### Règle de décision (`models/decision.yaml`)
Implémentée dans `backend/app/vision.py` (`decide()`):

| Condition | Décision automatique (`auto_status`) |
| :--- | :--- |
| `score_patchcore >= patchcore_haut` **OU** `conf_yolo_max >= yolo_haut` | **`REJET`** |
| Sinon, si `score_patchcore >= patchcore_bas` **OU** `conf_yolo_max >= yolo_bas` | **`A_VERIFIER`** |
| Sinon | **`CONFORME`** |

Valeurs actuellement présentes dans `models/decision.yaml` *(kit de démonstration)* :
- `patchcore_bas`: `1.5316` | `patchcore_haut`: `1.5548`
- `yolo_bas`: `0.3573` | `yolo_haut`: `0.5503`
- `patchcore_image_size`: `256` | `yolo_imgsz`: `320` | `yolo_conf_min`: `0.05`

> **Note sur la validation humaine :** lorsqu'un opérateur statue sur une pièce, `final_status` est mis à jour et une entrée est ajoutée dans la table `reviews`, tandis que `auto_status` conserve toujours la décision d'origine du modèle pour pouvoir mesurer les écarts/corrections.

### Fichiers images produits par inspection
Pour chaque inspection, trois fichiers JPEG identifiés par un UUID sont sauvegardés dans `STORAGE_DIR` :
- `{uuid}_orig.jpg` : image brute reçue ;
- `{uuid}_annot.jpg` : image annotée avec les boîtes englobantes YOLO et le bandeau de statut/score ;
- `{uuid}_heat.jpg` : carte de chaleur PatchCore (`COLORMAP_JET`) superposée à l'image originale (60 % / 40 %).

---

## 5. Structure des dossiers et fichiers

```text
casting-quality-inspection/
├── .env / .env.example          # Variables d'environnement (identifiants BDD, MQTT, clé API, Ollama, backbone)
├── docker-compose.yml           # Orchestration des 9 services Docker (dont 2 en profil "demo")
├── run_local.py                 # Lancement natif sans Docker (SQLite local, MQTT/Ollama optionnels)
├── README.md                    # Guide rapide d'installation et de dépannage
├── ARCHITECTURE.md              # Ce document d'explication et d'architecture
│
├── backend/                     # Service API FastAPI + inférence IA
│   ├── Dockerfile               # Image Python 3.12-slim + PyTorch CPU
│   ├── requirements.txt         # FastAPI, SQLAlchemy, psycopg, paho-mqtt, anomalib, ultralytics, OpenCV…
│   └── app/
│       ├── config.py            # Lecture des variables d'environnement (Settings)
│       ├── db.py                # Schéma SQLAlchemy 2 (4 tables) et création auto des tables
│       ├── schemas.py           # Schémas Pydantic v2 (validation entrées/sorties API)
│       ├── vision.py            # Chargement PatchCore + YOLO11, decide(), dessin annoté & heatmap
│       ├── service.py           # Orchestration : inférence, stockage fichiers, BDD, alertes MQTT
│       ├── mqtt_client.py       # Pont MQTT (abonnement line1/trigger + file thread + publication)
│       ├── reporting.py         # Stats SQL, appel Ollama, garde-fou anti-hallucination, rendu HTML
│       └── main.py              # Endpoints FastAPI, lifespan, auth X-API-Key
│
├── dashboard/                   # Interface web Streamlit
│   ├── Dockerfile
│   ├── requirements.txt         # Streamlit, httpx, pandas, plotly
│   ├── .streamlit/config.toml   # Thème sombre industriel
│   ├── brand.png                # Logo de la barre latérale
│   ├── app.py                   # Navigation (6 pages) + barre latérale (opérateur + état services)
│   ├── api.py                   # Client HTTP vers FastAPI avec cache Streamlit (st.cache_data)
│   ├── ui.py                    # CSS personnalisé, KPI cards, jauges, pastilles, graphiques Plotly
│   └── views.py                 # Implémentation des 6 pages du tableau de bord
│
├── simulator/                   # Simulateur de ligne de production
│   ├── Dockerfile
│   ├── requirements.txt
│   └── simulator.py             # Envoi séquentiel/aléatoire des images de data/demo (MQTT ou HTTP)
│
├── infra/
│   ├── mosquitto/mosquitto.conf # Config Mosquitto 2.1 (authentification obligatoire par plugin passwd)
│   └── n8n/alerte_rejet.json    # Workflow n8n importable (MQTT line1/alert -> E-mail)
│
├── models/                      # Modèles IA chargés en lecture seule par l'API
│   ├── patchcore.ckpt           # Poids + memory_bank PatchCore (~122 Mo)
│   ├── yolo.pt                  # Poids YOLO11 (~5,5 Mo)
│   ├── decision.yaml            # Seuils de décision et paramètres d'inférence
│   └── MODELES_DEMO.txt         # Notice indiquant que le kit actuel est un modèle de démonstration
│
├── data/
│   └── demo/                    # 57 images JPEG de démonstration (seul dossier lisible via MQTT)
│
├── mlflow/
│   └── mlflow.db                # Base SQLite MLflow (historique des entraînements)
│
├── tools/
│   ├── Dockerfile
│   └── make_demo_models.py      # Génère un kit de démonstration PatchCore + YOLO11n sur data/demo
│
└── tests/
    └── test_logique.py          # Tests unitaires pytest : decide(), fixed_summary(), anti-hallucination
```

---

## 6. Modèle de données (PostgreSQL / SQLite)

Les tables sont créées automatiquement au démarrage par `Base.metadata.create_all(engine)` dans `backend/app/db.py`.

```mermaid
erDiagram
    INSPECTIONS ||--o{ DETECTED_DEFECTS : "contient"
    INSPECTIONS ||--o{ REVIEWS : "reçoit"

    INSPECTIONS {
        int id PK
        string piece_id
        string batch_id
        string camera_id
        datetime created_at
        string auto_status "CONFORME / A_VERIFIER / REJET"
        string final_status "Auto ou décision opérateur"
        float anomaly_score "Score PatchCore"
        float yolo_max_conf "Meilleure confiance YOLO"
        string image_path
        string annotated_path
        string heatmap_path
        string model_version
        float latency_ms
        string source "api / mqtt"
    }

    DETECTED_DEFECTS {
        int id PK
        int inspection_id FK
        string defect_type
        float confidence
        json bbox "[x1, y1, x2, y2]"
        string model_source "yolo"
    }

    REVIEWS {
        int id PK
        int inspection_id FK
        string reviewer
        string decision "CONFORME / REJET"
        text comment
        datetime reviewed_at
    }

    QUALITY_REPORTS {
        int id PK
        string batch_id
        datetime generated_at
        string status "pending / done / error"
        int total_inspected
        int rejected_count
        int review_count
        float defect_rate
        text llm_summary
        string summary_source "llm / modele_fixe"
        string report_path
        text error
    }
```

---

## 7. API REST FastAPI

Toutes les routes `/api/v1/*` sont protégées par l'en-tête HTTP `X-API-Key` (comparaison en temps constant avec `hmac.compare_digest`). Seule `/health` est publique.

| Méthode | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | État de santé de l'API, chargement des modèles (`models_loaded`) et connexion MQTT |
| `POST` | `/api/v1/inspections` | Analyse une image uploadée (`file`, `piece_id`, `batch_id`, `camera_id`, max 10 Mo) |
| `GET` | `/api/v1/inspections` | Liste les inspections (filtres : `batch_id`, `status`, `pending_review`, `limit`, `offset`) |
| `GET` | `/api/v1/inspections/{id}` | Détail complet d'une inspection (défauts + revues) |
| `GET` | `/api/v1/inspections/{id}/image` | Retourne l'image JPEG (`kind=original\|annotated\|heatmap`) |
| `POST` | `/api/v1/inspections/{id}/review` | Enregistre la décision de l'opérateur (`CONFORME` ou `REJET`) et met à jour `final_status` |
| `GET` | `/api/v1/stats` | Statistiques agrégées globales ou par lot (taux de rebut, défauts par type, latence moyenne et P95) |
| `POST` | `/api/v1/reports` | Lance en tâche de fond (`202 Accepted`) la génération d'un rapport HTML pour un `batch_id` |
| `GET` | `/api/v1/reports` | Liste les 50 derniers rapports générés |
| `GET` | `/api/v1/reports/{id}` | Statut et métadonnées d'un rapport (utilisé en polling par le tableau de bord) |
| `GET` | `/api/v1/reports/{id}/html` | Téléchargement/aperçu du document HTML complet |

---

## 8. MQTT et alertes automatiques (n8n)

### Sujets MQTT
| Sujet | Direction | Contenu |
| :--- | :--- | :--- |
| `line1/trigger` | Entrée → API | `{"piece_id", "batch_id", "camera_id", "image_path"}` (chemin strictement vérifié dans `DEMO_DIR`) |
| `line1/result` | API → Abonnés | Résultat de chaque pièce (`inspection_id`, `piece_id`, `batch_id`, `status`, `score`, `defects`) |
| `line1/alert` | API → n8n | Émis dans 2 cas : pièce individuelle **`REJET`** (`level: "critical"`) ou **taux de rejets élevé** (`level: "warning"`) |

### Règle d'alerte de lot glissante
Paramétrable par variables d'environnement dans `config.py` :
- Fenêtre glissante : `BATCH_ALERT_WINDOW` = **50** dernières pièces (minimum `BATCH_ALERT_MIN` = **10**) ;
- Seuil : `BATCH_ALERT_RATE` = **0.10** (10 %) ;
- Temporisation anti-spam : `BATCH_ALERT_COOLDOWN_S` = **600 s** (10 min).

---

## 9. Génération des rapports qualité (LLM local + anti-hallucination)

Le module `backend/app/reporting.py` suit une approche fiable **« chiffres en SQL, prose par LLM »** :
1. **`batch_stats()`** calcule tous les indicateurs directement en SQL depuis PostgreSQL.
2. **`llm_summary()`** envoie uniquement ces chiffres à Ollama (`qwen2.5:3b`, température `0.2`) en demandant un résumé en français de 4 à 6 phrases sans inventer de nombres.
3. **`numbers_are_consistent()`** extrait tous les nombres présents dans la réponse du LLM par regex et vérifie que **chaque nombre** appartient aux statistiques SQL (ou au nom du lot).
4. Si Ollama est indisponible **ou** si le LLM invente un chiffre, le système bascule automatiquement sur **`fixed_summary()`** (modèle de texte déterministe) et l'indique dans `summary_source` (`"modele_fixe"` au lieu de `"llm"`).
5. Le rapport final HTML est enregistré dans `REPORTS_DIR` (`rapport_{id}.html`).

---

## 10. Pages du tableau de bord Streamlit (`dashboard/views.py`)

| Page | Rôle principal |
| :--- | :--- |
| **Vue d'ensemble** | KPIs globaux/par lot, donut des décisions, barres auto vs finale, carte de contrôle des scores PatchCore (60 dernières pièces), tendance du taux de rebut, défauts par type et galerie des 8 dernières pièces |
| **À vérifier** | File des pièces `A_VERIFIER` sans revue : affichage des 3 images, jauges de scores, défauts YOLO et formulaire de décision (`Conforme` / `Rejet`) |
| **Historique** | Filtrage par lot, statut et repère de pièce, fiche détaillée interactive et tableau stylé des 300 dernières inspections |
| **Statistiques** | Analyse approfondie : décisions par lot (barres empilées), répartition des défauts, histogramme des latences (ms), tableau de synthèse par lot |
| **Rapports** | Génération asynchrone d'un rapport HTML par lot, historique des rapports, aperçu intégré et téléchargement HTML |
| **Tester une image** | Upload manuel (JPEG/PNG) ou sélection d'une image de `data/demo` pour une inspection ponctuelle immédiate avec revue possible |

La barre latérale permet de saisir l'identifiant **Opérateur** (obligatoire pour enregistrer une décision) et affiche en temps réel l'état **API**, **Modèles** et **MQTT**.

---

## 11. Commandes utiles pour démarrer et tester

### Démarrer la stack Docker
```powershell
# Depuis le dossier casting-quality-inspection\
docker compose up -d --build

# Vérifier l'état de santé des services
docker compose ps
curl http://localhost:8001/health

# Télécharger le modèle LLM (à faire une seule fois, ~2 Go)
docker compose exec ollama ollama pull qwen2.5:3b
```

### Simuler une série d'inspections
```powershell
# Envoi de 20 images via MQTT (toutes les 1 seconde)
docker compose run --rm simulator --batch LOT-DEMO-1 --count 20 --interval 1

# Ou envoi direct via HTTP
docker compose run --rm simulator --mode http --batch LOT-DEMO-1 --count 20
```

### Arrêter / consulter les logs
```powershell
docker compose logs -f api       # Voir les journaux de l'API
docker compose restart api       # Redémarrer après remplacement des modèles
docker compose down              # Arrêter la stack (les données restent dans les volumes)
```

### Exécuter les tests unitaires
```powershell
$env:PATCHCORE_BACKBONE="wide_resnet50_2"
$env:PATCHCORE_LAYERS="layer2,layer3"
python -m pytest tests -q
```

### Mode natif sans Docker
```powershell
python run_local.py api --port 8000
python run_local.py dashboard --port 8501 --api-port 8000
python run_local.py simulator --api-port 8000 -- --batch LOT-1 --count 10
```

---

## 12. Configuration (`.env`) et sécurité

Les secrets et paramètres sont définis dans `.env` (modèle : `.env.example`) :
- `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` : connexion PostgreSQL ;
- `API_KEY` : clé d'authentification requise par l'API (en-tête `X-API-Key`) ;
- `MQTT_USER`, `MQTT_PASSWORD` : identifiants du broker Mosquitto ;
- `OLLAMA_MODEL` : modèle LLM utilisé (`qwen2.5:3b`) ;
- `PATCHCORE_BACKBONE` : architecture PatchCore (`wide_resnet50_2`, doit correspondre au checkpoint).

### Points d'attention et limites connues
- **Kit de démonstration** : les fichiers actuellement dans `models/` proviennent de `tools/make_demo_models.py` (voir `models/MODELES_DEMO.txt`) et servent à la démonstration technique uniquement.
- **Performance CPU** : PatchCore (`wide_resnet50_2`) s'exécute sur CPU dans le conteneur Docker (~450 à 600 ms par image en moyenne contre ~30 ms sur GPU).
- **Sécurité locale** : pas de HTTPS ni de gestion multi-utilisateurs avec mots de passe ; les ports sont limités à `127.0.0.1` et le projet ne doit pas être exposé tel quel sur Internet.
- **Sécurité MQTT** : l'API refuse de lire tout fichier `image_path` situé hors de `DEMO_DIR` (`is_relative_to(demo)`).
- **Données** : le jeu Kaggle est sous licence CC BY-NC-ND 4.0 (usage non commercial).
