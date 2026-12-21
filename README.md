# Inspection visuelle IA des pièces de fonderie

Application locale : PatchCore (anomalies) + YOLO11 (défauts localisés) → décision CONFORME / À VÉRIFIER / REJET,
enregistrement PostgreSQL, alertes MQTT + n8n, rapports par lot rédigés par un LLM local, tableau de bord Streamlit.

```
Simulateur ──MQTT──▶ API FastAPI ──▶ PostgreSQL
                      │  ├─▶ MQTT line1/result, line1/alert ──▶ n8n ──▶ e-mail
                      │  └─▶ Ollama (Qwen) ──▶ rapport HTML
Tableau de bord ◀─────┘            MLflow : suivi des entraînements
```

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

Le tableau de bord a été refait : barre latérale de navigation, vignettes des dernières pièces
(« Ouvrir la fiche »), sélecteur de fiche dans l'historique, indicateurs, graphiques interactifs,
revue de l'opérateur, aperçu et téléchargement des rapports.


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
- Alerte de lot : plus de 10 % de rejets sur les 50 dernières pièces (variables `BATCH_ALERT_*`), au plus une fois par 10 min.
- Les seuils ont été réglés sur la validation (notebook 04) : ne les modifiez pas pour « améliorer » le test.

## 6. Tests
```bash
pip install -r backend/requirements.txt pytest
set PATCHCORE_BACKBONE=wide_resnet50_2      # Linux : export ...
python -m pytest tests -q
```
Les tests utilisent SQLite par défaut ; avec la variable `DATABASE_URL` ils s'exécutent sur PostgreSQL.
Ils sont ignorés si `models/` est vide.

## 7. Limites connues
- **Prétraitement :** aucun CLAHE ni filtre n'est appliqué (le cahier des charges le prévoyait) : les modèles ont été
  entraînés sur les images brutes, en ajouter changerait les scores.
- **Temps de réponse :** la cible de 300 ms a été mesurée avec un GPU (≈ 30 ms). Sur le CPU de Docker, PatchCore
  (wide_resnet50_2) sera plus lent : mesurez-le avec la page Statistiques (moyenne et p95) et notez-le dans le rapport.
- **Rapport LLM :** les chiffres sont calculés en SQL. Si le texte du LLM contient un chiffre absent de la base, ou si
  Ollama est indisponible, un texte fixe est utilisé (indiqué dans le rapport).
- **Sécurité :** clé API simple, MQTT avec mot de passe, ports publiés uniquement sur `127.0.0.1`. Pas de HTTPS ni de
  comptes utilisateurs : ne pas exposer tel quel sur Internet.
- **MLflow :** affiche les paramètres et métriques si vous copiez `mlflow.db` de Drive dans `mlflow/` ; les artefacts
  pointent vers les chemins Drive d'origine.
- **Données :** le jeu Kaggle est sous licence CC BY-NC-ND 4.0 : usage non commercial, ne pas republier d'images annotées.

## 8. Dépannage
| Symptôme | Piste |
|---|---|
| L'API redémarre en boucle | `docker compose logs api` : modèles absents de `models/`, ou `PATCHCORE_BACKBONE` différent du notebook 02 |
| `Missing key(s) ... memory_bank` ou `size mismatch` | Mauvais backbone ou mauvaise couche : vérifiez `PATCHCORE_BACKBONE` / `PATCHCORE_LAYERS` |
| Rapport « modèle de texte fixe » | `docker compose exec ollama ollama list` : le modèle est-il téléchargé ? |
| 401 sur l'API | En-tête `X-API-Key` différent de `API_KEY` dans `.env` |
| Aucun message MQTT traité | Les images doivent être dans `data/demo/` (seul dossier lisible via MQTT) |
