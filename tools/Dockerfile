"""Image du kit de démonstration : mêmes dépendances que l'API, plus le script de construction.
Contexte de construction : racine du projet (voir le service « demo-models » de docker-compose.yml)."""
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0.0 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt .
RUN pip install -r requirements.txt
COPY backend/app ./backend/app
COPY tools ./tools
ENTRYPOINT ["python", "tools/make_demo_models.py"]
