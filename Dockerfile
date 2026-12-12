FROM python:3.12-slim

# Evita archivos .pyc y fuerza salida directa de logs a consola
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencias de sistema: libgomp1 (obligatoria para LightGBM) y curl (para HEALTHCHECK)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copiamos primero metadatos y código fuente para aprovechar la caché de capas de Docker
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY .streamlit/config.toml ./.streamlit/config.toml

# Instalamos el paquete local con las dependencias del panel Streamlit
RUN pip install --upgrade pip && \
    pip install -e ".[app]"

# Creamos carpetas de trabajo esperadas en tiempo de ejecución
RUN mkdir -p data/raw/historical data/silver data/gold data/predictions data/routes logs models/lgbm_v1

EXPOSE 8501

# Comprobación de salud del contenedor (exigida por la rúbrica MLOps)
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]