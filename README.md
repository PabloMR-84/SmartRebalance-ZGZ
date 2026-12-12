<div align="center">

<h1>🚲 SmartRebalance<br>ZGZ</h1>

<p>
  <strong>Sistema analítico, predictivo y prescriptivo para el rebalanceo proactivo de Bizi Zaragoza</strong>
</p>

<p>
  🎓 <strong>Trabajo de Fin de Máster (TFM) en Data Science</strong> · Centro de formación <a href="https://evolve.es"><strong>Evolve</strong></a>
</p>

<p>
  <a href="https://evolve.es">
    <img src="https://img.shields.io/badge/TFM_Data_Science-Evolve-0F766E?style=for-the-badge&logo=googlescholar&logoColor=white" alt="TFM Data Science - Evolve">
  </a>
  <img src="https://img.shields.io/badge/Bizi_Zaragoza-276_Estaciones-0D9488?style=for-the-badge" alt="Bizi Zaragoza">
  <img src="https://img.shields.io/badge/Versión-0.7.0-1E293B?style=for-the-badge" alt="Versión 0.7.0">
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/LightGBM-Multi--Horizonte-1B7F3A?style=flat-square" alt="LightGBM">
  <img src="https://img.shields.io/badge/LangGraph_%2B_Gemini-Agente_LLM-8E75B2?style=flat-square&logo=googlegemini&logoColor=white" alt="LangGraph + Gemini">
  <img src="https://img.shields.io/badge/OR--Tools-CVRPPD-EA4335?style=flat-square" alt="OR-Tools">
  <img src="https://img.shields.io/badge/Streamlit-Panel_Operativo-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/License-MIT-64748B?style=flat-square" alt="Licencia MIT">
</p>

<p>
  <a href="#arquitectura-desplegada-y-tipo-de-inferencia">Arquitectura</a> ·
  <a href="#estructura-del-proyecto">Estructura</a> ·
  <a href="#requisitos-e-instalación-local">Instalación</a> ·
  <a href="#ejecución-con-docker">Docker</a> ·
  <a href="#ejecución-rápida-pipelines-y-panel-web">Ejecución Rápida</a> ·
  <a href="#tests-y-quality-gates-cicd">Tests y CI/CD</a>
</p>

</div>

---

**SmartRebalance ZGZ** es un sistema analítico, predictivo y prescriptivo para la gestión proactiva de la red de bicicletas públicas **Bizi Zaragoza** (276 estaciones), diseñado para **jefes de turno y operarios de logística urbana**. El proyecto resuelve el desabastecimiento y la saturación de estaciones integrando:

1. **Pipeline ETL con arquitectura Medallón** (*Bronze → Silver → Gold*) y red viaria real de Zaragoza (OSMnx + Dijkstra).
2. **Modelado predictivo LightGBM multi-horizonte (`+1h`, `+2h` y `+3h`)** con trazabilidad **SHA-256**, calibración dinámica de umbrales de saturación en Validación y gobierno **Champion vs. Challenger**.
3. **Observabilidad y detección de *drift*** (`PSI` y degradación de `MAE`) frente a *baseline* con logging estructurado en JSON.
4. **Agente LLM autónomo (`LangGraph` + Google Gemini)** para regular el parámetro operativo $\tau_{\text{mode}} \in [0, 1]$, cubriendo el punto ciego meteorológico de LightGBM, con *fallback* determinista y trazabilidad LLMOps.
5. **Motor prescriptivo de optimización de rutas CVRPPD (`Google OR-Tools`)** con política adaptativa en cascada de 3 niveles y calendario de turnos continuos de 8 horas (hasta 6 furgonetas de 22 plazas en operación 24 horas).
6. **Orquestador operativo *end-to-end*** para el despacho en bloque de la flota y **panel operativo interactivo en Streamlit** con acceso separado por roles (**Operario**, **Administrador** y **Modo Demo**), tema claro/oscuro corporativo Bizi Zaragoza, cuadrante semanal de plantilla y mapas calle a calle.

---

## Arquitectura Desplegada y Tipo de Inferencia

* **Tipo de inferencia:** **Batch** (ejecutada bajo demanda o por ciclo operativo de 90 minutos mediante `smartrebalance-predict` / `smartrebalance-dispatch`, exportando predicciones tipadas y alertas calibradas en `data/predictions/predictions_lgbm.parquet`).
* **Servicios y entorno de ejecución:**
  * **Ingesta automatizada (Cloud / GitHub Actions):** `.github/workflows/extract.yml` ejecuta `extract.py` cada 10 minutos y consolida las capturas diarias en `data/raw/historical/*.parquet`.
  * **CI/CD con *Quality Gates* (GitHub Actions):** `.github/workflows/ci.yml` valida en cada *push/PR* sobre `develop` y `main`: *lint* (`ruff`), escaneo de secretos (`detect-secrets`), auditoría de dependencias (`pip-audit`), suite `pytest` con cobertura `>= 50 %` y *smoke test* de entrenamiento.
  * **Panel web y pipelines (Local o Docker Compose):** Contenedor `app` (Streamlit en el puerto `8501` con `HEALTHCHECK` en `/_stcore/health`) y contenedor `pipeline` (perfil `batch` para ETL, entrenamiento, reentrenamiento, inferencia y despacho).

---

## Estructura del Proyecto

El repositorio sigue una arquitectura modular estándar (*src-layout*) que separa la ingesta, la lógica empaquetada, los scripts ejecutables, el frontal web, los tests, los artefactos entrenados y la experimentación. Cada carpeta principal incluye su propio `README.md` con el detalle técnico de su contenido:

```text
TFM/
├── .github/workflows/    # extract.yml (ingesta cada 10 min) y ci.yml (Quality Gates MLOps)
├── .streamlit/           # Tema visual Bizi (config.toml) y secretos locales (secrets.toml, ignorado en Git)
├── app/                  # Frontal operativo en Streamlit (Operario, Admin, Modo Demo, tema claro/oscuro, views/)
├── assets/               # Imágenes y recursos visuales para la documentación
├── data/                 # Capas Medallón (raw, silver, gold), plantilla (fleet/), demo/, predicciones y rutas
├── docs/                 # Documentación técnica, memoria de entregas y auditoría MLOps
├── logs/                 # Trazabilidad JSONL: LLMOps (agent_decisions) y flota (fleet_history)
├── models/               # Modelos entrenados (locales) y metadatos versionados (metadata.json, training_history.jsonl)
├── notebooks/            # Cuadernos de experimentación, evaluación, SHAP, agente LLM y rutas
├── scripts/              # Orquestadores ejecutables (ETL, train, retrain, predict, route, dispatch y build_demo_pack)
├── src/                  # Código fuente empaquetado (etl/, modeling/, agent/, routing/, orchestration/)
├── tests/                # Suite de tests ejecutables (datos, ETL, routing, contrato, latencia, drift, LLMOps y smoke test)
├── Dockerfile            # Imagen reproducible con HEALTHCHECK para Streamlit y pipelines CLI
├── docker-compose.yml    # Despliegue multi-servicio (app + pipeline batch)
├── .dockerignore         # Exclusiones del contexto de compilación Docker
├── .env                  # Variables de entorno locales (BIZI_API_KEY, GEMINI_API_KEY, ADMIN_PASSWORD)
├── .gitignore            # Exclusiones de control de versiones (binarios, datos vivos, caché, logs)
├── CHANGELOG.md          # Registro cronológico de versiones y cambios
├── CONTRIBUTING.md       # Guía, flujo de ramas y convenciones de contribución al repositorio
├── extract.py            # Script ligero de captura automatizada (GitHub Actions)
├── LICENSE               # Licencia MIT del repositorio
├── pyproject.toml        # Empaquetado, dependencias, entry points CLI y configuración de pytest/ruff
├── README.md             # Documentación general, instalación, Docker y puesta en marcha
└── requirements.txt      # Listado de dependencias con versiones fijadas
```

> **Documentación detallada por módulo:** Consulta los `README.md` específicos dentro de `app/`, `data/`, `notebooks/`, `scripts/`, `src/`, `tests/` y `models/` (*Model Card*) para ver esquemas de datos, matriz de turnos de 8 horas, política en cascada, contratos de entrada/salida, suite de pruebas y referencia completa de comandos CLI.

---

## Requisitos e Instalación Local

### 1. Requisitos previos

* **Python 3.10** o superior.
* **Git** para la gestión del repositorio.

### 2. Creación del entorno virtual e instalación de dependencias

Desde la raíz del proyecto (`TFM/`), crea y activa un entorno virtual e instala el proyecto en **modo editable** (`-e .`) para registrar los cinco paquetes internos (`etl`, `modeling`, `agent`, `routing`, `orchestration`) y los comandos CLI definidos en `pyproject.toml`:

```bash
# 1. Crear el entorno virtual
python -m venv .venv

# 2. Activar el entorno virtual
# En Windows (Git Bash / MINGW64):
source .venv/Scripts/activate
# En Windows (PowerShell):
# .venv\Scripts\Activate.ps1
# En Linux / macOS:
# source .venv/bin/activate

# 3. Instalar el paquete local, panel web (Streamlit + Plotly) y herramientas de test/CI
pip install -e ".[app,dev]"

# (Opcional) Instalar también dependencias para ejecutar los notebooks (Optuna, SHAP, XGBoost, gráficos)
pip install -e ".[app,dev,notebooks]"
```

*(Como alternativa reproducible con versiones exactas fijadas, puedes ejecutar `pip install -r requirements.txt` seguido de `pip install -e .`).*

---

## Ejecución con Docker

El repositorio incluye un `Dockerfile` (basado en `python:3.11-slim` con `libgomp1` para LightGBM y `HEALTHCHECK` nativo sobre `/_stcore/health`) y `docker-compose.yml` con dos servicios (`app` y `pipeline`):

```bash
# 1. Construir la imagen y levantar el panel operativo Streamlit en http://localhost:8501
docker compose up --build -d app

# 2. Verificar que el contenedor arranca en estado saludable (healthy)
docker ps

# 3. Ejecutar pasos del pipeline batch dentro del contenedor (perfil batch)
docker compose --profile batch run --rm pipeline smartrebalance-predict --last-hours 72
docker compose --profile batch run --rm pipeline smartrebalance-train
docker compose --profile batch run --rm pipeline smartrebalance-retrain --skip-sync
docker compose --profile batch run --rm pipeline smartrebalance-dispatch --skip-etl --tau-mode 0.60

# 4. Detener y eliminar los contenedores
docker compose down
```

Los volúmenes `./data`, `./models` y `./logs` se montan en `/app/` para conservar la persistencia de capas Medallón, modelos serializados, rutas y registros JSONL entre ejecuciones.

---

## Ejecución Rápida (Pipelines y Panel Web)

Todos los flujos están desacoplados y se ejecutan desde la raíz del proyecto (`TFM/`), tanto mediante `python scripts/...` como a través de sus *entry points* CLI o el panel web:

### 1. Pipeline ETL (*Bronze → Silver → Gold*)
Sincroniza el histórico, procesa las capas `data/silver/` y `data/gold/` y reutiliza la caché de la matriz viaria (`dim_station_distances.parquet`):
```bash
python scripts/main_BBDD.py
# o mediante CLI:
smartrebalance-etl
```

### 2. Entrenamiento del Modelo Predictivo (LightGBM `+1h`, `+2h`, `+3h`)
Lee `data/gold/`, calcula el hash **SHA-256**, entrena los modelos multi-horizonte, calibra en Validación (`df_val`) los umbrales óptimos de saturación y guarda artefactos, `metadata.json`, `training_history.jsonl` y el *snapshot* local en `data/snapshots_train/`:
```bash
python scripts/train_model.py
# o mediante CLI:
smartrebalance-train
```

### 3. Reentrenamiento y Promoción *Champion vs. Challenger*
Reconstruye Gold de forma desatendida, entrena un **Challenger** aislado en `models/lgbm_candidate/`, lo compara contra el **Champion** vigente sobre el mismo `df_test` reciente y lo promueve únicamente si supera el margen mínimo de mejora en MAE ponderado:
```bash
python scripts/retrain_model.py
# o mediante CLI:
smartrebalance-retrain
```

### 4. Inferencia Batch (Predicciones y Alertas)
Carga los modelos serializados y umbrales calibrados sin reentrenar y exporta las predicciones continuas y banderas binarias de alerta a `data/predictions/predictions_lgbm.parquet`:
```bash
# Ventana reciente por defecto (últimas 72 horas, recomendada para criticidad causal)
python scripts/predict_model.py

# Solo el instante más reciente capturado
smartrebalance-predict --latest-only
```

### 5. Optimización Prescriptiva de Rutas (Ciclo Único)
Consulta al agente LLM (`src/agent/`) para fijar $\tau_{\text{mode}}$ (o acepta `--tau-mode` manual), aplica los turnos continuos de 8 horas y la política en cascada de 3 niveles, y genera rutas JSON + mapa interactivo Folium (Esri/IGN) agrupados por día (`YYYY-MM-DD/`):
```bash
python scripts/plan_routes.py
# Prueba rápida sin llamar al LLM:
smartrebalance-route --tau-mode 0.60
```

### 6. Despacho Operativo End-to-End en Bloque (v1)
Orquestador principal que encadena en un solo comando **ETL rápido → Inferencia LightGBM → Agente LLM → OR-Tools** y gestiona automáticamente el estado vivo de la flota (`fleet_state.json`) y su trazabilidad acumulativa (`fleet_history.jsonl`):
```bash
# Operación normal en producción (data/routes/)
python scripts/run_dispatch.py
# o mediante CLI:
smartrebalance-dispatch

# Prueba limpia aislada en data/routes_test/ desde el garaje de Cogullada
python scripts/run_dispatch.py --output-dir data/routes_test --clean-output
```

### 7. Panel Operativo Interactivo (Streamlit)
Interfaz web con acceso separado por roles (**Operario** con PIN individual, **Administrador** con `ADMIN_PASSWORD` y **Modo Demo** sin credenciales sobre 12 simulaciones precalculadas en `data/demo/`), persistencia de sesión y pestañas ante recargas (`F5`), conmutador de tema claro/oscuro alineado con la paleta de **Bizi Zaragoza** y conexión directa a `src/orchestration/` y `src/routing/`:
```bash
streamlit run app/streamlit_app.py
```

> **Paquete del Modo Demo (`data/demo/`):** Para usar el Modo Demo sin necesidad de regenerar las simulaciones ni consumir cuota de API, descarga la carpeta `data/demo/` desde [Google Drive](https://drive.google.com/drive/folders/14lUzigEd7Uj3w10gJnFT8jx2-6kZwKcL?usp=sharing) y colócala en `data/demo/`. También puedes regenerarla en local ejecutando `python scripts/build_demo_pack.py`.

---

## Tests y Quality Gates (CI/CD)

La suite de pruebas vive en `tests/` (`test_mlops_suite.py` y `test_etl_and_routing.py`; ver `tests/README.md`) y cubre tests de datos (esquema, rangos físicos y SHA-256), pipeline ETL, solver CVRPPD, *smoke test* de entrenamiento, inferencia *batch*, contrato ante entradas inválidas, latencia acotada, observabilidad de *drift* (`PSI`) con alerta por umbral y evaluación numérica de LLMOps:

```bash
# Ejecutar suite completa de tests con cobertura sobre src/ (umbral CI >= 50 %)
pytest --cov=src --cov-report=term-missing --cov-fail-under=50 -v

# Lint de código
ruff check src/ tests/ scripts/

# Escaneo de secretos
detect-secrets scan --exclude-files '(\.ipynb|requirements\.txt|README\.md|data[/\\]|models[/\\])'

# Auditoría de seguridad de dependencias
pip-audit --progress-spinner off --skip-editable
```

---

## Artefactos y Metadatos Generados

| Artefacto | Ruta | Propósito |
| :--- | :--- | :--- |
| **Modelos serializados** | `models/lgbm_v1/lgbm_{1,2,3}h.joblib` | Regresores LightGBM en producción (ignorados en Git). |
| **Metadatos y firma** | `models/lgbm_v1/metadata.json` | Huellas `SHA-256`, umbrales calibrados, métricas y versión (versionado). |
| **Bitácora de entrenamientos** | `models/lgbm_v1/training_history.jsonl` | Historial acumulativo de *runs* y promociones *Champion vs. Challenger* (versionado). |
| **Snapshots de datos** | `data/snapshots_train/<run_id>/` | Copia congelada de los `.parquet` usados en cada entrenamiento. |
| **Predicciones batch** | `data/predictions/predictions_lgbm.parquet` | Predicciones continuas (`+1h..+3h`) y banderas binarias calibradas. |
| **Planes de ruta y mapas** | `data/routes/YYYY-MM-DD/route_*.{json,html}` | Hojas de ruta (`RoutePlan`), `fleet_state.json` y mapas Folium (Esri/IGN). |
| **Trazabilidad LLMOps y Flota** | `logs/agent_decisions.jsonl`, `logs/fleet_history.jsonl` | Logs estructurados en JSONL con latencia, régimen, $\tau_{\text{mode}}$ y KPIs. |

---

## Configuración de Credenciales y Entorno (`.env` y Streamlit)

El proyecto requiere claves de API locales para la descarga en vivo desde DatosBizi (`BIZI_API_KEY`), para la ejecución del agente autónomo de regulación de $\tau_{\text{mode}}$ basado en Google Gemini (`GEMINI_API_KEY`) y para el acceso al portal de administrador (`ADMIN_PASSWORD`).

### Pasos para obtener la clave de API de DatosBizi (`BIZI_API_KEY`):

Para realizar descargas en vivo de datasets extensos (como el histórico macro en CSV de `/api/history`) o ejecutar peticiones masivas, la API de DatosBizi requiere autenticación mediante una cabecera `x-api-key`.

1. **Acceder a la sección de desarrolladores:**  
   Abre el navegador y dirígete al apartado de la API: [datosbizi.com/developers#register-api](https://datosbizi.com/developers#register-api).

2. **Ir al bloque de generación de claves:**  
   Localiza este bloque en la web y haz clic en el botón **"Iniciar sesión para crear tu clave"**.

   ![Consigue tu clave de API](assets/get_api_key.png)

3. **Autenticación en la plataforma:**  
   Inicia sesión con tu cuenta de usuario o regístrate directamente utilizando tu correo electrónico o mediante inicio de sesión rápido con **Google** o **GitHub**.

4. **Crear la clave personal:**  
   Una vez iniciada la sesión, escribe el motivo o identificación del proyecto en el campo *"¿Para qué la vas a usar?"* (por ejemplo: `Mi integración` o `TFM SmartRebalance`) y presiona el botón **"Crear clave"**.

5. **Copiar la clave:**  
   Copia la API Key alfanumérica resultante que se mostrará en pantalla.

### Pasos para obtener la clave de API de Google Gemini (`GEMINI_API_KEY`):

El agente autónomo encargado de regular el parámetro $\tau_{\text{mode}}$ (`src/agent/` y `notebooks/agente_tau.ipynb`) utiliza los modelos de Google Gemini (`gemini-3.5-flash-lite` como modelo principal de bajo coste y `gemini-3.5-flash` como respaldo con `max_retries=2`), por lo que requiere una clave de API de Google AI Studio.

1. **Acceder a Google AI Studio:**  
   Abre el navegador y dirígete al panel de claves de API: [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey).

2. **Autenticación con Google:**  
   Inicia sesión con tu cuenta de Google y acepta los términos del servicio si es tu primera vez en la plataforma.

3. **Generar la clave de API:**  
   Haz clic en el botón **"Create API key"** (*Crear clave de API*). Si el sistema te lo solicita, selecciona un proyecto existente de Google Cloud o elige la opción para crear uno nuevo automáticamente.

4. **Copiar la clave:**  
   Copia la clave alfanumérica generada que aparecerá en pantalla y guárdala en un lugar seguro.

### Configuración del archivo local `.env` (y opcional `.streamlit/secrets.toml`):

Crea o edita un archivo llamado `.env` ubicado en la raíz del proyecto (`TFM/.env`) y añade tus claves con la siguiente sintaxis:

```env
BIZI_API_KEY=tu_clave_datosbizi_aqui
GEMINI_API_KEY=tu_clave_gemini_aqui
ADMIN_PASSWORD=tu_clave_administrador_aqui
ENABLE_DEMO_MODE=true
```

Para el panel web de Streamlit, `app/backend.py` lee automáticamente `.env` y, opcionalmente, admite `.streamlit/secrets.toml` (en formato TOML con comillas dobles, también ignorado en `.gitignore`):

```toml
GEMINI_API_KEY = "tu_clave_gemini_aqui"
BIZI_API_KEY = "tu_clave_datosbizi_aqui"
ADMIN_PASSWORD = "tu_clave_administrador_aqui"
ENABLE_DEMO_MODE = true
```

> **Nota de Seguridad e Integridad:**
> * Tanto `.env` como `.streamlit/secrets.toml` se encuentran ignorados en `.gitignore` para evitar que las credenciales personales se suban al repositorio remoto.
> * Si ejecutas el pipeline ETL sin `BIZI_API_KEY`, el sistema utilizará el **modo de ejecución offline**, cargando los archivos locales previamente descargados en la carpeta `data/raw/` sin interrumpir el funcionamiento.
> * La clave `GEMINI_API_KEY` es necesaria para ejecutar el agente LLM de regulación de $\tau_{\text{mode}}$; en caso de fallo de conectividad o cuota durante la operación, el grafo cuenta con un **fallback determinista** (`tau_mode = 0.50`) para no bloquear el cálculo de rutas.


---

## 👤 Autor

- **Pablo Muñoz Rueda**<br>
  *Full-Stack Data Science, AI Engineering & MLOps*