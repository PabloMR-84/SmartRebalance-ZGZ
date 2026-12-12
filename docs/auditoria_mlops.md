# 📊 Diagnóstico de Madurez MLOps y Coherencia — SmartRebalance ZGZ (`v0.7.0`)

Este documento recoge la auditoría técnica de coherencia interna del repositorio y el grado de cumplimiento de **SmartRebalance ZGZ** frente a la rúbrica de madurez MLOps/LLMOps tras el cierre de la versión **`0.7.0`** (12 de diciembre de 2026).

---

## 1. Incoherencias detectadas y resueltas en la `v0.7.0`

Durante la revisión previa al empaquetado final se identificaron y corrigieron las siguientes desalineaciones:

1. **`src/__init__.py` (Resuelto):** Referenciaba rutas obsoletas de `v0.2.1` (`from src.config`, `from src.io`, `from src.cleaning`, `from src.models_gold`, `from src.utils`) que ya no existían tras la modularización en `src/etl/`. Se limpió y alineó con el *src-layout* actual.
2. **`src/README.md` (Resuelto):** Documentaba `INITIAL_LOAD = 11` en `src/routing/config.py`, cuando desde la `v0.6.3` el valor real en código es `INITIAL_LOAD = 0` (salida en vacío desde Base Cogullada). Actualizado y sincronizado junto con `src/modeling/monitoring.py`.
3. **`README.md` raíz (Resuelto):** Se incorporó explícitamente el **tipo de inferencia (`batch`)**, la **arquitectura desplegada**, la guía completa de **Docker Compose** (`Dockerfile`, `docker-compose.yml`, `.dockerignore` y `docker compose down`), la documentación de **`tests/`** (`tests/README.md`), los comandos exactos de los *Quality Gates* y el flujo **`smartrebalance-retrain`**.
4. **`CONTRIBUTING.md` (Resuelto):** Se actualizó a la `v0.7.0` incorporando la instalación editable con dependencias de desarrollo (`pip install -e ".[app,dev]"`), los módulos `retrain.py`, `monitoring.py` y `tests/`, los scripts `retrain_model.py` y `build_demo_pack.py`, los *Quality Gates* obligatorios previos a Pull Request y la política actualizada de seguridad y archivos ignorados.

---

## 2. Brechas cubiertas frente a la rúbrica de madurez MLOps

| Dimensión | Brecha inicial detectada | Artefacto creado / actualizado y evidencia (`v0.7.0`) |
| :--- | :--- | :--- |
| **Base profesional (Tests)** | No existía carpeta `tests/`, ni cobertura medible (`> 50 %`), ni tests de datos. | `tests/test_mlops_suite.py`, `tests/test_etl_and_routing.py` y `tests/README.md`, más configuración `pytest`/`coverage` en `pyproject.toml` (**7 tests en verde · 61,64 % de cobertura** sobre `src/`). |
| **Base profesional (Docker)** | No existían `Dockerfile`, `docker-compose.yml`, `.dockerignore` ni `HEALTHCHECK`. | `Dockerfile` (`python:3.11-slim` + `libgomp1` + `HEALTHCHECK` en `/_stcore/health`), `docker-compose.yml` (`app` + `pipeline` batch) y `.dockerignore`. Contenedor `app` verificado como **`(healthy)`**. |
| **Base profesional (Docs y gobernanza)** | Faltaba declarar inferencia *batch*, pasos Docker, arquitectura desplegada y trazabilidad de artefactos. | Sincronización completa de `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `pyproject.toml` (`0.7.0`), `.gitignore`, `models/README.md`, `scripts/README.md`, `src/README.md` y `tests/README.md`. |
| **Ciclo del modelo (Inferencia)** | Faltaban tests de contrato (entradas inválidas) y de latencia acotada. | Cubiertos en `tests/test_mlops_suite.py` (`test_training_smoke_and_batch_inference_contract_and_latency`). |
| **Ciclo del modelo (CI/CD)** | Solo existía `extract.yml`; faltaba CI con *Quality Gates* bloqueantes y *smoke test* de entrenamiento. | `.github/workflows/ci.yml` sobre `develop` y `main` con 5 compuertas automáticas verificadas. |
| **Observabilidad** | Faltaba logging JSON estructurado en inferencia, métrica de *drift* frente a *baseline* y test de alerta por umbral. | `src/modeling/monitoring.py` (logging JSON/JSONL, `compute_psi`, `evaluate_drift_alert`) + test dedicado en `tests/test_mlops_suite.py`. |
| **LLMOps** | Faltaba evaluación ejecutable con umbral numérico y control explícito de coste/versión de prompt. | Test de contrato Pydantic (`DecisionTau`) y evaluación numérica en `tests/test_mlops_suite.py`, más documentación de modelos (`gemini-3.5-flash-lite` + respaldo), *fallback* determinista y trazabilidad en `logs/agent_decisions.jsonl`. |

---

## 3. Evidencia de verificación (`v0.7.0`)

Todos los *Quality Gates* definidos en `.github/workflows/ci.yml` y el empaquetado en Docker han sido verificados:

| Compuerta / Verificación | Comando ejecutado | Resultado |
| :--- | :--- | :--- |
| **1. Lint estático** | `ruff check src/ tests/ scripts/` | `All checks passed!` (0 errores) |
| **2. Escaneo de secretos** | `detect-secrets scan --exclude-files '...'` | `{}` (0 secretos expuestos) |
| **3. Auditoría de dependencias** | `pip-audit --progress-spinner off --skip-editable` | `No known vulnerabilities found` |
| **4. Tests y cobertura (`>= 50 %`)** | `pytest --cov=src --cov-fail-under=50 -v` | **7 passed · 61,64 %** cobertura global |
| **5. Smoke test ML** | Entrenamiento mínimo LightGBM (`build_feature_matrix` + `LGBMRegressor`) | `[OK] Smoke test superado.` |
| **6. Contenedor Docker** | `docker compose up --build -d app` + `docker ps` | Contenedor `app` en estado **`(healthy)`** |

---

## 4. Estado final por dimensión

> **Nota sobre distribución externa:** Los únicos ítems no aplicados de la rúbrica corresponden a la publicación pública del paquete en **PyPI** y de la imagen en **Docker Hub**, al tratarse de un proyecto académico de TFM desplegado en repositorio de GitHub y entorno Docker local/reproducible.

| Dimensión | Estado consolidado en `v0.7.0` |
| :--- | :--- |
| **Base profesional** | Estructura *src-layout*, `pyproject.toml` (`0.7.0`), 7 *entry points* CLI, suite `tests/` (61,64 % cobertura), datos documentados, notebooks ejecutados, scripts reproducibles, documentación modular completa, reproducibilidad, Docker + `HEALTHCHECK` verificado y `docker-compose.yml` cubiertos. *(Pendiente solo publicación externa en PyPI y Docker Hub).* |
| **Ciclo del modelo** | *Experiment tracking* (`training_history.jsonl` + `metadata.json` con SHA-256), *Champion vs. Challenger* (`src/modeling/retrain.py`), inferencia *batch* tipada con test de contrato y latencia, y CI/CD en GitHub Actions con los 5 *Quality Gates* bloqueantes cubiertos. |
| **Operación (condicional)** | `docker-compose.yml` multi-servicio (`app` + `pipeline`), *health check* configurado y verificado, captura programada cada 10 min en GitHub Actions (`extract.yml`) y despliegue documentado. |
| **Observabilidad** | Logging JSON estructurado (`src/modeling/monitoring.py`), cálculo de *drift* (`PSI` y `MAE`) frente a *baseline*, alerta verificada con test y estrategia de reentrenamiento definida. |
| **LLMOps (condicional)** | Prompts versionados en Git, trazas auditables en `logs/agent_decisions.jsonl`, evaluación numérica ejecutable, control de coste (`gemini-3.5-flash-lite` + *fallback* determinista) y versión del modelo/entorno documentada. |