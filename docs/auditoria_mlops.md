# 📊 Diagnóstico de Madurez MLOps y Coherencia — SmartRebalance ZGZ

## 1. Incoherencias detectadas en la revisión del repositorio

1. **`src/__init__.py` (Error de importación):** Referencia rutas obsoletas de v0.2.1 (`from src.config`, `from src.io`, `from src.cleaning`, `from src.models_gold`, `from src.utils`) que ya no existen tras la modularización en `src/etl/`.
2. **`src/README.md` (Desalineación de parámetro):** Documenta `INITIAL_LOAD = 11` en `src/routing/config.py`, cuando desde la `v0.6.3` el valor real en código es `INITIAL_LOAD = 0` (salida en vacío desde Base Cogullada).
3. **`README.md` (Raíz):** No declaraba explícitamente el **tipo de inferencia (`batch`)**, ni documentaba la **arquitectura desplegada**, **Docker**, la **carpeta `tests/`** ni el comando **`smartrebalance-retrain`** en la guía rápida.
4. **`CONTRIBUTING.md`:** Omitía `retrain_model.py`, `build_demo_pack.py`, el *entry point* `smartrebalance-retrain` y las comprobaciones de CI (`pytest`, `ruff`, `pip-audit`, `detect-secrets`).

---

## 2. Brechas cubiertas frente a `rubrica-madurez.md`

| Dimensión | Qué faltaba en el repositorio | Artefacto creado / actualizado |
| :--- | :--- | :--- |
| **Base profesional (Tests)** | No existía carpeta `tests/` ni cobertura medible (`> 50 %`) ni tests de datos. | `tests/test_mlops_suite.py` + configuración `pytest`/`coverage` en `pyproject.toml`. |
| **Base profesional (Docker)** | No existían `Dockerfile` ni `docker-compose.yml` ni `HEALTHCHECK`. | `Dockerfile` (con `HEALTHCHECK`) y `docker-compose.yml` (servicios `app` y `pipeline`). |
| **Base profesional (Docs)** | Faltaba declarar inferencia *batch*, pasos Docker, arquitectura desplegada y artefactos. | `README.md` y `CONTRIBUTING.md` reescritos con trazabilidad completa. |
| **Ciclo del modelo (Inferencia)** | Faltaban tests de contrato (entradas inválidas) y de latencia acotada. | Incluidos en `tests/test_mlops_suite.py`. |
| **Ciclo del modelo (CI/CD)** | Solo existía `extract.yml`; faltaba CI con `ruff`, `pytest`, cobertura, `pip-audit`, `detect-secrets` y *smoke test* de entrenamiento. | `.github/workflows/ci.yml` con *Quality Gates* bloqueantes. |
| **Observabilidad** | Faltaba logging JSON estructurado en inferencia, métrica de *drift* frente a *baseline* y test de alerta por umbral. | `src/modeling/monitoring.py` + tests de *drift* y alerta en `tests/test_mlops_suite.py`. |
| **LLMOps** | Faltaba evaluación ejecutable con umbral numérico y control explícito de coste/versión de prompt. | Test de evaluación numérica en `tests/test_mlops_suite.py` y documentación de control de coste/prompt en `README.md`. |

---

## 3. Recuento estimado tras aplicar estos cambios

> **Nota:** Los ítems de publicación externa (**PyPI** y **Docker Hub**) y las ejecuciones en verde del historial de GitHub Actions se marcarán como cumplidos en cuanto hagas `git push` de estos archivos y publiques el paquete/imagen si aplica.

| Dimensión | Estado tras aplicar cambios |
| :--- | :--- |
| **Base profesional** | Estructura, `pyproject.toml`, `tests/`, datos, notebooks, scripts, documentación completa, reproducibilidad, Docker + `HEALTHCHECK` y `docker-compose.yml` cubiertos. |
| **Ciclo del modelo** | *Experiment tracking* (`training_history.jsonl` + `metadata.json`), *Champion vs. Challenger* (`retrain.py`), inferencia *batch* tipada y CI/CD con todos los *Quality Gates* cubiertos. |
| **Operación (condicional)** | `docker-compose.yml` + GitHub Actions Cron (`extract.yml` cada 10 min) + despliegue documentado. |
| **Observabilidad** | Logging JSON estructurado, *drift* (PSI + MAE) frente a *baseline*, alerta con test y estrategia de reentrenamiento cubiertos. |
| **LLMOps (condicional)** | Prompts versionados en Git, trazas en `logs/agent_decisions.jsonl`, evaluación numérica ejecutable, control de coste (`gemini-3.5-flash-lite` + fallback) y versión documentada cubiertos. |