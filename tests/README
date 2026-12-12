# 🧪 Suite de Pruebas Automatizadas (`tests/`)

Este directorio aloja la batería de pruebas automatizadas de **SmartRebalance ZGZ**, diseñada bajo `pytest` para ejecutarse de forma **100 % offline, determinista y rápida** (sin llamadas a APIs externas ni modificación de las carpetas reales de `data/`, `models/` o `logs/`), utilizando directorios temporales (`tmp_path`) y *mocking* (`monkeypatch`).

---

## 🗂️ Estructura de la Suite

```text
tests/
├── test_mlops_suite.py       # Tests de datos, ML smoke test, inferencia, observabilidad y LLMOps
├── test_etl_and_routing.py   # Tests de ETL (Silver/Gold), routing CVRPPD, orquestación y retrain
└── README.md                 # Documentación de la suite de pruebas y Quality Gates
```

### 1. `test_mlops_suite.py` (MLOps, Observabilidad y LLMOps)
* **`test_data_schema_ranges_and_sha256`:** Verifica el esquema esperado, la validación de rangos físicos de ocupación ($[0, 1]$), la generación de *features* (`src/modeling/features.py`) y el cálculo reproducible de huellas criptográficas **SHA-256** (`compute_file_sha256`).
* **`test_training_smoke_and_batch_inference_contract_and_latency`:** Ejecuta un entrenamiento mínimo (*smoke test*) de LightGBM multi-horizonte, comprueba la inferencia *batch* desacoplada (`run_batch_inference`), valida el contrato rechazando entradas inválidas con errores controlados y verifica que la latencia de inferencia permanezca acotada.
* **`test_observability_json_logging_and_drift_alert`:** Valida el módulo `src/modeling/monitoring.py`, comprobando el cálculo del *Population Stability Index* (`compute_psi`), la emisión de logs estructurados en JSON y el disparo de alertas de *drift* (`evaluate_drift_alert`) al superar el umbral configurado.
* **`test_llmops_contract_and_numeric_evaluation`:** Verifica el contrato tipado Pydantic (`DecisionTau`) del agente regulador de $\tau_{\text{mode}}$ y la evaluación numérica sobre escenarios de referencia.

### 2. `test_etl_and_routing.py` (ETL, Motor Prescriptivo y Orquestación)
* **`test_etl_utils_and_cleaning_pipeline`:** Valida utilidades temporales (`Europe/Madrid`), parseo seguro y todas las funciones puras de saneamiento de la Capa Silver (`clean_stations`, `clean_rebalancing`, `clean_rankings`, `clean_patterns`, `clean_history`, `clean_historical_snapshots`).
* **`test_etl_gold_models_and_coverage`:** Verifica la construcción del modelo en estrella de la Capa Gold (`dim_stations`, `dim_patterns`, `dim_calendar`, `fact_station_snapshots`, `df_gold`), la auditoría estricta de cardinalidad (`auditar_merge`) y la cobertura del *scheduler* (`evaluar_cobertura_scheduler`).
* **`test_routing_demand_solver_export_and_dispatch_helpers`:** Comprueba de extremo a extremo la carga de red viaria (con respaldo Haversine), el motor de demanda neta con exclusión de estaciones *offline* y cascada de 3 niveles, el calendario de turnos continuos de 8 horas (`shifts.py`), el *solver* CVRPPD en Google OR-Tools (`solve_cvrppd`), la exportación a JSON y mapa Folium HTML, los *helpers* de orquestación (`dispatch.py`), la lógica de MAE ponderado/historial de `retrain.py` y el *fallback* determinista del agente (`calcular_fallback_determinista`).

---

## ▶️ Ejecución Local

Desde la raíz del repositorio (`TFM/`), con el entorno virtual `.venv` activado y las dependencias de desarrollo instaladas (`pip install -e ".[app,dev]"`):

```bash
# Ejecución estándar de toda la suite
pytest -v

# Ejecución con informe de cobertura y umbral mínimo de CI (>= 50 %)
pytest --cov=src --cov-report=term-missing --cov-fail-under=50 -v

# Ejecutar un único módulo de pruebas
pytest tests/test_mlops_suite.py -v
```

> **Cobertura actual verificada:** `7 passed` con **~61,6 %** de cobertura global sobre `src/`, superando el umbral mínimo del **50 %** definido en el *Quality Gate* de CI.

---

## 🔄 Integración con CI/CD (`.github/workflows/ci.yml`)

Esta suite se ejecuta automáticamente en GitHub Actions en cada `push` y `pull_request` sobre `develop` y `main` dentro del *workflow* **CI - MLOps Quality Gates**, junto con:
1. **Lint:** `ruff check src/ tests/ scripts/`
2. **Escaneo de secretos:** `detect-secrets`
3. **Seguridad de dependencias:** `pip-audit --skip-editable`
4. **Tests y cobertura:** `pytest --cov=src --cov-fail-under=50 -v`
5. **Smoke test ML:** Entrenamiento mínimo de validación con LightGBM.