# 🧠 Registro de Modelos y Model Card (`models/`)

Este directorio aloja los artefactos serializados del modelo predictivo en producción (**LightGBM multi-horizonte**), sus metadatos de trazabilidad criptográfica (**SHA-256**), su bitácora acumulativa de entrenamientos y las carpetas de gobierno **Champion vs. Challenger**.

## 🗂️ Estructura y Control de Versiones (`.gitignore`)

Para mantener el repositorio ligero sin perder trazabilidad MLOps:
- **Se versionan en Git:** `models/lgbm_v1/metadata.json` y `models/lgbm_v1/training_history.jsonl`.
- **Se excluyen de Git (locales / volumen Docker):** los binarios serializados (`*.joblib`), la carpeta temporal de evaluación (`models/lgbm_candidate/`) y el archivo histórico de respaldo (`models/archive/`).

```text
models/
├── lgbm_v1/                        # Modelo Champion activo en producción
│   ├── lgbm_1h.joblib              # Regresor LightGBM horizonte +1h (local)
│   ├── lgbm_2h.joblib              # Regresor LightGBM horizonte +2h (local)
│   ├── lgbm_3h.joblib              # Regresor LightGBM horizonte +3h (local)
│   ├── metadata.json               # Firma, umbrales calibrados, métricas y SHA-256 (versionado)
│   └── training_history.jsonl      # Bitácora acumulativa de runs y promociones (versionado)
├── lgbm_candidate/                 # Staging aislado para evaluación Challenger (local)
├── archive/                        # Respaldo automático de Champions sustituidos (local)
└── README.md                       # Model Card, firma, gobernanza y observabilidad
```

---

## 📋 Model Card — `LightGBMRegressor` Multi-Horizonte (`lgbm_v1`)

### 1. Identificación y Uso Previsto
- **Nombre / Alias:** `smartrebalance_zgz / lgbm_v1` (`alias: "champion"`).
- **Tipo de tarea:** Regresión supervisada multi-horizonte (`+1h`, `+2h`, `+3h`) sobre ocupación normalizada $y \in [0, 1]$, acompañada de banderas binarias calibradas para alertas de vaciado (`< 20 %`) y saturación (`> 80 %`).
- **Tipo de inferencia:** **Batch** (`smartrebalance-predict` / `scripts/predict_model.py`), ejecutada por ciclo operativo de 90 minutos o bajo demanda desde el panel web.
- **Consumidores:** Motor prescriptivo de optimización de rutas **CVRPPD** (`src/routing/`), agente autónomo de regulación $\tau_{\text{mode}}$ (`src/agent/`) y jefes de turno de Bizi Zaragoza.
- **Limitaciones conocidas:** El modelo **no incluye variables meteorológicas** (lluvia o rachas fuertes de cierzo) ni incidencias urbanas extraordinarias (cortes o eventos masivos). Estas situaciones fuera de distribución se compensan dinámicamente mediante el **Agente LLM (`src/agent/`)**, que desplaza $\tau_{\text{mode}}$ hacia el régimen reactivo.

### 2. Firma del Modelo (Esquema de Entrada y Salida)
- **Entrada (`X_infer`, definida y alineada en `src/modeling/features.py`):**
  - **30 predictores tipados por horizonte** (`27` base + `3` específicos del horizonte $h$):
    - *Estado físico:* `occupancy_pct`, `bikes_available`, `anchors_free`, `capacity`, `disabled_units` (`float64`/`int64`).
    - *Identidad espacial:* `station_id_cat` (`category`, 276 niveles alineados con `metadata.json`), `latitude`, `longitude`.
    - *Retardos, velocidad y volatilidad:* `occ_lag_10m`, `occ_lag_30m`, `occ_lag_1h`, `occ_lag_24h`, `occ_lag_7d`, `delta_occ_30m`, `delta_occ_1h`, `rolling_std_1h`.
    - *Perfil basal causal:* `causal_hist_occ_mean`, `occ_diff_vs_hist_mean` (calculado estrictamente sobre días anteriores).
    - *Huella logística:* `delta_bikes_10m`, `is_logistic_jump`, `logistic_jumps_last_1h`.
    - *Calendario cíclico ($t$ y $t+h$):* `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend_flag`, `is_holiday`, `target_hour_sin_{h}h`, `target_hour_cos_{h}h`, `target_is_weekend_{h}h`.
- **Salida (`data/predictions/predictions_lgbm.parquet`):**
  - Identificadores y verdad observada: `station_id`, `timestamp`, `hour`, `day_type_effective`, `occupancy_pct`, `bikes_available`, `anchors_free`.
  - Predicciones continuas acotadas en $[0, 1]$ (`float64`): `pred_lgbm_1h`, `pred_lgbm_2h`, `pred_lgbm_3h`.
  - Banderas binarias calibradas (`int8`): `pred_empty_1h..3h` (`< 0.20`) y `pred_sat_1h..3h` (`> threshold_calibrado_val`).

### 3. Datos de Entrenamiento, Partición y Reproducibilidad
- **Fuente:** Capa Gold (`data/gold/df_gold.parquet`, `dim_stations.parquet`, `dim_calendar.parquet`), filtrando exclusivamente lecturas físicas reales observadas (`is_estimated == 0` y `occupancy_pct.notna()`).
- **Versión activa (`run_id: 20261208T130353Z`):** `1.410.636` registros observados (`31 oct – 08 dic 2026`, 39 días, 276 estaciones).
- **Partición cronológica anti-leakage:** División **70 % Train / 15 % Validación / 15 % Test** con **ventana de embargo de 190 minutos** (`3 h 10 min`, cubriendo el horizonte máximo $+3\text{ h}$ más la tolerancia de $\pm 10\text{ min}$ de `merge_asof`).
- **Tope de estimadores:** `MAX_N_ESTIMATORS = 2000` con `early_stopping(50)` sobre Validación.
- **Reproducibilidad bit a bit:** Huellas criptográficas **SHA-256** de los tres `.parquet` registradas en `metadata.json` y copia congelada en `data/snapshots_train/<run_id>/`.

### 4. Métricas de Evaluación en Test (Champion Activo — 39 días)

| Horizonte | Artefacto | Test MAE | Baseline Naive MAE | Test RMSE | Test $R^2$ | Umbral Sat. Calib. (`df_val`) | Test F1 Saturada (Calib.) | Test F1 Saturada (Base 0.80) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`+1h`** | `lgbm_1h.joblib` | **0,0893** | 0,0938 | 0,1277 | 0,7292 | `0,73` | **0,5598** | 0,4862 |
| **`+2h`** | `lgbm_2h.joblib` | **0,1159** | 0,1357 | 0,1624 | 0,5765 | `0,68` | **0,4569** | 0,3014 |
| **`+3h`** | `lgbm_3h.joblib` | **0,1281** | 0,1654 | 0,1786 | 0,5008 | `0,67` | **0,4060** | 0,2241 |

---

## 🔍 Anatomía de `metadata.json` y `training_history.jsonl`

- **`metadata.json`** contiene la ficha completa del modelo activo: `run_id`, `trained_at_utc`, `data_sha256` (hashes de los 3 `.parquet`), `data_snapshot_dir`, `occupancy_thresholds` (umbrales calibrados en `df_val`), `dataset_summary` (filas, fechas y `embargo_minutes`), `station_categories`, `hyperparameters`, `metrics` (Validación, Test y Naive) y el bloque `promotion`.
- **`training_history.jsonl`** añade una línea JSON por cada ejecución o intento de promoción (*append-only*), permitiendo auditar la evolución histórica de métricas en Pandas o desde la pestaña **📊 Auditoría y MLOps** de Streamlit:

```python
import pandas as pd

df_hist = pd.read_json("models/lgbm_v1/training_history.jsonl", lines=True)
print(df_hist[["run_id", "trained_at_utc", "total_duration_sec"]])
```

---

## 🔄 Gobernanza: Promoción *Champion vs. Challenger* y Observabilidad de Drift

1. **Mecanismo de promoción (`src/modeling/retrain.py` / `smartrebalance-retrain`):**
   - El candidato (**Challenger**) se entrena aislado en `models/lgbm_candidate/`.
   - El **Champion** vigente (`models/lgbm_v1/`) y el **Challenger** se evalúan exactamente sobre el **mismo `df_test` reciente**.
   - Se calcula el **MAE ponderado** por criticidad operativa:

     ```math
     \text{WMAE} = 0{,}50 \cdot \text{MAE}_{+1\text{h}} + 0{,}35 \cdot \text{MAE}_{+2\text{h}} + 0{,}15 \cdot \text{MAE}_{+3\text{h}}
     ```

   - La promoción es **automática bajo umbral estricto**: solo se promueve si $`\text{WMAE}_{\text{Champion}} - \text{WMAE}_{\text{Challenger}} \ge 0{,}0005`$ (`--min-improvement`), archivando el Champion previo en `models/archive/lgbm_v1_<timestamp>/`. Todos los veredictos (`PROMOTED` / `REJECTED` / `INITIAL_CHAMPION`) quedan registrados en `training_history.jsonl`.
2. **Estrategia de reentrenamiento y detección de *drift* (`src/modeling/monitoring.py`):**
   - **Periódica:** Reentrenamiento semanal/quincenal mediante `smartrebalance-retrain --refresh-apis` conforme se acumulan nuevos `.parquet` diarios en `data/raw/historical/`.
   - **Basada en *drift*:** `evaluate_drift_alert()` calcula el **Population Stability Index (PSI)** frente al *baseline* y la degradación del MAE; si `PSI >= 0.20` o $\Delta\text{MAE} \ge 0.025$, emite la recomendación `TRIGGER_RETRAIN` en logs JSON estructurados.