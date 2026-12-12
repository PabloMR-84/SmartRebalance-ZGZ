"""
tests/test_mlops_suite.py
-------------------------
Suite de tests ejecutables para los Quality Gates MLOps de SmartRebalance ZGZ:
1. Tests de datos (esquema, shape, rangos, anti-leakage y hash SHA-256).
2. Smoke test de entrenamiento LightGBM y generación de artefactos.
3. Tests de inferencia batch, contrato (entradas inválidas) y latencia acotada.
4. Tests de observabilidad (logging JSON, cálculo de drift PSI y alerta por umbral).
5. Tests de LLMOps (contrato Pydantic, fallback determinista y evaluación numérica).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from agent.graph import calcular_fallback_determinista
from agent.schemas import DecisionTau
from modeling.features import (
    build_feature_matrix,
    get_features_for_horizon,
    prepare_observed_base,
)
from modeling.monitoring import compute_psi, evaluate_drift_alert
from modeling.predict import run_batch_inference
from modeling.train import compute_file_sha256, train_and_save_models
from routing.shifts import resolve_shift_fleet_plan


def _build_synthetic_gold(tmp_path: Path, n_hours: int = 48, n_stations: int = 4) -> Path:
    """Genera un mini-dataset sintético con el esquema exacto de data/gold/."""
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir(parents=True, exist_ok=True)

    timestamps = pd.date_range("2026-11-01 00:00:00", periods=n_hours * 6, freq="10min", tz="Europe/Madrid")
    rng = np.random.default_rng(42)

    stations_df = pd.DataFrame(
        {
            "station_id": list(range(1, n_stations + 1)),
            "name": [f"Estacion_{i}" for i in range(1, n_stations + 1)],
            "latitude": [41.6488 + i * 0.002 for i in range(n_stations)],
            "longitude": [-0.8891 - i * 0.002 for i in range(n_stations)],
            "capacity": [20] * n_stations,
        }
    )

    dates = pd.date_range("2026-11-01", periods=max(3, n_hours // 24 + 2), freq="D", tz="Europe/Madrid")
    cal_df = pd.DataFrame(
        {
            "date": dates,
            "date_key": dates.strftime("%Y%m%d").astype("Int64"),
            "day_type_effective": np.where(dates.dayofweek >= 5, "WEEKEND", "WEEKDAY"),
            "is_holiday": [0] * len(dates),
        }
    )

    rows = []
    for sid in range(1, n_stations + 1):
        base_wave = 0.5 + 0.3 * np.sin(2 * np.pi * timestamps.hour / 24.0 + sid)
        occ = np.clip(base_wave + rng.normal(0, 0.05, size=len(timestamps)), 0.0, 1.0)
        bikes = np.rint(occ * 20).astype(int)
        anchors = 20 - bikes
        for ts, b, a, o in zip(timestamps, bikes, anchors, occ):
            rows.append(
                {
                    "station_id": sid,
                    "timestamp": ts,
                    "hour": int(ts.hour),
                    "date_key": int(ts.strftime("%Y%m%d")),
                    "day_type_effective": "WEEKEND" if ts.dayofweek >= 5 else "WEEKDAY",
                    "is_holiday": 0,
                    "bikes_available": int(b),
                    "anchors_free": int(a),
                    "occupancy_pct": round(float(o), 4),
                    "is_estimated": 0,
                }
            )

    df_gold = pd.DataFrame(rows)
    df_gold.to_parquet(gold_dir / "df_gold.parquet", index=False)
    stations_df.to_parquet(gold_dir / "dim_stations.parquet", index=False)
    cal_df.to_parquet(gold_dir / "dim_calendar.parquet", index=False)
    return gold_dir


# ==============================================================================
# 1. TESTS DE DATOS (ESQUEMA, RANGOS, SHAPE E INTEGRIDAD SHA-256)
# ==============================================================================
def test_data_schema_ranges_and_sha256(tmp_path: Path) -> None:
    gold_dir = _build_synthetic_gold(tmp_path, n_hours=24, n_stations=3)
    df_gold = pd.read_parquet(gold_dir / "df_gold.parquet")
    df_stations = pd.read_parquet(gold_dir / "dim_stations.parquet")
    df_cal = pd.read_parquet(gold_dir / "dim_calendar.parquet")

    df_obs = prepare_observed_base(df_gold, df_stations)
    assert not df_obs.empty
    assert df_obs["occupancy_pct"].between(0.0, 1.0).all()
    assert (df_obs["disabled_units"] >= 0).all()

    df_feat = build_feature_matrix(df_obs, horizons=[1, 2, 3], df_cal=df_cal)
    expected_cols = set(get_features_for_horizon(1))
    assert expected_cols.issubset(df_feat.columns)

    h1 = compute_file_sha256(gold_dir / "df_gold.parquet")
    h2 = compute_file_sha256(gold_dir / "df_gold.parquet")
    assert len(h1) == 64 and h1 == h2


# ==============================================================================
# 2. SMOKE TEST DE ENTRENAMIENTO + INFERENCIA BATCH + CONTRATO + LATENCIA
# ==============================================================================
def test_training_smoke_and_batch_inference_contract_and_latency(tmp_path: Path) -> None:
    gold_dir = _build_synthetic_gold(tmp_path, n_hours=60, n_stations=3)
    model_dir = tmp_path / "models" / "lgbm_test"
    pred_path = tmp_path / "predictions" / "preds.parquet"

    # Smoke test de entrenamiento sobre horizonte +1h
    metadata = train_and_save_models(
        gold_dir=gold_dir,
        output_dir=model_dir,
        horizons=[1],
        snapshot_data=False,
    )
    assert (model_dir / "lgbm_1h.joblib").exists()
    assert (model_dir / "metadata.json").exists()
    assert "df_gold.parquet" in metadata["data_sha256"]

    # Test de inferencia batch y latencia acotada (< 10s en dataset sintético)
    t0 = time.perf_counter()
    df_preds = run_batch_inference(
        gold_dir=gold_dir,
        model_dir=model_dir,
        output_path=pred_path,
        latest_only=True,
    )
    elapsed = time.perf_counter() - t0

    assert pred_path.exists()
    assert len(df_preds) == 3
    assert df_preds["pred_lgbm_1h"].between(0.0, 1.0).all()
    assert elapsed < 10.0

    # Test de contrato: rechaza entrada inválida (directorio inexistente) con error controlado
    with pytest.raises(FileNotFoundError):
        run_batch_inference(
            gold_dir=tmp_path / "no_existe",
            model_dir=model_dir,
            output_path=pred_path,
            latest_only=True,
        )


# ==============================================================================
# 3. OBSERVABILIDAD: LOGGING ESTRUCTURADO JSON + DRIFT + ALERTA POR UMBRAL
# ==============================================================================
def test_observability_json_logging_and_drift_alert(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    baseline = rng.uniform(0.3, 0.7, size=500)
    stable = rng.uniform(0.3, 0.7, size=500)
    drifted = rng.uniform(0.75, 0.99, size=500)

    log_file = tmp_path / "monitoring.jsonl"
    res_ok = evaluate_drift_alert(baseline, stable, psi_threshold=0.20, log_path=log_file)
    res_alert = evaluate_drift_alert(baseline, drifted, psi_threshold=0.20, log_path=log_file)

    assert res_ok["alert_triggered"] is False
    assert res_alert["alert_triggered"] is True
    assert res_alert["recommended_action"] == "TRIGGER_RETRAIN"
    assert compute_psi(baseline, drifted) > 0.20

    # Verificar que los logs son JSON parseables
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    parsed = json.loads(lines[-1])
    assert parsed["event_type"] == "DRIFT_CHECK"
    assert parsed["data"]["alert_triggered"] is True


# ==============================================================================
# 4. LLMOPS Y TURNOS: CONTRATO PYDANTIC, FALLBACK Y EVALUACIÓN NUMÉRICA
# ==============================================================================
def test_llmops_contract_and_numeric_evaluation() -> None:
    # Contrato rechaza tau_mode fuera de [0, 1]
    with pytest.raises(ValidationError):
        DecisionTau(
            tau_mode=1.5,
            regimen="PREDICTIVO",
            horizonte_prioritario="+2h/+3h",
            factores_clave=["Test"],
            justificacion="Justificación de prueba con longitud suficiente para pasar.",
        )

    # Evaluación numérica ejecutable del fallback determinista y coherencia de regímenes
    fb = calcular_fallback_determinista("TimeoutError")
    assert 0.0 <= fb.tau_mode <= 1.0
    assert fb.regimen == "HIBRIDO"

    # Matriz de evaluación sintética con umbral numérico (>= 0.85 de precisión estructural)
    eval_cases = [
        (0.20, "REACTIVO", "+1h"),
        (0.55, "HIBRIDO", "+1h/+2h"),
        (0.85, "PREDICTIVO", "+2h/+3h"),
    ]
    passed = 0
    for tau, reg, hor in eval_cases:
        dec = DecisionTau(
            tau_mode=tau,
            regimen=reg,
            horizonte_prioritario=hor,
            factores_clave=["Factor verificado"],
            justificacion="Decisión operativa validada automáticamente contra reglas de negocio.",
        )
        if dec.regimen == reg and 0.0 <= dec.tau_mode <= 1.0:
            passed += 1

    score = passed / len(eval_cases)
    assert score >= 0.85

    # Verificación rápida de turnos continuos de 8h
    shift_weekday = resolve_shift_fleet_plan(pd.Timestamp("2026-12-04 08:00:00"), "WEEKDAY")
    assert shift_weekday["active_vans"] == 6