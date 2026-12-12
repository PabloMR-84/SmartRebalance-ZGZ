"""
src/modeling/monitoring.py
--------------------------
Módulo de observabilidad MLOps para SmartRebalance ZGZ:
- Logging estructurado en formato JSON Lines (parseable por máquina).
- Cálculo de drift de distribución (PSI) y degradación de error (MAE) frente a un baseline.
- Evaluación de alertas por umbral configurable para disparar reentrenamiento.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_PSI_ALERT_THRESHOLD: float = 0.20
DEFAULT_MAE_DEGRADATION_THRESHOLD: float = 0.025


def log_structured_event(
    log_path: Path,
    event_type: str,
    level: str = "INFO",
    message: str = "",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Escribe un evento de observabilidad en formato JSON estructurado (JSONL)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "level": level.upper(),
        "event_type": event_type,
        "message": message,
        "data": payload or {},
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def compute_psi(
    baseline_values: np.ndarray | pd.Series,
    current_values: np.ndarray | pd.Series,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Calcula el Population Stability Index (PSI) entre la distribución baseline y la actual."""
    base = np.asarray(baseline_values, dtype=float)
    curr = np.asarray(current_values, dtype=float)
    base = base[~np.isnan(base)]
    curr = curr[~np.isnan(curr)]

    if len(base) == 0 or len(curr) == 0:
        raise ValueError("Las series baseline y current no pueden estar vacías para calcular PSI.")

    edges = np.linspace(0.0, 1.0, bins + 1)
    base_counts, _ = np.histogram(np.clip(base, 0.0, 1.0), bins=edges)
    curr_counts, _ = np.histogram(np.clip(curr, 0.0, 1.0), bins=edges)

    base_pct = np.clip(base_counts / base_counts.sum(), eps, 1.0)
    curr_pct = np.clip(curr_counts / curr_counts.sum(), eps, 1.0)

    psi = float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))
    return round(psi, 5)


def evaluate_drift_alert(
    baseline_values: np.ndarray | pd.Series,
    current_values: np.ndarray | pd.Series,
    psi_threshold: float = DEFAULT_PSI_ALERT_THRESHOLD,
    baseline_mae: float | None = None,
    current_mae: float | None = None,
    mae_degradation_threshold: float = DEFAULT_MAE_DEGRADATION_THRESHOLD,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Evalúa drift frente a baseline y devuelve bandera de alerta y recomendación."""
    psi = compute_psi(baseline_values, current_values)
    psi_alert = psi >= psi_threshold

    mae_delta = None
    mae_alert = False
    if baseline_mae is not None and current_mae is not None:
        mae_delta = round(float(current_mae - baseline_mae), 5)
        mae_alert = mae_delta >= mae_degradation_threshold

    alert_triggered = bool(psi_alert or mae_alert)
    result: dict[str, Any] = {
        "psi": psi,
        "psi_threshold": psi_threshold,
        "psi_alert": psi_alert,
        "mae_delta": mae_delta,
        "mae_alert": mae_alert,
        "alert_triggered": alert_triggered,
        "recommended_action": "TRIGGER_RETRAIN" if alert_triggered else "OK",
    }

    if log_path is not None:
        log_structured_event(
            log_path=log_path,
            event_type="DRIFT_CHECK",
            level="WARNING" if alert_triggered else "INFO",
            message="Drift detectado sobre umbral" if alert_triggered else "Distribución estable",
            payload=result,
        )
    return result