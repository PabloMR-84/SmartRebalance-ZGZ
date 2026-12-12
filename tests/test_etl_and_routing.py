"""Tests unitarios offline para ETL, Routing, Orquestación, Retrain y Agente."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from agent.graph import _log_decision_llmops, calcular_fallback_determinista
from etl.cleaning import (
    clean_historical_snapshots,
    clean_history,
    clean_patterns,
    clean_rankings,
    clean_rebalancing,
    clean_stations,
)
from etl.models_gold import (
    build_dim_calendar,
    build_dim_patterns,
    build_dim_stations,
    build_fact_snapshots,
    build_gold_dataset,
    generate_recurring_holidays,
)
from etl.utils import (
    auditar_merge,
    evaluar_cobertura_scheduler,
    obtener_tipos_columnas,
    parse_dict_field,
    safe_local_timestamp,
    safe_to_numeric,
)
from modeling.retrain import _append_audit_history, _clear_directory_files, _weighted_mae
from orchestration.dispatch import (
    append_fleet_history_log,
    clean_output_directory,
    resolve_history_log_path,
    resolve_target_timestamp,
)
from routing.demand import build_station_demands, load_saturation_thresholds
from routing.export import (
    export_routes_map_html,
    load_fleet_state_json,
    save_fleet_state_json,
    save_route_plan_json,
)
from routing.network import load_road_network
from routing.shifts import resolve_shift_fleet_plan, split_fleet_by_shift
from routing.solver import (
    build_default_depot_fleet_state,
    build_virtual_fleet_state,
    solve_cvrppd,
)


def test_etl_utils_and_cleaning_pipeline() -> None:
    df_sample = pd.DataFrame({"a": [1, 2], "b": ["10", "bad"]})
    tipos = obtener_tipos_columnas(df_sample)
    assert list(tipos.columns) == ["Columna", "Tipo_Dato", "Ejemplo"]
    assert parse_dict_field("{'k': 1}") == {"k": 1}
    assert parse_dict_field(None) == {}
    assert list(safe_to_numeric(df_sample["b"], default_val=-1.0)) == [10.0, -1.0]

    ts_ser = safe_local_timestamp(pd.Series(["2026-11-10T08:00:00Z", "2026-11-10T08:10:00+01:00"]))
    assert str(ts_ser.dt.tz) == "Europe/Madrid"

    # clean_stations (incluye registros fuera de rango físico)
    df_st_raw = pd.DataFrame(
        [
            {
                "id": 1,
                "name": " Estación Centro ",
                "lat": 41.65,
                "lon": -0.88,
                "capacity": 20,
                "bikesAvailable": 10,
                "anchorsFree": 10,
                "recordedAt": "2026-11-10T08:00:00Z",
            },
            {
                "id": 2,
                "name": "Estación Inválida",
                "lat": 41.66,
                "lon": -0.89,
                "capacity": 20,
                "bikesAvailable": 25,
                "anchorsFree": -2,
                "recordedAt": "2026-11-10T08:00:00Z",
            },
        ]
    )
    st_clean = clean_stations(df_st_raw)
    assert st_clean.loc[0, "name"] == "Estación Centro"
    assert pd.isna(st_clean.loc[1, "bikes_available"])
    assert pd.isna(st_clean.loc[1, "anchors_free"])

    # clean_rebalancing
    df_reb_raw = pd.DataFrame(
        [
            {
                "originStationId": 1,
                "destinationStationId": 2,
                "bikesToMove": 5,
                "timeWindow": "{'start': '2026-11-10T08:00:00Z', 'end': '2026-11-10T09:00:00Z'}",
                "expectedImpact": "{'emptiesAvoided': 2, 'fullsAvoided': 1}",
                "reasons": "['alta demanda']",
            }
        ]
    )
    reb_clean = clean_rebalancing(df_reb_raw)
    assert int(reb_clean.loc[0, "bikes_to_move"]) == 5
    assert int(reb_clean.loc[0, "empties_avoided"]) == 2

    # clean_rankings
    df_rk_raw = pd.DataFrame(
        [
            {
                "stationId": 1,
                "turnoverScore": 12.5,
                "emptyHours": 2,
                "fullHours": 1,
                "totalHours": 24,
                "problemHours": 3,
                "windowStart": "2026-11-09T00:00:00Z",
                "windowEnd": "2026-11-09T23:59:00Z",
                "generatedAt": "2026-11-10T00:05:00Z",
            }
        ]
    )
    rk_clean = clean_rankings(df_rk_raw)
    assert rk_clean.loc[0, "station_id"] == 1
    assert "problem_hour_share" in rk_clean.columns

    # clean_patterns
    df_pat_raw = pd.DataFrame(
        [
            {
                "stationId": 1,
                "dayType": "weekday",
                "hour": 8,
                "occupancyAvg": 0.55,
                "bikesAvg": 11.0,
                "generatedAt": "2026-11-09T23:00:00Z",
                "windowEnd": "2026-11-09T23:00:00Z",
            }
        ]
    )
    pat_clean = clean_patterns(df_pat_raw)
    assert pat_clean.loc[0, "day_type"] == "WEEKDAY"

    # clean_history
    df_hist_raw = pd.DataFrame(
        [
            {
                "day": "2026-11-09",
                "demandScore": 80,
                "avgOccupancy": 0.45,
                "balanceIndex": 0.72,
                "sampleCount": 144,
            }
        ]
    )
    hist_clean = clean_history(df_hist_raw)
    assert int(hist_clean.loc[0, "date_key"]) == 20261109

    # clean_historical_snapshots (con duplicado)
    df_snap_raw = pd.DataFrame(
        [
            {
                "stationId": 1,
                "recordedAt": "2026-11-10T08:00:00Z",
                "capacity": 20,
                "bikesAvailable": 10,
                "anchorsFree": 10,
                "lat": 41.65,
                "lon": -0.88,
            },
            {
                "stationId": 1,
                "recordedAt": "2026-11-10T08:00:00Z",
                "capacity": 20,
                "bikesAvailable": 10,
                "anchorsFree": 10,
                "lat": 41.65,
                "lon": -0.88,
            },
        ]
    )
    snap_clean = clean_historical_snapshots(df_snap_raw)
    assert len(snap_clean) == 1


def test_etl_gold_models_and_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    # Evitar llamada HTTP externa a Nager.Date
    monkeypatch.setattr("etl.models_gold.fetch_public_holidays", lambda years: set())

    holidays = generate_recurring_holidays([2026])
    assert "2026-10-12" in holidays

    df_st_silver = clean_stations(
        pd.DataFrame(
            [
                {"id": 1, "name": "St 1", "lat": 41.65, "lon": -0.88, "capacity": 20, "bikesAvailable": 10, "anchorsFree": 10},
                {"id": 2, "name": "St 2", "lat": 41.66, "lon": -0.89, "capacity": 20, "bikesAvailable": 4, "anchorsFree": 16},
            ]
        )
    )
    df_hist_silver = clean_history(
        pd.DataFrame(
            [{"day": "2026-11-09", "demandScore": 70, "avgOccupancy": 0.40, "balanceIndex": 0.65}]
        )
    )
    df_pat_silver = clean_patterns(
        pd.DataFrame(
            [
                {
                    "stationId": 1,
                    "dayType": "WEEKDAY",
                    "hour": 9,
                    "occupancyAvg": 0.50,
                    "bikesAvg": 10.0,
                    "generatedAt": "2026-11-09T20:00:00Z",
                    "windowEnd": "2026-11-09T20:00:00Z",
                }
            ]
        )
    )
    df_rk_silver = clean_rankings(
        pd.DataFrame(
            [
                {
                    "stationId": 1,
                    "turnoverScore": 8.0,
                    "emptyHours": 1,
                    "fullHours": 0,
                    "totalHours": 24,
                    "problemHours": 1,
                    "windowEnd": "2026-11-09T23:00:00Z",
                    "generatedAt": "2026-11-09T23:05:00Z",
                }
            ]
        )
    )
    df_snap_silver = clean_historical_snapshots(
        pd.DataFrame(
            [
                {"stationId": 1, "recordedAt": "2026-11-10T08:00:00Z", "capacity": 20, "bikesAvailable": 10, "anchorsFree": 10},
                {"stationId": 2, "recordedAt": "2026-11-10T08:00:00Z", "capacity": 20, "bikesAvailable": 2, "anchorsFree": 18},
            ]
        )
    )

    dim_st = build_dim_stations(df_st_silver)
    dim_pat = build_dim_patterns(df_pat_silver)
    fact_snap = build_fact_snapshots(df_snap_silver)
    dim_cal = build_dim_calendar(fact_snap, df_hist_silver)

    df_gold = build_gold_dataset(
        df_snapshots_gold=fact_snap,
        df_calendar=dim_cal,
        df_stations_gold=dim_st,
        df_patterns_gold=dim_pat,
        df_rankings_silver=df_rk_silver,
        df_history_silver=df_hist_silver,
    )
    assert len(df_gold) == len(fact_snap)
    audit = auditar_merge(fact_snap, dim_cal, df_gold, nombre_union="TestGold", strict=True)
    assert audit["se_multiplico"] is False

    cov = evaluar_cobertura_scheduler(fact_snap, df_stations=dim_st, df_calendar=dim_cal)
    assert len(cov) == 2
    assert (cov["pct_cobertura"] > 0).all()


def test_routing_demand_solver_export_and_dispatch_helpers(tmp_path: Path) -> None:
    # 1. Crear red viaria sintética (4 estaciones) sin OSMnx
    stations_df = pd.DataFrame(
        [
            {"station_id": 1, "name": "Donante 1", "latitude": 41.650, "longitude": -0.880, "capacity": 20},
            {"station_id": 2, "name": "Receptora 2", "latitude": 41.655, "longitude": -0.885, "capacity": 20},
            {"station_id": 3, "name": "Donante Suave 3", "latitude": 41.660, "longitude": -0.890, "capacity": 20},
            {"station_id": 4, "name": "Offline 4", "latitude": 41.665, "longitude": -0.895, "capacity": 20},
        ]
    )
    dist_rows = []
    for o in [1, 2, 3, 4]:
        for d in [1, 2, 3, 4]:
            dist_rows.append(
                {
                    "origin_id": o,
                    "destination_id": d,
                    "distance_m": 0.0 if o == d else 1200.0,
                    "duration_sec": 0.0 if o == d else 240.0,
                }
            )
    dim_st_path = tmp_path / "dim_stations.parquet"
    dist_path = tmp_path / "dim_station_distances.parquet"
    stations_df.to_parquet(dim_st_path, index=False)
    pd.DataFrame(dist_rows).to_parquet(dist_path, index=False)

    network = load_road_network(distances_path=dist_path, dim_stations_path=dim_st_path, graph_path=None)
    assert network.depot_source == "haversine_fallback"
    assert network.get_station_pair(1, 2) == (1200.0, 240.0)
    assert network.get_depot_to_station(1)[0] > 0
    assert network.get_station_to_depot(1)[0] > 0

    # 2. Demanda neta (incluyendo estación offline y cascada Nivel 3)
    ts_iso = "2026-11-10T09:00:00+01:00"
    pred_df = pd.DataFrame(
        [
            {"station_id": 1, "timestamp": "2026-11-10T08:50:00+01:00", "occupancy_pct": 0.90, "bikes_available": 18, "anchors_free": 2, "pred_lgbm_1h": 0.90, "pred_lgbm_2h": 0.88, "pred_lgbm_3h": 0.85},
            {"station_id": 1, "timestamp": ts_iso, "occupancy_pct": 0.95, "bikes_available": 19, "anchors_free": 1, "pred_lgbm_1h": 0.92, "pred_lgbm_2h": 0.90, "pred_lgbm_3h": 0.88},
            {"station_id": 2, "timestamp": ts_iso, "occupancy_pct": 0.05, "bikes_available": 1, "anchors_free": 19, "pred_lgbm_1h": 0.05, "pred_lgbm_2h": 0.10, "pred_lgbm_3h": 0.10},
            {"station_id": 3, "timestamp": ts_iso, "occupancy_pct": 0.70, "bikes_available": 14, "anchors_free": 6, "pred_lgbm_1h": 0.70, "pred_lgbm_2h": 0.72, "pred_lgbm_3h": 0.72},
            {"station_id": 4, "timestamp": ts_iso, "occupancy_pct": 0.00, "bikes_available": 0, "anchors_free": 0, "pred_lgbm_1h": 0.00, "pred_lgbm_2h": 0.00, "pred_lgbm_3h": 0.00},
        ]
    )
    preds_path = tmp_path / "predictions_lgbm.parquet"
    pred_df.to_parquet(preds_path, index=False)

    thresholds = load_saturation_thresholds(tmp_path / "missing_meta.json")
    assert thresholds[1] == 0.74

    ts_real, candidates = build_station_demands(
        df_predictions=pred_df,
        df_stations=stations_df,
        timestamp_iso=ts_iso,
        tau_mode=0.50,
        horizonte_prioritario="+1h/+2h",
        metadata_path=None,
        num_active_vehicles=2,
        enable_cascade=True,
    )
    assert 4 not in candidates["station_id"].tolist()  # offline excluida
    assert set(candidates["action"]).issuperset({"PICKUP", "DROPOFF"})

    # 3. Turnos y Solver CVRPPD (con candidatas y caso vacío)
    shift_info = resolve_shift_fleet_plan(ts_real, day_type_effective="WEEKDAY")
    assert shift_info["active_vans"] == 6

    fleet_depot = build_default_depot_fleet_state(num_vehicles=2, initial_load=5)
    active_f, standby_f = split_fleet_by_shift(fleet_depot, active_vans=2)
    assert len(active_f) == 2 and len(standby_f) == 4
    assert len(build_virtual_fleet_state(num_vehicles=2)) == 2

    plan = solve_cvrppd(
        candidates_df=candidates,
        network=network,
        fleet_state=active_f,
        timestamp_objetivo=ts_real,
        tau_mode=0.50,
        regimen="HIBRIDO",
        horizonte_prioritario="+1h/+2h",
        start_mode="depot",
        return_to_base=True,
        time_limit_sec=2,
    )
    assert plan.solver_status == "OPTIMAL_OR_FEASIBLE"
    assert plan.kpis.total_stops > 0

    empty_plan = solve_cvrppd(
        candidates_df=candidates.iloc[0:0],
        network=network,
        fleet_state=active_f,
        timestamp_objetivo=ts_real,
        tau_mode=0.50,
        regimen="HIBRIDO",
        horizonte_prioritario="+1h/+2h",
    )
    assert empty_plan.solver_status == "NO_CANDIDATES"

    # 4. Exportación JSON, fleet_state y mapa Folium
    plan_json = save_route_plan_json(plan, tmp_path / "out" / "plan.json")
    state_json = save_fleet_state_json(plan.final_fleet_state, tmp_path / "out" / "fleet_state.json")
    loaded_state = load_fleet_state_json(state_json)
    assert plan_json.exists() and len(loaded_state) == 2

    map_html = export_routes_map_html(
        plan=plan,
        output_path=tmp_path / "out" / "map.html",
        graph_path=None,
        initial_fleet_state=active_f,
        day_type_effective="WEEKDAY",
    )
    assert map_html.exists() and "leaflet" in map_html.read_text(encoding="utf-8").lower()

    # 5. Utilidades de Orquestación, Retrain y Agente
    assert resolve_target_timestamp(preds_path) == ts_real.isoformat()
    hist_log = resolve_history_log_path(tmp_path / "out")
    append_fleet_history_log(hist_log, plan, tmp_path / "out")
    assert hist_log.exists()
    clean_output_directory(tmp_path / "out", auto_confirm=True)
    assert not list((tmp_path / "out").iterdir())

    wmae = _weighted_mae({"1h": {"mae": 0.10}, "2h": {"mae": 0.12}, "3h": {"mae": 0.14}})
    assert pytest.approx(wmae, abs=1e-6) == 0.113
    retrain_dir = tmp_path / "prod_model"
    hist_path = _append_audit_history(
        retrain_dir,
        {"run_id": "test_run", "trained_at_utc": "2026-12-12T00:00:00+00:00"},
        {"decision": "PROMOTED", "promoted": True},
    )
    assert hist_path.exists()
    _clear_directory_files(retrain_dir)

    fb = calcular_fallback_determinista("TimeoutError")
    assert fb.regimen == "HIBRIDO" and fb.tau_mode == 0.50
    agent_log = tmp_path / "agent_log.jsonl"
    _log_decision_llmops(agent_log, ts_iso, "Sin incidencias", fb.model_dump(), "FALLBACK_DETERMINISTA", 0.12)
    saved = json.loads(agent_log.read_text(encoding="utf-8").strip())
    assert saved["fuente_decision"] == "FALLBACK_DETERMINISTA"