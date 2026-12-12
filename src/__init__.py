"""
src/__init__.py
---------------
Paquete modular del proyecto SmartRebalance ZGZ.
"""

from etl.cleaning import clean_historical_snapshots, clean_stations
from etl.config import GOLD_DIR, RAW_DIR, ROOT_DIR, SILVER_DIR
from etl.io import (
    confirm_and_reset_output_dirs,
    fetch_all_raw_data,
    load_historical_parquets,
)
from etl.models_gold import build_gold_dataset
from etl.utils import obtener_tipos_columnas, parse_dict_field

__all__ = [
    "ROOT_DIR",
    "RAW_DIR",
    "SILVER_DIR",
    "GOLD_DIR",
    "confirm_and_reset_output_dirs",
    "fetch_all_raw_data",
    "load_historical_parquets",
    "clean_stations",
    "clean_historical_snapshots",
    "build_gold_dataset",
    "obtener_tipos_columnas",
    "parse_dict_field",
]