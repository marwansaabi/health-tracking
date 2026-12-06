"""Project locations.

Real data lives under data/ (git-ignored). Setting HEALTH_DATA_DIR points the whole pipeline at
another folder, such as demo/ with synthetic data; paths are resolved on every call so the switch
works even after the modules are imported.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = ROOT / "demo"


def data_dir() -> Path:
    value = os.environ.get("HEALTH_DATA_DIR")
    if not value:
        return ROOT / "data"
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def raw_dir() -> Path:
    return data_dir() / "raw"


def db_path() -> Path:
    return data_dir() / "health.duckdb"


def is_demo() -> bool:
    return data_dir().resolve() == DEMO_DIR.resolve()
