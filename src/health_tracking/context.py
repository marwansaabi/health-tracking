"""Life context written by hand: periods of illness, work and load that the devices cannot see.

Input:  <data>/raw/context/events.csv, one row per period:
        kind, start_date, end_date (empty = still going), days (all | weekdays | weekends), note
Tables: events (as written). The daily table turns them into one boolean column per kind
        (sql/daily.sql), so a new kind needs a line there and in KINDS.
"""

from pathlib import Path

import pandas as pd

from health_tracking import paths


def events_path() -> Path:
    return paths.raw_dir() / "context/events.csv"


KINDS = ["sick", "travel", "active_job", "office_job", "high_load"]
DAYS = ["all", "weekdays", "weekends"]


def raw_files() -> list[Path]:
    return [events_path()]


def build(path: Path | None = None) -> dict[str, pd.DataFrame]:
    events = pd.read_csv(path or events_path(), dtype={"kind": str, "days": str, "note": str})
    for col in ("start_date", "end_date"):
        events[col] = pd.to_datetime(events[col], format="%Y-%m-%d")
    events["days"] = events["days"].fillna("all")
    events["note"] = events["note"].fillna("")
    return {"events": events}
