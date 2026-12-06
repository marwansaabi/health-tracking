"""Print a quick profile of every CSV in the Zepp export: columns, date range, gaps.

Exploration only; the cleaning step lives in zepp.py once we pick what to use.
Usage: uv run health profile-zepp [export_dir]
"""

import sys
from pathlib import Path

import pandas as pd

from health_tracking import paths

# Column holding the day (or timestamp) for each file.
DATE_COLUMN = {
    "ACTIVITY": "date",
    "ACTIVITY_MINUTE": "date",
    "ACTIVITY_STAGE": "date",
    "BODY": "time",
    "HEALTH_DATA": "date",
    "HEARTRATE": "time",
    "HEARTRATE_AUTO": "date",
    "SLEEP": "date",
    "SLEEP_MINUTE": "date",
    "SPORT": "startTime",
    "USER": None,
}


def profile(csv: Path, date_col: str | None) -> None:
    df = pd.read_csv(csv, encoding="utf-8-sig", na_values=["null"], escapechar="\\")
    print(f"\n## {csv.parent.name}  ({len(df)} rows)")
    print("columns:", ", ".join(df.columns))
    if df.empty or date_col is None:
        return
    days = pd.to_datetime(df[date_col], utc=date_col != "date").dt.tz_localize(None).dt.normalize()
    full = pd.date_range(days.min(), days.max(), freq="D")
    missing = full.difference(days.unique())
    print(f"range: {days.min():%Y-%m-%d} -> {days.max():%Y-%m-%d}  |  days with data: {days.nunique()}/{len(full)}")
    if len(missing):
        shown = ", ".join(f"{d:%m-%d}" for d in missing[:15])
        print(f"missing days ({len(missing)}): {shown}{' ...' if len(missing) > 15 else ''}")
    dup = df.duplicated().sum()
    if dup:
        print(f"exact duplicate rows: {dup}")
    numeric = df.select_dtypes("number")
    if not numeric.empty:
        print(numeric.describe().T[["count", "min", "50%", "max"]].round(1).to_string())


def main() -> None:
    export_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else next((paths.raw_dir() / "zepp").glob("*/"), None)
    for folder, date_col in DATE_COLUMN.items():
        for csv in sorted((export_dir / folder).glob("*.csv")):
            profile(csv, date_col)


if __name__ == "__main__":
    main()
