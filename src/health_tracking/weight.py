"""Turn the weekly weight sheet into a long daily table with a 7-day rolling mean.

Input:  <data>/raw/weight/<name>.xlsx (sheet "Seguimiento peso": one row per week, one column per weekday)
Tables: weight_daily (with the weekly kcal target from column L), weight_notes
"""

from pathlib import Path

import pandas as pd

from health_tracking import paths


def sheet_path() -> Path:
    """The single workbook in <data>/raw/weight/."""
    files = sorted((paths.raw_dir() / "weight").glob("*.xlsx"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one .xlsx in {paths.raw_dir() / 'weight'}, found {len(files)}")
    return files[0]


DAY_COLUMNS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
ROLLING_DAYS = 7
# A trailing mean over fewer than 4 weigh-ins is too noisy to call a trend.
ROLLING_MIN_OBS = 4


def load_weekly(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Seguimiento peso")
    df = df.rename(columns={"Semana": "week", "Fecha inicio": "start_date", "Observaciones": "notes"})
    df["start_date"] = pd.to_datetime(df["start_date"])
    # The first row may start mid-week, so anchor every row to its Monday instead of trusting column B.
    df["monday"] = df["start_date"] - pd.to_timedelta(df["start_date"].dt.day_of_week, unit="D")
    return df


def to_long(weekly: pd.DataFrame) -> pd.DataFrame:
    long = weekly.melt(
        id_vars=["week", "monday"], value_vars=DAY_COLUMNS, var_name="weekday", value_name="weight_kg"
    )
    long["date"] = long["monday"] + pd.to_timedelta(long["weekday"].map(DAY_COLUMNS.index), unit="D")
    # "-" and blanks both mean "not weighed".
    long["weight_kg"] = pd.to_numeric(long["weight_kg"], errors="coerce")
    long = long.dropna(subset=["weight_kg"]).sort_values("date")

    if long["date"].duplicated().any():
        raise ValueError("Duplicate dates in weight sheet")

    # Reindex to a full calendar so the rolling window counts days, not rows.
    daily = long.set_index("date")[["weight_kg"]].asfreq("D")
    daily["weight_7d_mean"] = (
        daily["weight_kg"].rolling(ROLLING_DAYS, min_periods=ROLLING_MIN_OBS).mean().round(2)
    )
    daily["weight_7d_n"] = daily["weight_kg"].rolling(ROLLING_DAYS, min_periods=1).count().astype(int)
    return daily.reset_index()


def _clean_note(value) -> str:
    # Excel stores 2850 as 2850.0; keep it as written.
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def notes_table(weekly: pd.DataFrame) -> pd.DataFrame:
    notes = weekly.loc[weekly["notes"].notna(), ["week", "monday", "notes"]]
    return notes.rename(columns={"monday": "week_monday"}).assign(notes=lambda d: d["notes"].map(_clean_note))


def kcal_targets(weekly: pd.DataFrame, dates: pd.Series) -> pd.Series:
    """Numeric notes are the weekly kcal target; a target holds until the next one."""
    numeric = pd.to_numeric(weekly["notes"], errors="coerce")
    starts = pd.Series(numeric.values, index=weekly["monday"]).dropna().sort_index()
    # Each date takes the latest target whose week started on or before it; earlier dates stay empty.
    return starts.reindex(dates, method="ffill").astype("Int64").values


def raw_files() -> list[Path]:
    return [sheet_path()]


def build(path: Path | None = None) -> dict[str, pd.DataFrame]:
    weekly = load_weekly(path or sheet_path())
    daily = to_long(weekly)
    daily["kcal_target"] = kcal_targets(weekly, daily["date"])
    return {"weight_daily": daily, "weight_notes": notes_table(weekly)}
