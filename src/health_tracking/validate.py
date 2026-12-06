"""Data contracts for every table: the pipeline stops before writing if any check fails.

Bounds are deliberately wide. They catch broken parsing or impossible values (a 700 kg weigh-in,
a duplicated day, 30 hours of sleep), not unusual days, which are flagged elsewhere.
"""

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from health_tracking import context

MEALS = ["Breakfast", "Lunch", "Dinner", "Snacks"]


def _unique_date(**kwargs) -> pa.Column:
    return pa.Column("datetime64[us]", unique=True, nullable=False, **kwargs)


def _continuous_dates(df: pd.DataFrame) -> bool:
    """Daily tables are full calendars: one row per day, no gaps."""
    dates = df["date"].sort_values()
    return bool((dates.diff().dropna() == pd.Timedelta(days=1)).all())


def _nullable_range(lo: float, hi: float) -> pa.Column:
    return pa.Column(float, pa.Check.in_range(lo, hi), nullable=True, coerce=True)


CALENDAR = pa.Check(_continuous_dates, error="dates are not one row per day without gaps")

SCHEMAS: dict[str, pa.DataFrameSchema] = {
    "weight_daily": pa.DataFrameSchema(
        {
            "date": _unique_date(),
            "weight_kg": _nullable_range(40, 150),
            "weight_7d_mean": _nullable_range(40, 150),
            "kcal_target": _nullable_range(1000, 6000),
        },
        checks=CALENDAR,
    ),
    "mfp_foods": pa.DataFrameSchema(
        {
            "date": pa.Column("datetime64[us]", nullable=False),
            "meal": pa.Column(str, pa.Check.isin(MEALS)),
            "label": pa.Column(str, pa.Check.str_length(min_value=1)),
            "kcal": _nullable_range(0, 3000),
            "protein_g": _nullable_range(0, 300),
            "carbs_g": _nullable_range(0, 600),
            "fat_g": _nullable_range(0, 300),
        },
    ),
    "mfp_daily": pa.DataFrameSchema(
        {
            "date": _unique_date(),
            # Logging errors of over 10 000 kcal happen and are flagged "high"; only parsing failures go above this.
            "kcal": _nullable_range(0, 20000),
            "kcal_flag": pa.Column(str, pa.Check.isin(["ok", "low", "high"]), nullable=True),
        },
        checks=[
            CALENDAR,
            pa.Check(
                lambda d: ((d["kcal"] - d["kcal_mfp_total"]).abs() <= 1) | d["kcal"].isna(),
                element_wise=False,
                error="summed food kcal differ from MyFitnessPal's own TOTALS row",
            ),
        ],
    ),
    "zepp_daily": pa.DataFrameSchema(
        {
            "date": _unique_date(),
            "steps": _nullable_range(0, 100_000),
            "hr_minutes": _nullable_range(0, 1440),
            "sleep_total_min": _nullable_range(60, 1080),
            "rhr_bpm": _nullable_range(30, 120),
            "sleep_hr_bpm": _nullable_range(30, 120),
        },
        checks=CALENDAR,
    ),
    "zepp_workouts": pa.DataFrameSchema(
        {
            "start": pa.Column("datetime64[us]", unique=True),
            "minutes": pa.Column(float, pa.Check.in_range(0, 600)),
            "kind": pa.Column(str),
        },
    ),
    "events": pa.DataFrameSchema(
        {
            "kind": pa.Column(str, pa.Check.isin(context.KINDS)),
            "start_date": pa.Column("datetime64[us]", nullable=False),
            "end_date": pa.Column("datetime64[us]", nullable=True),
            "days": pa.Column(str, pa.Check.isin(context.DAYS)),
        },
        checks=pa.Check(
            lambda d: d["end_date"].isna() | (d["end_date"] >= d["start_date"]),
            error="a period ends before it starts",
        ),
    ),
    "daily": pa.DataFrameSchema(
        {
            "date": _unique_date(),
            "intake_source": pa.Column(str, pa.Check.isin(["logged", "target"]), nullable=True),
            "intake_kcal": _nullable_range(0, 20000),
        },
        checks=[
            CALENDAR,
            pa.Check(
                lambda d: d["intake_kcal"].notna() == d["intake_source"].notna(),
                error="intake_kcal and intake_source must be empty together",
            ),
        ],
    ),
}


class ValidationFailed(Exception):
    """Raised with a readable report of every failed check."""


def validate(name: str, df: pd.DataFrame) -> pd.DataFrame:
    schema = SCHEMAS.get(name)
    if schema is None:
        return df
    try:
        # lazy=True collects every failure instead of stopping at the first one. The table is
        # written as built; coercion here is only for checking.
        schema.validate(df, lazy=True)
        return df
    except SchemaErrors as err:
        cases = err.failure_cases
        rows = []
        for case in cases.itertuples():
            index = case.index
            date = df.loc[index, "date"] if index in df.index and "date" in df.columns else None
            rows.append({
                "table": name,
                "column": case.column,
                "check": case.check,
                "value": case.failure_case,
                "date": f"{date:%Y-%m-%d}" if isinstance(date, pd.Timestamp) else "",
            })
        report = pd.DataFrame(rows).head(30).to_string(index=False)
        raise ValidationFailed(f"{len(cases)} failed check(s) in '{name}':\n{report}") from None
