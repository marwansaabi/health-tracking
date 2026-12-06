import pandas as pd
import pytest

from health_tracking.validate import ValidationFailed, validate


def weight_frame(n: int = 10) -> pd.DataFrame:
    dates = pd.date_range("2026-09-01", periods=n)
    return pd.DataFrame({
        "date": dates,
        "weight_kg": 70.0,
        "weight_7d_mean": 70.0,
        "weight_7d_n": 7,
        "kcal_target": pd.array([3000] * n, dtype="Int64"),
    })


def test_clean_table_passes():
    validate("weight_daily", weight_frame())


def test_impossible_value_is_reported_with_its_date():
    df = weight_frame()
    df.loc[3, "weight_kg"] = 700
    with pytest.raises(ValidationFailed, match="2026-09-04"):
        validate("weight_daily", df)


def test_duplicated_and_missing_days_fail():
    df = weight_frame()
    with pytest.raises(ValidationFailed, match="field_uniqueness"):
        validate("weight_daily", pd.concat([df, df.iloc[[2]]]))
    with pytest.raises(ValidationFailed, match="without gaps"):
        validate("weight_daily", df.drop(index=5))
