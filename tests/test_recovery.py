import numpy as np
import pandas as pd

from health_tracking import recovery


def fake_daily() -> pd.DataFrame:
    dates = pd.date_range("2026-11-01", periods=5)
    return pd.DataFrame({
        "date": dates,
        # Night that ended on the morning of each date: HR 40, 41, 42...
        "sleep_hr_bpm": [40.0, 41, 42, 43, 44],
        "sleep_total_min": 480.0,
        "sleep_deep_min": 60.0,
        "sleep_start": dates - pd.Timedelta(minutes=30),  # in bed at 23:30 the evening before
        "rhr_bpm": 55.0,
        "intake_kcal": [3000.0, np.nan, 3000, 3000, 3000],
        "kcal": 3000.0,
        "carbs_g": 450.0,
        "steps": 9000,
        "trained": [True, False, True, False, True],
    })


def test_day_is_paired_with_the_following_night():
    x = recovery.night_after(fake_daily(), "2026-11-01", "2026-11-04")
    # Day 01/11 -> the night that ends on 02/11 (HR 41), not the one that ended on 01/11.
    assert x.loc["2026-11-01", "next_sleep_hr_bpm"] == 41
    assert x.loc["2026-11-04", "next_sleep_hr_bpm"] == 44
    assert x.loc["2026-11-01", "bed_hour"] == 23.5
    assert x.loc["2026-11-02", "unknown_intake"] == 1


def test_only_friday_and_saturday_are_weekend_nights():
    dates = pd.date_range("2026-11-02", periods=7)  # Monday to Sunday
    daily = fake_daily().iloc[:0].reindex(range(7)).assign(date=dates, trained=False)
    x = recovery.night_after(daily, "2026-11-02", "2026-11-08")
    assert x["weekend_night"].tolist() == [0, 0, 0, 0, 1, 1, 0]


def test_last_day_has_no_following_night():
    x = recovery.night_after(fake_daily(), "2026-11-01", "2026-11-05")
    assert pd.isna(x.loc["2026-11-05", "next_sleep_hr_bpm"])


def test_change_point_finds_a_level_shift():
    index = pd.date_range("2026-09-01", periods=60)
    values = np.r_[np.full(40, 55.0), np.full(20, 62.0)] + np.random.default_rng(0).normal(0, 1, 60)
    cp = recovery.change_point(pd.Series(values, index=index))
    assert abs((cp["date"] - index[40]).days) <= 2
    assert round(cp["mean_after"] - cp["mean_before"]) == 7
