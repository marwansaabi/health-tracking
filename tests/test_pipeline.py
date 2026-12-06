"""Daily SQL rules and pipeline atomicity, on small hand-made tables in a temporary database."""

from pathlib import Path

import pandas as pd
import pytest

from health_tracking import db, pipeline
from health_tracking.validate import ValidationFailed

DATES = pd.date_range("2026-11-01", periods=4)
FULL = "Breakfast,Lunch,Dinner,Snacks"


def source_tables(kcal_flag=("ok", "ok", "low", "ok"), weight_kg=70.0) -> dict[str, pd.DataFrame]:
    mfp_daily = pd.DataFrame({
        "date": DATES,
        "kcal": [3000.0, 2200.0, 800.0, 2900.0],
        "kcal_mfp_total": [3000.0, 2200.0, 800.0, 2900.0],
        "protein_g": 100.0, "carbs_g": 400.0, "fat_g": 70.0,
        "n_meals": [4, 3, 1, 4],
        "meals_logged": [FULL, "Breakfast,Lunch,Snacks", "Breakfast", FULL],
        "kcal_flag": list(kcal_flag),
    })
    weight_daily = pd.DataFrame({
        "date": DATES, "weight_kg": weight_kg, "weight_7d_mean": 70.0, "weight_7d_n": 7,
        "kcal_target": pd.array([3050] * 4, dtype="Int64"),
    })
    zepp_daily = pd.DataFrame({
        "date": DATES, "steps": [9000, 8000, None, 7000], "hr_minutes": [1430, 900, None, 1400],
        "sleep_start": pd.NaT, "sleep_end": pd.NaT, "sleep_total_min": 480.0, "sleep_deep_min": 60.0,
        "sleep_light_min": 300.0, "sleep_rem_min": 120.0, "sleep_awake_min": 5.0, "sleep_hr_bpm": 45.0,
        "rhr_bpm": 55.0, "trained": [True, False, None, True], "gym_minutes": 100.0, "gym_kcal": 600.0,
        "auto_sessions": 0.0, "auto_minutes": None, "zepp_kcal": 800,
    })
    mfp_foods = pd.DataFrame({
        "date": DATES, "meal": "Lunch", "label": "Arroz, 100 g", "brand": "", "food": "Arroz",
        "kcal": 350.0, "protein_g": 7.0, "carbs_g": 77.0, "fat_g": 1.0,
    })
    events = pd.DataFrame({
        "kind": ["sick", "active_job", "office_job"],
        "start_date": pd.to_datetime(["2026-11-02", "2026-10-01", "2026-11-03"]),
        "end_date": pd.to_datetime(["2026-11-02", "2026-11-30", None]),  # office: still going
        "days": ["all", "weekends", "weekdays"],
        "note": "",
    })
    return {"mfp_daily": mfp_daily, "mfp_foods": mfp_foods, "weight_daily": weight_daily,
            "zepp_daily": zepp_daily, "events": events}


def fake_sources(tmp_path: Path, tables: dict[str, pd.DataFrame]) -> list[pipeline.Source]:
    raw = tmp_path / "raw.txt"
    raw.write_text(str(tables["weight_daily"]["weight_kg"].tolist()))
    return [pipeline.Source("all", lambda: [raw], lambda: tables)]


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("HEALTH_DATA_DIR", str(tmp_path))
    return tmp_path


def test_daily_intake_rules(tmp_db, monkeypatch):
    monkeypatch.setattr(pipeline, "SOURCES", fake_sources(tmp_db, source_tables()))
    pipeline.update(log=lambda _: None)
    daily = db.read("SELECT date, intake_kcal, intake_source, steps_partial FROM daily ORDER BY date")

    assert daily["intake_source"].tolist()[:2] == ["logged", "target"]
    assert daily["intake_kcal"].tolist()[:2] == [3000, 3050]  # day 2 lacks dinner -> target
    assert pd.isna(daily.loc[2, "intake_kcal"])  # half-logged day stays unknown, never 0
    assert daily["steps_partial"].tolist()[:2] == [False, True]
    assert pd.isna(daily.loc[2, "steps_partial"])


def test_failed_validation_leaves_database_untouched(tmp_db, monkeypatch):
    monkeypatch.setattr(pipeline, "SOURCES", fake_sources(tmp_db, source_tables()))
    pipeline.update(log=lambda _: None)
    before = db.read("weight_daily")

    monkeypatch.setattr(pipeline, "SOURCES", fake_sources(tmp_db, source_tables(weight_kg=700.0)))
    with pytest.raises(ValidationFailed):
        pipeline.update(log=lambda _: None)
    pd.testing.assert_frame_equal(db.read("weight_daily"), before)


def test_unchanged_sources_are_skipped(tmp_db, monkeypatch):
    monkeypatch.setattr(pipeline, "SOURCES", fake_sources(tmp_db, source_tables()))
    assert pipeline.update(log=lambda _: None)
    assert pipeline.update(log=lambda _: None) == {}


def test_context_periods_become_daily_flags(tmp_db, monkeypatch):
    monkeypatch.setattr(pipeline, "SOURCES", fake_sources(tmp_db, source_tables()))
    pipeline.update(log=lambda _: None)
    daily = db.read("SELECT sick, active_job, office_job, high_load, travel FROM daily ORDER BY date")

    # 01/11 is a Sunday: the weekend active job applies, the weekday office job does not.
    assert daily["sick"].tolist() == [False, True, False, False]
    assert daily["active_job"].tolist() == [True, False, False, False]
    assert daily["office_job"].tolist() == [False, False, True, True]  # open period runs to the end
    assert not daily["high_load"].any() and not daily["travel"].any()


def test_period_ending_before_it_starts_is_rejected(tmp_db, monkeypatch):
    tables = source_tables()
    tables["events"].loc[0, "end_date"] = pd.Timestamp("2026-10-01")
    monkeypatch.setattr(pipeline, "SOURCES", fake_sources(tmp_db, tables))
    with pytest.raises(ValidationFailed):
        pipeline.update(log=lambda _: None)
