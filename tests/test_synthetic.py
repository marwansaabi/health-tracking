"""End to end on synthetic data: raw files -> parsers -> validation -> DuckDB, checked against the truth."""

import pandas as pd
import pytest

from health_tracking import db, energy, pipeline, synthetic


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    truth = synthetic.generate(out, seed=3)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HEALTH_DATA_DIR", str(out))
        pipeline.update(log=lambda _: None)
        daily = db.read("daily")
    daily = daily.assign(date=pd.to_datetime(daily["date"])).set_index("date")
    return daily, truth


def test_parsers_read_back_what_was_written(demo):
    daily, truth = demo
    j = daily.join(truth.add_suffix("_true"))
    seen = j["sleep_total_min"].notna()
    assert (j.loc[seen, "sleep_total_min"] == j.loc[seen, "sleep_total_true_true"]).all()
    weighed = j["weight_kg"].notna()
    assert (j.loc[weighed, "weight_kg"] == j.loc[weighed, "weight_scale_true"]).all()
    # HR is the 5th percentile of noisy minutes: close to the true level, slightly below it.
    assert abs((j["sleep_hr_bpm"] - j["sleep_hr_true_true"]).mean()) < 2


def test_intake_rules_match_how_each_day_was_logged(demo):
    daily, truth = demo
    got = daily["intake_source"].fillna("unknown")
    expected = truth["logging"].map({"full": "logged", "off_app": "target", "partial": "unknown", "none": "unknown"})
    # A day finished off the app can log so little that it looks half-logged; then it is rightly unknown.
    ambiguous = (truth["logging"] == "off_app") & (daily["kcal_flag"] == "low")
    assert (got[~ambiguous] == expected[~ambiguous]).all()
    assert (got[ambiguous] == "unknown").all()


def test_context_flags_follow_the_events(demo):
    daily, truth = demo
    for kind in ["sick", "travel", "active_job", "office_job", "high_load"]:
        assert (daily[kind] == truth[kind]).all(), kind


def test_kalman_recovers_the_true_expenditure(demo):
    daily, truth = demo
    df = energy.load_window(daily.reset_index(), str(daily.index.min().date()), str(daily.index.max().date()))
    states = energy.kalman_tdee(df, obs_sd=energy.weight_noise_sd(df["weight_kg"]), missing_intake_extra=600).states
    true_7d = truth["tdee_true"].rolling(7, center=True, min_periods=4).mean()
    error = (states["tdee_smooth"] - true_7d).dropna()
    assert error.abs().mean() < 80
