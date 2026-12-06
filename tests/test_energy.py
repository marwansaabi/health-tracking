"""The TDEE model must recover a known expenditure from noisy simulated data."""

import numpy as np
import pandas as pd

from health_tracking import energy

SCALE_NOISE_KG = 0.35


def simulate(n: int = 100, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01", periods=n)
    tdee = np.linspace(2600, 2900, n)
    intake = 2800 + rng.normal(0, 250, n)
    weight = 70 + np.concatenate([[0], np.cumsum((intake - tdee)[:-1] / energy.KCAL_PER_KG_FAT)])
    df = pd.DataFrame({"intake": intake, "weight_kg": weight + rng.normal(0, SCALE_NOISE_KG, n)}, index=index)
    # Unlogged days and days without weighing, as in the real data.
    df.loc[df.sample(frac=0.2, random_state=1).index, "intake"] = np.nan
    df.loc[df.sample(frac=0.05, random_state=2).index, "weight_kg"] = np.nan
    return df, tdee


def test_kalman_recovers_tdee():
    df, tdee = simulate()
    states = energy.kalman_tdee(df, SCALE_NOISE_KG, tdee_step_sd=15).states
    error = (states["tdee_smooth"] - tdee).iloc[20:]  # skip the burn-in from the vague prior
    assert error.abs().mean() < 50
    # Uncertainty should be honest: the truth sits inside ±2 sd on nearly every day.
    assert (error.abs() < 2 * states["tdee_smooth_sd"].iloc[20:]).mean() > 0.9


def test_kalman_beats_rolling_window():
    df, tdee = simulate()
    truth = pd.Series(tdee, index=df.index)
    kalman = energy.kalman_tdee(df, SCALE_NOISE_KG, tdee_step_sd=15).states["tdee_smooth"]
    rolling = energy.rolling_tdee(df)
    common = rolling.index
    assert (kalman[common] - truth[common]).abs().mean() < (rolling - truth[common]).abs().mean()
