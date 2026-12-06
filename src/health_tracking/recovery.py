"""Helpers to relate what happens during a day to the night and morning that follow.

In the daily table a night belongs to the day you wake up on, so the night after day D sits on
row D+1. `night_after` lines them up so each row reads "day D -> following night".
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

NIGHT_COLUMNS = ["sleep_hr_bpm", "sleep_total_min", "sleep_deep_min", "sleep_start", "rhr_bpm"]


def night_after(daily: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """One row per day D with D's behaviour and the following night's outcomes (prefixed next_)."""
    d = daily.assign(date=pd.to_datetime(daily["date"])).set_index("date").sort_index()
    nxt = d[NIGHT_COLUMNS].shift(-1, freq="D").add_prefix("next_")
    x = d.join(nxt).loc[start:end].copy()

    # Bedtime as hours after midnight starting day D: 23.5 = 23:30, 24.5 = 00:30 on D+1.
    x["bed_hour"] = (pd.to_datetime(x["next_sleep_start"]) - x.index).dt.total_seconds() / 3600
    x["unknown_intake"] = x["intake_kcal"].isna().astype(float)
    # Friday and Saturday nights: no alarm the next morning. Sunday night is a workday night.
    x["weekend_night"] = x.index.day_of_week.isin([4, 5]).astype(float)
    x["trained"] = x["trained"].astype(float)
    x["steps_k"] = x["steps"] / 1000
    x["intake_100"] = x["intake_kcal"] / 100
    x["carbs_pct"] = 100 * 4 * x["carbs_g"] / x["kcal"]
    x["day_index"] = np.arange(len(x), dtype=float)
    return x


def detrend(series: pd.Series, window: int = 15) -> pd.Series:
    """Deviation from a centred rolling median: what is unusual for that time of the season."""
    return series - series.rolling(window, center=True, min_periods=window // 2).median()


def fit_effects(df: pd.DataFrame, outcome: str, predictors: list[str], maxlags: int = 3) -> pd.DataFrame:
    """OLS with Newey-West (HAC) errors, since consecutive days are not independent.

    Returns one row per predictor with the coefficient and its 95 % confidence interval.
    """
    data = df[[outcome, *predictors]].dropna()
    model = smf.ols(f"{outcome} ~ {' + '.join(predictors)}", data=data).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )
    ci = model.conf_int()
    out = pd.DataFrame({
        "effect": model.params,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "p_value": model.pvalues,
    }).drop(index="Intercept")
    out.attrs.update(n=int(model.nobs), r2=model.rsquared)
    return out


def change_point(series: pd.Series, min_segment: int = 14) -> dict:
    """Single split of a series into two flat segments that best fits it (least squares)."""
    s = series.dropna()
    best = None
    for i in range(min_segment, len(s) - min_segment + 1):
        before, after = s.iloc[:i], s.iloc[i:]
        sse = ((before - before.mean()) ** 2).sum() + ((after - after.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, i)
    i = best[1]
    no_split = ((s - s.mean()) ** 2).sum()
    return {
        "date": s.index[i],
        "mean_before": s.iloc[:i].mean(),
        "mean_after": s.iloc[i:].mean(),
        "variance_explained": 1 - best[0] / no_split,
    }
