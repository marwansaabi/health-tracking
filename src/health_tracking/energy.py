"""Estimate daily energy expenditure (TDEE) from logged intake and body weight.

Two estimators:
- rolling_tdee: mean intake minus the weight trend (OLS slope) over a moving window.
- kalman_tdee: state-space model whose hidden states are true weight and TDEE, filtered
  forward and then smoothed (Rauch-Tung-Striebel) with the whole series.

The estimate is in "logged kcal": any systematic under-logging is absorbed into TDEE,
which is what matters when the target is also set in logged kcal.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

KCAL_PER_KG_FAT = 7700
# Rough energy density of a gain that is half fat, half lean tissue (lean ~1800 kcal/kg with its water).
KCAL_PER_KG_MIXED = 4750


def load_window(daily: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Rows of the daily table in [start, end]; intake is the best estimate (empty if unknown)."""
    daily = daily.assign(date=pd.to_datetime(daily["date"])).set_index("date").sort_index().loc[start:end]
    cols = ["kcal", "kcal_flag", "intake_kcal", "intake_source", "weight_kg", "weight_7d_mean", "kcal_target"]
    return daily[cols].rename(columns={"intake_kcal": "intake"})


def weight_noise_sd(weight: pd.Series) -> float:
    """Day-to-day scatter of the scale around a centred 7-day median (water, food in transit)."""
    trend = weight.rolling(7, center=True, min_periods=4).median()
    return float((weight - trend).std())


def rolling_tdee(df: pd.DataFrame, window: int = 28, kcal_per_kg: float = KCAL_PER_KG_FAT,
                 min_days: int = 20) -> pd.Series:
    """TDEE at the end of each window = mean intake - (weight slope in kg/day * kcal per kg)."""
    out = {}
    for end in range(window, len(df) + 1):
        chunk = df.iloc[end - window:end]
        w = chunk["weight_kg"].dropna()
        intake = chunk["intake"].dropna()
        if len(w) < min_days or len(intake) < min_days:
            continue
        days = (w.index - w.index[0]).days.to_numpy()
        slope = np.polyfit(days, w.to_numpy(), 1)[0]
        out[chunk.index[-1]] = intake.mean() - slope * kcal_per_kg
    return pd.Series(out, name="tdee_rolling", dtype=float)


@dataclass
class KalmanResult:
    states: pd.DataFrame  # weight_hat, tdee_hat and their standard deviations
    loglik: float


def kalman_tdee(df: pd.DataFrame, obs_sd: float, tdee_step_sd: float = 15.0,
                weight_step_sd: float = 0.02, missing_intake_sd: float = 500.0,
                logged_intake_sd: float = 150.0, kcal_per_kg: float = KCAL_PER_KG_FAT,
                tdee_prior: tuple[float, float] = (2700.0, 600.0),
                missing_intake_extra: float = 0.0) -> KalmanResult:
    """Filter + RTS smoother for x = [true weight, TDEE].

    x[t+1] = F x[t] + B intake[t] + noise,   F = [[1, -1/k], [0, 1]],  B = [1/k, 0]
    y[t]   = true weight[t] + scale noise (obs_sd)

    Days without a reliable intake use the median of logged days and a much larger
    variance, so they barely move the TDEE estimate. Unlogged days are rarely ordinary days
    (cheat meals, trips), so `missing_intake_extra` adds kcal on top of that median.
    """
    n = len(df)
    k = kcal_per_kg
    F = np.array([[1.0, -1.0 / k], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    R = obs_sd ** 2

    intake = df["intake"].to_numpy(dtype=float)
    fallback = np.nanmedian(intake) + missing_intake_extra
    intake_sd = np.where(np.isnan(intake), missing_intake_sd, logged_intake_sd)
    intake = np.where(np.isnan(intake), fallback, intake)
    y = df["weight_kg"].to_numpy(dtype=float)

    first_w = df["weight_kg"].dropna().iloc[:7].mean()
    x = np.array([first_w, tdee_prior[0]])
    P = np.diag([0.5 ** 2, tdee_prior[1] ** 2])

    xf, Pf, xp_all, Pp_all = np.zeros((n, 2)), np.zeros((n, 2, 2)), np.zeros((n, 2)), np.zeros((n, 2, 2))
    loglik = 0.0
    for t in range(n):
        if t > 0:
            Q = np.diag([weight_step_sd ** 2 + (intake_sd[t - 1] / k) ** 2, tdee_step_sd ** 2])
            x = F @ x + np.array([intake[t - 1] / k, 0.0])
            P = F @ P @ F.T + Q
        xp_all[t], Pp_all[t] = x, P
        if not np.isnan(y[t]):
            S = (H @ P @ H.T).item() + R
            innovation = y[t] - x[0]
            K = (P @ H.T / S).ravel()
            x = x + K * innovation
            P = (np.eye(2) - np.outer(K, H)) @ P
            loglik += -0.5 * (np.log(2 * np.pi * S) + innovation ** 2 / S)
        xf[t], Pf[t] = x, P

    # Rauch-Tung-Striebel smoother: revisit each day with what came after it.
    xs, Ps = xf.copy(), Pf.copy()
    for t in range(n - 2, -1, -1):
        C = Pf[t] @ F.T @ np.linalg.inv(Pp_all[t + 1])
        xs[t] = xf[t] + C @ (xs[t + 1] - xp_all[t + 1])
        Ps[t] = Pf[t] + C @ (Ps[t + 1] - Pp_all[t + 1]) @ C.T

    states = pd.DataFrame(
        {
            "weight_filt": xf[:, 0],
            "tdee_filt": xf[:, 1],
            "tdee_filt_sd": np.sqrt(Pf[:, 1, 1]),
            "weight_smooth": xs[:, 0],
            "weight_smooth_sd": np.sqrt(Ps[:, 0, 0]),
            "tdee_smooth": xs[:, 1],
            "tdee_smooth_sd": np.sqrt(Ps[:, 1, 1]),
        },
        index=df.index,
    )
    return KalmanResult(states=states, loglik=loglik)


def tune_tdee_step(df: pd.DataFrame, obs_sd: float, grid=(2, 5, 10, 15, 25, 40, 60), **kwargs) -> pd.Series:
    """Log-likelihood of the weight series for each TDEE random-walk step (kcal/day)."""
    return pd.Series({q: kalman_tdee(df, obs_sd, tdee_step_sd=q, **kwargs).loglik for q in grid}, name="loglik")


def project_weight(weight_now: float, tdee: float, tdee_sd: float, intake: float, days: int,
                   kcal_per_kg: float = KCAL_PER_KG_FAT) -> tuple[float, float]:
    """Expected weight after `days` at a fixed intake, with a 1-sd band from TDEE uncertainty."""
    change = (intake - tdee) * days / kcal_per_kg
    band = tdee_sd * days / kcal_per_kg
    return weight_now + change, band
