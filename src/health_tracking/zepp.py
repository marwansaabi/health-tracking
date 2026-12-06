"""Daily steps, sleep, resting heart rate and workouts from the Zepp export.

Input:  <data>/raw/zepp/<export>/ (unzipped Zepp export; the most recent folder is used)
Tables: zepp_daily, zepp_workouts

Time handling, checked against the data:
- HEARTRATE_AUTO and ACTIVITY_* use local wall-clock time (Europe/Madrid).
- SLEEP start/stop and SPORT startTime are UTC and are converted to local time.
- SLEEP_MINUTE is not used: its stages are shifted one day ahead.
"""

from pathlib import Path

import pandas as pd

from health_tracking import paths

TZ = "Europe/Madrid"

GYM_TYPE = 52  # strength training, started by hand on the watch
AUTO_TYPE = 223  # short bouts of activity the watch detects on its own

# Both HR metrics use the 5th percentile: low enough to skip arousals, high enough to ignore artefacts.
HR_QUANTILE = 0.05
SLEEP_HR_MIN_MINUTES = 180
# Resting HR as the Zepp app reports it matches HR while awake and still, not while asleep.
STILL_MINUTES = 10  # no steps in the previous 10 minutes
AWAKE_MARGIN = pd.Timedelta(minutes=30)  # skip the drowsy edges right after waking and before sleeping
RHR_MIN_MINUTES = 60


def read(export: Path, folder: str) -> pd.DataFrame:
    csv = next((export / folder).glob("*.csv"))
    return pd.read_csv(csv, encoding="utf-8-sig", na_values=["null"], escapechar="\\")


def local_minutes(df: pd.DataFrame) -> pd.DataFrame:
    # On the autumn DST change Zepp writes the repeated hour as 24:xx; those 60 rows are dropped.
    df = df[~df["time"].str.startswith("24")]
    return df.set_index(pd.to_datetime(df["date"] + " " + df["time"])).sort_index()


def to_local(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.tz_convert(TZ).dt.tz_localize(None)


def activity(export: Path, hr: pd.DataFrame) -> pd.DataFrame:
    act = read(export, "ACTIVITY")
    act["date"] = pd.to_datetime(act["date"])
    act = act.set_index("date")[["steps", "distance", "calories"]]
    act.columns = ["steps", "distance_m", "zepp_kcal"]
    # Minutes with a heart-rate reading = minutes the watch was worn; low values mean partial steps.
    act["hr_minutes"] = hr.groupby(hr.index.normalize()).size()
    return act


def sleep(export: Path, hr: pd.DataFrame) -> pd.DataFrame:
    sl = read(export, "SLEEP")
    sl["sleep_start"] = to_local(sl["start"])
    sl["sleep_end"] = to_local(sl["stop"])
    stages = {"deepSleepTime": "sleep_deep_min", "shallowSleepTime": "sleep_light_min", "REMTime": "sleep_rem_min"}
    sl = sl.rename(columns={**stages, "wakeTime": "sleep_awake_min"})
    sl["sleep_total_min"] = sl[list(stages.values())].sum(axis=1)

    # A night belongs to the day you wake up on (Zepp's own convention).
    sl["date"] = sl["sleep_end"].dt.normalize()
    # Nights with 0 minutes are nights without data (first night, DST weekend, watch off), not 0 h of sleep.
    sl = sl[sl["sleep_total_min"] > 0].copy()

    sleep_hr = []
    for start, end in zip(sl["sleep_start"], sl["sleep_end"]):
        values = hr.loc[start:end, "heartRate"]
        sleep_hr.append(values.quantile(HR_QUANTILE) if len(values) >= SLEEP_HR_MIN_MINUTES else None)
    sl["sleep_hr_bpm"] = sleep_hr

    cols = ["sleep_start", "sleep_end", "sleep_total_min", *stages.values(), "sleep_awake_min", "sleep_hr_bpm"]
    sl = sl.set_index("date")[cols]
    if sl.index.duplicated().any():
        raise ValueError("More than one main sleep assigned to the same day")
    return sl


def resting_hr(hr: pd.DataFrame, steps: pd.Series, sl: pd.DataFrame) -> pd.Series:
    """Daytime resting HR: low percentile of HR while awake and not walking, per wake-up day."""
    hr = hr["heartRate"]
    steps = steps.reindex(hr.index, fill_value=0)
    still = steps.rolling(STILL_MINUTES, min_periods=1).sum() == 0
    calm = hr[still]

    wake = sl["sleep_end"]
    next_sleep = sl["sleep_start"].shift(-1).fillna(hr.index.max() + AWAKE_MARGIN)
    rhr = {}
    for day, start, end in zip(sl.index, wake, next_sleep):
        values = calm[start + AWAKE_MARGIN:end - AWAKE_MARGIN]
        # A missing night leaves a window spanning 2+ days; skip it rather than blend days.
        if len(values) >= RHR_MIN_MINUTES and end - start < pd.Timedelta(hours=24):
            rhr[day] = values.quantile(HR_QUANTILE)
    return pd.Series(rhr, name="rhr_bpm", dtype=float)


def workouts(export: Path) -> pd.DataFrame:
    sp = read(export, "SPORT")
    sp["start"] = to_local(sp["startTime"])
    sp["minutes"] = sp["sportTime(s)"] / 60
    sp = sp.rename(columns={"calories(kcal)": "kcal"})
    sp["date"] = sp["start"].dt.normalize()
    sp["kind"] = sp["type"].map({GYM_TYPE: "gym", AUTO_TYPE: "auto_detected"}).fillna("type_" + sp["type"].astype(str))
    return sp[["date", "start", "type", "kind", "minutes", "kcal"]].sort_values("start")


def daily_workouts(sp: pd.DataFrame) -> pd.DataFrame:
    gym = sp[sp["kind"] == "gym"].groupby("date").agg(gym_minutes=("minutes", "sum"), gym_kcal=("kcal", "sum"))
    auto = sp[sp["kind"] == "auto_detected"].groupby("date").agg(
        auto_sessions=("minutes", "size"), auto_minutes=("minutes", "sum")
    )
    return gym.join(auto, how="outer")


def export_dir() -> Path:
    # Exports are named <user>_<timestamp>; the highest timestamp is the latest export.
    root = paths.raw_dir() / "zepp"
    exports = sorted((p for p in root.glob("*") if p.is_dir()), key=lambda p: p.name.split("_")[-1])
    if not exports:
        raise FileNotFoundError(f"No Zepp export folder in {root}")
    return exports[-1]


def raw_files() -> list[Path]:
    return sorted(export_dir().rglob("*.csv"))


def build(export: Path | None = None) -> dict[str, pd.DataFrame]:
    export = export_dir() if export is None else export
    hr = local_minutes(read(export, "HEARTRATE_AUTO"))
    steps = local_minutes(read(export, "ACTIVITY_MINUTE"))["steps"]

    act = activity(export, hr)
    sl = sleep(export, hr)
    sp = workouts(export)

    daily = act.join(sl, how="outer").join(resting_hr(hr, steps, sl)).join(daily_workouts(sp), how="left")
    daily = daily.asfreq("D")
    covered = daily["steps"].notna()  # days the export covers at all
    daily["trained"] = daily["gym_minutes"].notna().where(covered).astype("boolean")
    daily["auto_sessions"] = daily["auto_sessions"].fillna(0).where(covered)
    daily.index.name = "date"
    return {"zepp_daily": daily.reset_index(), "zepp_workouts": sp.reset_index(drop=True)}
