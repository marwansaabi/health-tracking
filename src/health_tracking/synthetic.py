"""Synthetic raw exports for a fictional person, in the exact formats the parsers read.

The simulation keeps the true values the real data never shows (daily energy expenditure, true
weight, true intake) and plants known effects, so the analysis can be checked against the truth:
does the Kalman filter recover the expenditure, do the regressions find the planted effects?

Nothing here is fitted to real data: every parameter is a plausible value set by hand.

Output, under <dir>:
    raw/mfp/mfp_printable_<from>_<to>.html   monthly food diaries
    raw/weight/weight_log.xlsx               weekly weight sheet
    raw/zepp/<user>_<timestamp>/...          watch export (minute HR and steps, sleep, workouts)
    raw/context/events.csv                   life context
    truth.csv                                daily ground truth (not read by the pipeline)
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Madrid"
MEALS = ["Breakfast", "Lunch", "Dinner", "Snacks"]
MEAL_SHARE = {"Breakfast": 0.25, "Lunch": 0.35, "Dinner": 0.25, "Snacks": 0.15}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass(frozen=True)
class Params:
    start: str = "2025-09-01"
    days: int = 182
    watch_from_day: int = 14  # the watch arrives two weeks in

    # Energy balance
    weight0: float = 76.0
    base_tdee: float = 2240.0  # expenditure without steps or training
    kcal_per_step: float = 0.04
    gym_kcal: float = 300.0
    kcal_per_kg_tissue: float = 7700.0
    kcal_per_kg_body: float = 22.0  # expenditure grows with body weight
    targets: tuple = (("2025-09-01", 2650), ("2025-10-20", 2800), ("2025-12-22", 2950))
    intake_sd: float = 80.0
    cheat_extra: float = 1300.0
    scale_noise_sd: float = 0.22
    water_ar: float = 0.6
    water_after_cheat: float = 0.6

    # Planted effects on the night after a day (sleep_hr in bpm, deep sleep in minutes)
    deep_after_morning_gym: float = -15.0
    hr_after_evening_gym: float = 2.0
    hr_after_cheat: float = 2.5
    hr_sick: float = 9.0
    hr_before_symptoms: float = 4.0
    hr_high_load: float = 3.0
    sleep_hr_base: float = 50.0
    rhr_above_sleep_hr: float = 9.0

    events: tuple = field(default=(
        ("active_job", "2025-09-06", "2025-11-30", "weekends", "Weekend job at a warehouse"),
        ("travel", "2025-11-10", "2025-11-16", "all", "Work trip, no scale, no food logging"),
        ("sick", "2025-12-08", "2025-12-12", "all", "Flu"),
        ("office_job", "2026-01-07", "", "weekdays", "New office job"),
        ("high_load", "2026-01-07", "2026-01-25", "all", "First weeks at the new job"),
    ))
    holidays: tuple = ("2025-12-22", "2026-01-06")  # more cheat meals, not a context kind


# kcal, carbs, fat, protein per 100 g (or ml); optional extras are often missing in real diaries.
FOODS = {
    "oats": ("Rolled oats", "", 389, 66, 7, 17, "g"),
    "milk": ("Semi-skimmed milk", "Store brand", 47, 4.8, 1.6, 3.3, "ml"),
    "banana": ("Banana", "", 89, 23, 0.3, 1.1, "g"),
    "whey": ("Whey protein", "Generic", 400, 8, 6, 80, "g"),
    "yogurt": ("Greek yogurt", "Store brand", 97, 4, 5, 9, "g"),
    "honey": ("Honey", "", 304, 82, 0, 0.3, "g"),
    "bread": ("Wholemeal bread", "Bakery", 247, 41, 3.4, 13, "g"),
    "eggs": ("Eggs", "", 143, 0.7, 9.5, 12.6, "g"),
    "rice": ("White rice, cooked", "", 130, 28, 0.3, 2.7, "g"),
    "pasta": ("Pasta, cooked", "", 158, 31, 0.9, 5.8, "g"),
    "chicken": ("Chicken breast", "Store brand", 165, 0, 3.6, 31, "g"),
    "beef": ("Lean beef mince", "Store brand", 176, 0, 10, 20, "g"),
    "salmon": ("Salmon fillet", "", 208, 0, 13, 20, "g"),
    "lentils": ("Lentils, cooked", "", 116, 20, 0.4, 9, "g"),
    "potato": ("Potatoes", "", 77, 17, 0.1, 2, "g"),
    "olive_oil": ("Olive oil", "", 884, 0, 100, 0, "g"),
    "salad": ("Mixed salad", "", 20, 3, 0.2, 1.2, "g"),
    "tomato_sauce": ("Tomato sauce", "Generic", 50, 8, 1.5, 1.5, "g"),
    "apple": ("Apple", "", 52, 14, 0.2, 0.3, "g"),
    "almonds": ("Almonds", "", 579, 22, 50, 21, "g"),
    "rice_cakes": ("Rice cakes", "Generic", 387, 81, 3, 8, "g"),
    "peanut_butter": ("Peanut butter", "Generic", 588, 20, 50, 25, "g"),
    "chocolate": ("Dark chocolate 70%", "Generic", 546, 46, 31, 7.8, "g"),
    "pizza": ("Pepperoni pizza", "Takeaway", 266, 33, 10, 11, "g"),
}
# Base portions in grams; each meal is scaled to its kcal share of the day.
TEMPLATES = {
    "Breakfast": [{"oats": 80, "milk": 250, "banana": 120, "whey": 30},
                  {"bread": 90, "eggs": 120, "yogurt": 125, "honey": 15}],
    "Lunch": [{"rice": 250, "chicken": 180, "olive_oil": 10, "salad": 100},
              {"pasta": 250, "beef": 150, "tomato_sauce": 100},
              {"lentils": 300, "bread": 60, "eggs": 60, "olive_oil": 10}],
    "Dinner": [{"potato": 300, "salmon": 150, "salad": 100, "olive_oil": 10},
               {"rice": 200, "eggs": 120, "salad": 100, "olive_oil": 10},
               {"bread": 100, "chicken": 150, "salad": 80}],
    "Snacks": [{"yogurt": 250, "almonds": 25}, {"apple": 180, "peanut_butter": 25}, {"rice_cakes": 30, "chocolate": 20}],
}


def _in_period(dates: pd.DatetimeIndex, start: str, end: str, days: str) -> np.ndarray:
    end_ts = pd.Timestamp(end) if end else dates.max()
    mask = (dates >= pd.Timestamp(start)) & (dates <= end_ts)
    if days == "weekdays":
        mask &= dates.day_of_week < 5
    elif days == "weekends":
        mask &= dates.day_of_week >= 5
    return np.asarray(mask)


def simulate_days(p: Params, rng: np.random.Generator) -> pd.DataFrame:
    """Daily ground truth: behaviour, intake, expenditure, weight and sleep."""
    dates = pd.date_range(p.start, periods=p.days, freq="D")
    n = len(dates)
    d = pd.DataFrame(index=dates)
    d.index.name = "date"
    dow = dates.day_of_week
    for kind in ["active_job", "travel", "sick", "office_job", "high_load"]:
        d[kind] = False
    for kind, start, end, days, _ in p.events:
        d[kind] |= _in_period(dates, start, end, days)
    holiday = _in_period(dates, *p.holidays, "all")

    # Steps: the active job and travel add walking; the office job and illness take it away.
    steps = np.where(dow < 5, rng.normal(9000, 1800, n), rng.normal(8000, 2000, n))
    steps = np.where(d["active_job"], rng.normal(15500, 1800, n), steps)
    steps = np.where(d["office_job"], rng.normal(5500, 1200, n), steps)
    steps = np.where(d["travel"], rng.normal(14000, 2500, n), steps)
    steps = np.where(d["sick"], rng.normal(2500, 700, n), steps)
    d["steps_true"] = np.clip(steps, 800, None).round()

    # Gym: Mon, Tue, Thu, Fri and Sat, skipped on job weekends, trips and sick days.
    planned = np.isin(dow, [0, 1, 3, 4, 5]) & (rng.random(n) < 0.88)
    d["gym"] = planned & ~d["active_job"] & ~d["travel"] & ~d["sick"]
    evening = np.where(d["office_job"], rng.random(n) < 0.9, rng.random(n) < 0.3)
    start_h = np.where(evening, rng.uniform(18.5, 20.0, n), rng.uniform(9.0, 11.0, n))
    d["gym_start_h"] = np.where(d["gym"], start_h, np.nan)
    d["gym_minutes"] = np.where(d["gym"], rng.normal(105, 10, n).round(), np.nan)
    d["morning_gym"] = d["gym"] & (d["gym_start_h"] < 18)
    d["evening_gym"] = d["gym"] & (d["gym_start_h"] >= 18)

    # Intake and how it was logged.
    target = pd.Series(np.nan, index=dates)
    for day, kcal in p.targets:
        target[day:] = kcal
    d["kcal_target"] = target.values
    cheat = ((dow == 5) & (rng.random(n) < 0.35)) | (holiday & (rng.random(n) < 0.35))
    cheat &= ~d["sick"].values
    intake = d["kcal_target"] + rng.normal(0, p.intake_sd, n)
    intake = np.where(d["sick"], intake - 500, intake)
    intake = np.where(d["travel"], intake + 300, intake)
    d["cheat"] = cheat
    d["intake_true"] = np.where(cheat, intake + p.cheat_extra, intake).round()
    log = np.full(n, "full", dtype=object)
    log[cheat & (rng.random(n) < 0.6)] = "partial"  # only breakfast and lunch make it into the app
    log[~cheat & (rng.random(n) < 0.05)] = "off_app"  # dinner eaten to target but not logged
    log[rng.random(n) < 0.02] = "none"
    log[d["travel"]] = "none"
    d["logging"] = log

    # Energy balance: expenditure follows steps, training and body weight.
    weight = np.empty(n)
    tdee = np.empty(n)
    weight[0] = p.weight0
    for i in range(n):
        tdee[i] = (p.base_tdee + p.kcal_per_kg_body * (weight[i] - p.weight0) + p.kcal_per_step * d["steps_true"].iat[i]
                   + p.gym_kcal * d["gym"].iat[i] + 100 * d["sick"].iat[i])
        if i + 1 < n:
            weight[i + 1] = weight[i] + (d["intake_true"].iat[i] - tdee[i]) / p.kcal_per_kg_tissue
    d["tdee_true"] = tdee.round()
    d["weight_true"] = weight.round(3)

    # Scale reading: true weight plus water that persists for a few days and jumps after a cheat meal.
    water = np.zeros(n)
    for i in range(1, n):
        water[i] = p.water_ar * water[i - 1] + rng.normal(0, p.scale_noise_sd) + p.water_after_cheat * cheat[i - 1]
    weighed = (rng.random(n) > 0.12) & ~d["travel"].values
    d["weight_scale"] = np.where(weighed, (weight + water).round(1), np.nan)

    # Sleep for the night that ends on the morning of each date.
    flags = ["sick", "high_load", "morning_gym", "evening_gym", "cheat"]
    prev = d[flags].astype(bool).shift(1, fill_value=False)
    weekend_morning = dow >= 5  # Saturday and Sunday: no alarm
    bed = np.where(weekend_morning, rng.normal(24.3, 0.55, n), rng.normal(23.45, 0.45, n))
    bed = np.clip(bed, 22.0, 25.6)  # hours after midnight of the previous day
    wake = np.where(weekend_morning, bed + rng.normal(8.6, 0.5, n), 24 + rng.normal(7.25, 0.15, n))
    wake = np.maximum(wake, bed + 5.5)
    d["bed_h"], d["wake_h"] = bed, wake - 24
    awake = np.clip(rng.normal(14, 6, n), 2, 40).round()
    total = ((wake - bed) * 60 - awake).round()
    deep = 70 + rng.normal(0, 12, n) + p.deep_after_morning_gym * prev["morning_gym"].values.astype(float)
    deep = np.clip(deep, 20, 130).round()
    rem = (0.22 * total + rng.normal(0, 12, n)).round()
    d["sleep_total_true"], d["sleep_awake"], d["sleep_deep"], d["sleep_rem"] = total, awake, deep, rem
    d["sleep_light"] = total - deep - rem

    first_sick = d["sick"] & ~prev["sick"].astype(bool)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.5 * noise[i - 1] + rng.normal(0, 1.2)
    shr = (p.sleep_hr_base + noise
           + p.hr_sick * (d["sick"] | prev["sick"].astype(bool)).values  # nights that end on or after day 1
           + p.hr_before_symptoms * first_sick.shift(-1, fill_value=False).values  # the night before
           + p.hr_high_load * prev["high_load"].values.astype(float)
           + p.hr_after_evening_gym * prev["evening_gym"].values.astype(float)
           + p.hr_after_cheat * prev["cheat"].values.astype(float))
    d["sleep_hr_true"] = shr.round(1)
    d["rhr_true"] = (shr + p.rhr_above_sleep_hr + rng.normal(0, 1.2, n)).round(1)
    return d


def simulate_minutes(d: pd.DataFrame, p: Params, rng: np.random.Generator) -> tuple[pd.DataFrame, list[dict]]:
    """Minute-level HR and steps, plus workouts, for the days the watch was worn."""
    days = d.index[p.watch_from_day:]
    origin = days[0]
    n_min = len(days) * 1440
    hr_level = np.full(n_min, np.nan)
    steps = np.zeros(n_min, dtype=int)
    state = np.zeros(n_min, dtype=np.int8)  # 0 awake, 1 walking, 2 gym, 3 asleep, 4 watch off
    workouts = []

    def idx(day: pd.Timestamp, hour: float) -> int:
        return int(round(((day - origin).days * 24 + hour) * 60))

    for day in days:
        row = d.loc[day]
        i0 = idx(day, 0)
        hr_level[i0:i0 + 1440] = row["rhr_true"] + 5
        # Night that ends this morning (it started yesterday evening).
        a, b = max(idx(day, row["bed_h"] - 24), 0), idx(day, row["wake_h"])
        state[a:b] = 3
        hr_level[a:b] = row["sleep_hr_true"] + 4
        if row["gym"]:
            g0 = idx(day, row["gym_start_h"])
            g1 = g0 + int(row["gym_minutes"])
            state[g0:g1] = 2
            hr_level[g0:g1] = 118
            workouts.append({"type": 52, "start": origin + pd.Timedelta(minutes=g0), "seconds": int(row["gym_minutes"] * 60) + int(rng.integers(0, 59)),
                             "kcal": float(round(rng.normal(620, 50)))})

    # Walking bouts fill each day's steps while awake.
    for day in days:
        row = d.loc[day]
        lo, hi = idx(day, row["wake_h"] + 0.3), idx(day, 22.0)
        remaining = row["steps_true"]
        while remaining > 0:
            length = int(rng.integers(2, 26))
            s = int(rng.integers(lo, hi - length))
            free = state[s:s + length] == 0
            if not free.all():
                continue
            per_min = rng.integers(85, 120, length)
            steps[s:s + length] = per_min
            state[s:s + length] = 1
            hr_level[s:s + length] = rng.normal(98, 6)
            remaining -= per_min.sum()
            if length >= 12 and rng.random() < 0.15:
                workouts.append({"type": 223, "start": origin + pd.Timedelta(minutes=s), "seconds": length * 60,
                                 "kcal": float(4 * length)})

    # The watch comes off to charge every evening, and is forgotten at home now and then.
    for k, day in enumerate(days):
        c0 = idx(day, rng.uniform(19.0, 20.5))
        state[c0:c0 + int(rng.integers(30, 46))] = 4
        if k % 29 == 7:
            state[idx(day, 8.0):idx(day, 16.0)] = 4

    hr = np.round(hr_level + rng.normal(0, 3.2, n_min) * (state != 2) + rng.normal(0, 12, n_min) * (state == 2))
    worn = state != 4
    stamps = origin + pd.to_timedelta(np.arange(n_min), unit="min")
    minutes = pd.DataFrame({"time": stamps, "heartRate": hr, "steps": np.where(worn, steps, 0), "worn": worn})
    return minutes, workouts


def _food_rows(meal_kcal: float, template: dict, rng: np.random.Generator) -> list[dict]:
    base = sum(FOODS[k][2] * g / 100 for k, g in template.items())
    scale = meal_kcal / base
    rows = []
    for key, grams in template.items():
        name, brand, kcal, carbs, fat, protein, unit = FOODS[key]
        amount = max(5, int(round(grams * scale * rng.uniform(0.9, 1.1) / 5) * 5))
        f = amount / 100
        label = f"{brand + ' - ' if brand else ''}{name}, {amount} {unit}"
        sodium = round(rng.uniform(5, 400)) if rng.random() < 0.5 else None
        rows.append({"label": label, "Calories": round(kcal * f), "Carbs": round(carbs * f), "Fat": round(fat * f),
                     "Protein": round(protein * f), "Cholest": None, "Sodium": sodium,
                     "Sugar": None, "Fiber": round(rng.uniform(0, 6)) if rng.random() < 0.4 else None})
    return rows


def diary(d: pd.DataFrame, rng: np.random.Generator) -> dict[pd.Timestamp, dict[str, list[dict]]]:
    """Foods logged per day and meal, following each day's logging pattern."""
    out = {}
    for day, row in d.iterrows():
        if row["logging"] == "none":
            continue
        logged = row["kcal_target"] + (row["intake_true"] - row["kcal_target"]) * (not row["cheat"])
        meals = {}
        for meal in MEALS:
            if row["logging"] == "partial" and meal not in ("Breakfast", "Lunch"):
                continue
            if row["logging"] == "off_app" and meal == "Dinner":
                continue
            options = TEMPLATES[meal]
            template = options[rng.integers(len(options))]
            if row["cheat"] and row["logging"] == "full" and meal == "Dinner":
                template = {"pizza": 450}
            share = MEAL_SHARE[meal] * logged + (p_extra(row) if meal == "Dinner" else 0)
            meals[meal] = _food_rows(share, template, rng)
        out[day] = meals
    return out


def p_extra(row) -> float:
    # A cheat meal that is logged in full shows up as a bigger dinner.
    return row["intake_true"] - row["kcal_target"] if row["cheat"] and row["logging"] == "full" else 0.0


# ---- writers ---------------------------------------------------------------------------------

def _cell(value) -> str:
    return "--" if value is None else f"{value:,}"


def write_mfp(foods: dict, d: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    columns = ["Calories", "Carbs", "Fat", "Protein", "Cholest", "Sodium", "Sugar", "Fiber"]
    for month_start in pd.date_range(d.index.min().replace(day=1), d.index.max(), freq="MS"):
        month_end = min(month_start + pd.offsets.MonthEnd(0), d.index.max())
        parts = ["<html><head><meta charset='utf-8'><title>Food diary</title></head><body>"]
        for day in pd.date_range(max(month_start, d.index.min()), month_end):
            if day not in foods:
                continue
            parts.append(f"<h2>{MONTHS[day.month - 1]} {day.day}, {day.year}</h2>")
            parts.append("<table><thead><tr><th>FOODS</th>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr></thead><tbody>")
            totals = dict.fromkeys(columns, 0)
            for meal, rows in foods[day].items():
                parts.append(f"<tr><td>{meal}</td><td colspan='8'></td></tr>")
                for r in rows:
                    parts.append(f"<tr><td>{r['label']}</td>" + "".join(f"<td>{_cell(r[c])}</td>" for c in columns) + "</tr>")
                    for c in columns:
                        totals[c] += r[c] or 0
            parts.append("<tr><td>TOTALS</td>" + "".join(f"<td>{_cell(totals[c])}</td>" for c in columns) + "</tr></tbody></table>")
            if d.at[day, "gym"]:
                minutes = int(d.at[day, "gym_minutes"])
                parts.append("<table><thead><tr><th>EXERCISES</th><th>Calories</th><th>minutes</th><th>Sets</th><th>Reps</th>"
                             "<th>Weight</th></tr></thead><tbody><tr><td>Cardiovascular</td><td colspan='5'></td></tr>"
                             f"<tr><td>Weight lifting, general</td><td>300</td><td>{minutes}</td><td></td><td></td><td></td></tr>"
                             f"<tr><td>TOTALS</td><td>300</td><td>{minutes}</td><td>0</td><td>0</td><td>0</td></tr></tbody></table>")
        parts.append("</body></html>")
        name = f"mfp_printable_{month_start:%Y-%m-%d}_{month_end:%Y-%m-%d}.html"
        (out / name).write_text("\n".join(parts), encoding="utf-8")


def write_weight(d: pd.DataFrame, p: Params, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    day_names = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    mondays = pd.date_range(d.index.min() - pd.Timedelta(days=d.index.min().day_of_week), d.index.max(), freq="W-MON")
    target_weeks = {pd.Timestamp(day) - pd.Timedelta(days=pd.Timestamp(day).day_of_week): kcal for day, kcal in p.targets}
    travel_weeks = set(d.index[d["travel"]] - pd.to_timedelta(d.index[d["travel"]].day_of_week, unit="D"))
    rows = []
    for k, monday in enumerate(mondays):
        values = [d["weight_scale"].get(monday + pd.Timedelta(days=i), np.nan) for i in range(7)]
        weekly = np.nanmean(values) if not np.all(np.isnan(values)) else np.nan
        note = target_weeks.get(monday, "Travelling, no scale" if monday in travel_weeks else None)
        rows.append({"Semana": f"Semana {k}", "Fecha inicio": monday,
                     **{name: (None if np.isnan(v) else v) for name, v in zip(day_names, values)},
                     "Media semanal": weekly, "Cambio vs semana ant.": None, "Observaciones": note})
    sheet = pd.DataFrame(rows)
    sheet["Cambio vs semana ant."] = sheet["Media semanal"].diff().round(2)
    with pd.ExcelWriter(out / "weight_log.xlsx") as xl:
        sheet.to_excel(xl, sheet_name="Seguimiento peso", index=False)


def _utc(local: pd.Series | pd.DatetimeIndex) -> pd.Series:
    stamps = pd.Series(pd.DatetimeIndex(local).tz_localize(TZ, ambiguous=True).tz_convert("UTC"))
    return stamps.dt.strftime("%Y-%m-%d %H:%M:%S+0000")


def write_zepp(d: pd.DataFrame, minutes: pd.DataFrame, workouts: list[dict], p: Params, out: Path) -> None:
    end_ms = int(pd.Timestamp(d.index.max()).tz_localize(TZ).timestamp() * 1000)
    root = out / f"1000000001_{end_ms}"
    for folder in ["HEARTRATE_AUTO", "ACTIVITY_MINUTE", "ACTIVITY", "SLEEP", "SPORT"]:
        (root / folder).mkdir(parents=True, exist_ok=True)

    def write(folder: str, df: pd.DataFrame) -> None:
        df.to_csv(root / folder / f"{folder}_{end_ms}.csv", index=False, encoding="utf-8-sig", na_rep="null")

    worn = minutes[minutes["worn"]]
    stamp = pd.DataFrame({"date": worn["time"].dt.strftime("%Y-%m-%d"), "time": worn["time"].dt.strftime("%H:%M")})
    write("HEARTRATE_AUTO", stamp.assign(heartRate=worn["heartRate"].astype(int).values))
    walking = worn["steps"] > 0
    write("ACTIVITY_MINUTE", stamp[walking.values].assign(steps=worn.loc[walking, "steps"].values))

    daily_steps = minutes.groupby(minutes["time"].dt.normalize())["steps"].sum()
    gym_kcal = d["gym"].astype(float) * 620
    write("ACTIVITY", pd.DataFrame({
        "date": daily_steps.index.strftime("%Y-%m-%d"), "steps": daily_steps.values,
        "distance": (daily_steps.values * 0.72).round().astype(int), "runDistance": 0,
        "calories": (daily_steps.values * 0.04 + gym_kcal.reindex(daily_steps.index).values).round().astype(int),
    }))

    watch = d.iloc[p.watch_from_day:]
    nights = watch.iloc[1:]  # the first night with the watch on ends on its second day
    bed = nights.index - pd.Timedelta(days=1) + pd.to_timedelta(nights["bed_h"], unit="h")
    wake = nights.index + pd.to_timedelta(nights["wake_h"], unit="h")
    sleep = pd.DataFrame({
        "date": nights.index.strftime("%Y-%m-%d"), "deepSleepTime": nights["sleep_deep"].astype(int).values,
        "shallowSleepTime": nights["sleep_light"].astype(int).values, "wakeTime": nights["sleep_awake"].astype(int).values,
        "start": _utc(bed.dt.round("min")).values, "stop": _utc(wake.dt.round("min")).values,
        "REMTime": nights["sleep_rem"].astype(int).values, "naps": None,
    })
    # Like a real export, the first day has an empty night.
    first = pd.DataFrame([{"date": f"{watch.index[0]:%Y-%m-%d}", "deepSleepTime": 0, "shallowSleepTime": 0, "wakeTime": 0,
                           "start": _utc([watch.index[0] - pd.Timedelta(hours=2)]).iat[0],
                           "stop": _utc([watch.index[0] - pd.Timedelta(hours=2)]).iat[0], "REMTime": 0, "naps": None}])
    write("SLEEP", pd.concat([first, sleep], ignore_index=True))

    sp = pd.DataFrame(workouts).sort_values("start", ascending=False)
    write("SPORT", pd.DataFrame({
        "type": sp["type"].values, "startTime": _utc(sp["start"]).values, "sportTime(s)": sp["seconds"].values,
        "maxPace(/meter)": 0.0, "minPace(/meter)": 0.0, "distance(m)": 0.0, "avgPace(/meter)": 0.0,
        "calories(kcal)": sp["kcal"].values,
    }))


def write_context(p: Params, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(p.events, columns=["kind", "start_date", "end_date", "days", "note"]).to_csv(out / "events.csv", index=False)


def generate(out_dir: Path, seed: int = 7, params: Params | None = None) -> pd.DataFrame:
    """Write every raw export plus truth.csv into out_dir; returns the daily truth."""
    p = params or Params()
    rng = np.random.default_rng(seed)
    days = simulate_days(p, rng)
    minutes, workouts = simulate_minutes(days, p, rng)
    foods = diary(days, rng)

    raw = Path(out_dir) / "raw"
    write_mfp(foods, days, raw / "mfp")
    write_weight(days, p, raw / "weight")
    write_zepp(days, minutes, workouts, p, raw / "zepp")
    write_context(p, raw / "context")
    days.to_csv(Path(out_dir) / "truth.csv")
    return days


def load_truth(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "truth.csv", index_col="date", parse_dates=["date"])
