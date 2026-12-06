"""Parse saved MyFitnessPal printable-diary pages into food-level and daily tables.

Input:  <data>/raw/mfp/mfp_printable_<from>_<to>.html (rendered page saved from the browser)
Tables: mfp_foods     one row per logged food
        mfp_daily     one row per calendar day (unlogged days stay empty)
        mfp_exercise  one row per logged exercise
"""

import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from health_tracking import paths

DATE_RE = re.compile(r"^[A-Z][a-z]{2} \d{1,2}, \d{4}$")
NUTRIENT_COLUMNS = {
    "Calories": "kcal",
    "Carbs": "carbs_g",
    "Fat": "fat_g",
    "Protein": "protein_g",
    "Cholest": "cholesterol_mg",
    "Sodium": "sodium_mg",
    "Sugar": "sugar_g",
    "Fiber": "fiber_g",
}
EXERCISE_COLUMNS = {"Calories": "kcal", "minutes": "minutes", "Sets": "sets", "Reps": "reps", "Weight": "weight"}
GRAM_UNITS = {"g", "gr", "grs", "gram", "grams", "gram(s)", "gramm", "gramo", "gramos"}
ML_UNITS = {"ml", "mililitros", "milliliter", "milliliters"}
SERVING_RE = re.compile(r"^(?P<amount>\d+(?:[.,]\d+)?)\s*(?P<unit>.*)$")


def to_number(text: str) -> float | None:
    # "--" means MFP has no value for that nutrient, which is not the same as 0.
    text = text.strip()
    if text in {"", "--"}:
        return None
    return float(re.sub(r"[^\d.\-]", "", text.replace(",", "")))


def split_food(label: str) -> dict:
    """'Brand - Food, 19 gramos' -> brand, food, serving amount and unit."""
    name, _, serving = label.rpartition(", ")
    if not name:
        name, serving = label, ""
    brand, sep, food = name.partition(" - ")
    if not sep:
        brand, food = "", name
    match = SERVING_RE.match(serving)
    amount = float(match["amount"].replace(",", ".")) if match else None
    unit = match["unit"].strip() if match else serving
    unit_key = unit.lower()
    return {
        "brand": brand.strip(),
        "food": food.strip(),
        "serving": serving,
        "amount": amount,
        "unit": unit,
        "quantity_g": amount if unit_key in GRAM_UNITS else None,
        "quantity_ml": amount if unit_key in ML_UNITS else None,
    }


def table_date(table) -> str | None:
    heading = table.find_previous(string=lambda s: s and DATE_RE.match(s.strip()))
    return datetime.strptime(heading.strip(), "%b %d, %Y").date().isoformat() if heading else None


def cells(row) -> list[str]:
    return [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]


def parse_file(path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "lxml")
    foods, totals, exercises = [], [], []
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        header = cells(rows[0])
        date = table_date(table)
        kind = header[0]
        if kind not in {"FOODS", "EXERCISES"}:
            continue
        mapping = NUTRIENT_COLUMNS if kind == "FOODS" else EXERCISE_COLUMNS
        names = [mapping.get(h, h) for h in header[1:]]
        section, position = None, 0
        for row in rows[1:]:
            values = cells(row)
            if len(values) <= 2:  # section row: Breakfast / Lunch / ... or Cardiovascular / Strength
                section = values[0]
                continue
            numbers = dict(zip(names, map(to_number, values[1:])))
            if values[0] == "TOTALS":
                if kind == "FOODS":
                    totals.append({"date": date, **numbers})
                continue
            position += 1
            base = {"date": date, "source_file": path.name, "position": position, "label": values[0]}
            if kind == "FOODS":
                foods.append({**base, "meal": section, **split_food(values[0]), **numbers})
            else:
                exercises.append({**base, "category": section, **numbers})
    return foods, totals, exercises


def flag_kcal(kcal: pd.Series, window: int = 29, low: float = 0.7, high: float = 1.6) -> pd.Series:
    """Mark logged days far from the local norm: 'low' usually means a half-logged day."""
    # Centred median over neighbouring logged days, robust to the outliers we want to catch.
    reference = kcal.rolling(window, center=True, min_periods=5).median()
    reference = reference.fillna(kcal.median())
    flag = pd.Series(pd.NA, index=kcal.index, dtype="string")
    flag[kcal.notna()] = "ok"
    flag[kcal < low * reference] = "low"
    flag[kcal > high * reference] = "high"
    return flag


def build_daily(foods: pd.DataFrame, totals: pd.DataFrame) -> pd.DataFrame:
    nutrients = list(NUTRIENT_COLUMNS.values())
    # min_count=1 keeps a nutrient empty when no food on that day reports it.
    summed = foods.groupby("date")[nutrients].sum(min_count=1)
    summed["n_foods"] = foods.groupby("date").size()
    summed["n_meals"] = foods.groupby("date")["meal"].nunique()
    summed["meals_logged"] = foods.groupby("date")["meal"].agg(lambda m: ",".join(dict.fromkeys(m)))
    summed["kcal_mfp_total"] = totals.set_index("date")["kcal"]

    summed.index = pd.to_datetime(summed.index)
    # Full calendar: days with nothing logged are NaN, never 0.
    calendar = pd.date_range(summed.index.min(), summed.index.max(), freq="D", name="date")
    daily = summed.reindex(calendar)
    daily["logged"] = daily["n_foods"].notna()
    daily["kcal_flag"] = flag_kcal(daily["kcal"])
    daily[["n_foods", "n_meals"]] = daily[["n_foods", "n_meals"]].astype("Int64")
    return daily.reset_index()


def raw_files() -> list[Path]:
    return sorted((paths.raw_dir() / "mfp").glob("mfp_printable_*.html"))


def build(files: list[Path] | None = None) -> dict[str, pd.DataFrame]:
    files = raw_files() if files is None else files
    if not files:
        raise FileNotFoundError(f"No diary files in {paths.raw_dir() / 'mfp'}")
    all_foods, all_totals, all_ex = [], [], []
    for path in files:
        f, t, e = parse_file(path)
        all_foods += f
        all_totals += t
        all_ex += e

    foods = pd.DataFrame(all_foods)
    totals = pd.DataFrame(all_totals)
    exercises = pd.DataFrame(all_ex)

    # Overlapping downloads would duplicate whole days: keep the most recent file for each date.
    latest = foods.groupby("date")["source_file"].max()
    foods = foods[foods["source_file"] == foods["date"].map(latest)]
    totals = totals.drop_duplicates("date", keep="last")
    if not exercises.empty:
        exercises = exercises[exercises["source_file"] == exercises["date"].map(latest).fillna(exercises["source_file"])]

    daily = build_daily(foods, totals)
    foods = foods.assign(date=pd.to_datetime(foods["date"]))
    exercises = exercises.assign(date=pd.to_datetime(exercises["date"]))
    return {"mfp_foods": foods, "mfp_daily": daily, "mfp_exercise": exercises}
