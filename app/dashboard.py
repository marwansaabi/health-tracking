"""Streamlit dashboard over the daily table: energy balance, recovery, food and data quality.

Runs on the real database when data/health.duckdb exists (local use) and on the synthetic person
otherwise (the public deployment). Run with: uv run streamlit run app/dashboard.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from health_tracking import db, demo, energy, paths, recovery, synthetic

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
TEXT, TEXT_2, GRID = "#1d1c1a", "#6b6862", "#e4e0d6"
REAL_DB = paths.ROOT / "data" / "health.duckdb"
DEMO_DB = paths.DEMO_DIR / "health.duckdb"
FONT = "IBM Plex Sans"

st.set_page_config(page_title="Health tracking", layout="wide")


def chart_theme():
    return alt.theme.ThemeConfig(config={
        "background": "transparent",
        "font": FONT,
        "view": {"stroke": None},
        "axis": {"labelColor": TEXT_2, "titleColor": TEXT_2, "gridColor": GRID, "domainColor": GRID,
                 "tickColor": GRID, "labelFontSize": 12, "titleFontSize": 12, "titleFontWeight": 500},
        "legend": {"labelColor": TEXT, "titleColor": TEXT_2, "labelFontSize": 12, "orient": "top", "labelLimit": 320,
                   "title": None, "symbolStrokeWidth": 2},
        "title": {"color": TEXT, "fontSize": 14, "anchor": "start", "fontWeight": 600},
    })


alt.theme.register("health", enable=True)(chart_theme)


# ---- data ------------------------------------------------------------------------------------

@st.cache_resource
def ensure_demo() -> None:
    demo.ensure()


@st.cache_data
def load(db_file: str, _mtime: float) -> dict[str, pd.DataFrame]:
    path = Path(db_file)
    daily = db.read("daily", path=path)
    daily["date"] = pd.to_datetime(daily["date"])
    return {
        "daily": daily,
        "weekly": db.read("weekly", path=path),
        "top_foods": db.read("SELECT * FROM top_foods LIMIT 25", path=path),
        "events": db.read("events", path=path),
        "sources": db.read("SELECT source, count(*) AS raw_files, max(processed_at) AS processed FROM _sources GROUP BY 1", path=path),
        "gym": db.read("SELECT date, min(start) AS start FROM zepp_workouts WHERE kind = 'gym' GROUP BY date", path=path),
    }


@st.cache_data
def fit_energy(daily: pd.DataFrame, start, end, extra: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = energy.load_window(daily, str(start), str(end))
    states = energy.kalman_tdee(df, obs_sd=energy.weight_noise_sd(df["weight_kg"]), missing_intake_extra=extra).states
    return df, states


def runs(flag: pd.Series, label: str) -> pd.DataFrame:
    """Contiguous True stretches of a daily flag, as start/end rows for shaded bands."""
    on = flag.astype(bool)
    starts = flag.index[on & ~on.shift(1, fill_value=False)]
    ends = flag.index[on & ~on.shift(-1, fill_value=False)]
    return pd.DataFrame({"start": starts - pd.Timedelta(hours=12), "end": ends + pd.Timedelta(hours=12), "period": label})


def default_start(daily: pd.DataFrame):
    """First day of the first 4 weeks with intake known on most days and regular weigh-ins."""
    d = daily.set_index("date")
    good = (d["intake_kcal"].notna().rolling(28).mean() >= 0.8) & (d["weight_kg"].notna().rolling(28).mean() >= 0.5)
    return (good.idxmax() - pd.Timedelta(days=27)).date() if good.any() else d.index.min().date()


# ---- charts ----------------------------------------------------------------------------------

def time_chart(wide: pd.DataFrame, series: dict, y_title: str, band=None, points=None, bands=None,
               height: int = 300, fmt: str = ",.0f") -> alt.LayerChart:
    """Lines over time with a hover crosshair. series: column -> (label, color, dashed)."""
    wide = wide.reset_index().rename(columns={wide.index.name or "index": "date"})
    long = wide.melt("date", list(series), var_name="key", value_name="value").dropna()
    long["series"] = long["key"].map({k: v[0] for k, v in series.items()})
    labels = [v[0] for v in series.values()]
    colors = [v[1] for v in series.values()]
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0))
    layers = []
    if bands is not None and len(bands):
        layers.append(alt.Chart(bands).mark_rect(color=GREY, opacity=0.16).encode(
            x="start:T", x2="end:T", tooltip=[alt.Tooltip("period:N", title="Period")]))
    if band is not None:
        lo, hi, color = band
        layers.append(alt.Chart(wide).mark_area(color=color, opacity=0.14).encode(x=x, y=f"{lo}:Q", y2=f"{hi}:Q"))
    if points is not None:
        col, label = points
        layers.append(alt.Chart(wide.dropna(subset=[col])).mark_circle(size=26, color=GREY, opacity=0.7).encode(
            x=x, y=alt.Y(f"{col}:Q", scale=alt.Scale(zero=False)), tooltip=[alt.Tooltip("date:T", format="%d %b %Y"),
                                                                             alt.Tooltip(f"{col}:Q", title=label, format=fmt)]))
    dash = alt.condition(alt.FieldOneOfPredicate("series", [v[0] for v in series.values() if v[2]]),
                         alt.value([5, 4]), alt.value([1, 0]))
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=x, y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=False, padding=10)),
        color=alt.Color("series:N", scale=alt.Scale(domain=labels, range=colors), legend=alt.Legend(orient="top")),
        strokeDash=dash)
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["date"], empty=False)
    hover = alt.Chart(wide).mark_rule(color=TEXT_2, strokeWidth=1).encode(
        x=x, opacity=alt.condition(nearest, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", format="%a %d %b %Y", title="Date")]
        + [alt.Tooltip(f"{c}:Q", title=v[0], format=fmt) for c, v in series.items()],
    ).add_params(nearest)
    return alt.layer(*layers, lines, hover).properties(height=height)


def forest(effects: pd.DataFrame, unit: str) -> alt.LayerChart:
    e = effects.reset_index(names="predictor")
    base = alt.Chart(e).encode(y=alt.Y("predictor:N", title=None, sort=None, axis=alt.Axis(labelLimit=220)))
    tip = [alt.Tooltip("predictor:N"), alt.Tooltip("effect:Q", format="+.1f"),
           alt.Tooltip("ci_low:Q", title="95 % CI low", format="+.1f"), alt.Tooltip("ci_high:Q", title="95 % CI high", format="+.1f")]
    rule = base.mark_rule(color=BLUE, strokeWidth=2).encode(x=alt.X("ci_low:Q", title=unit), x2="ci_high:Q", tooltip=tip)
    dot = base.mark_circle(color=BLUE, size=80, opacity=1).encode(x="effect:Q", tooltip=tip)
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=TEXT_2).encode(x="x:Q")
    return alt.layer(zero, rule, dot).properties(height=36 * len(e) + 20)


# ---- page ------------------------------------------------------------------------------------

has_real = REAL_DB.exists()
with st.sidebar:
    st.markdown("### Data")
    if has_real:
        source = st.radio("Source", ["My data", "Synthetic demo"], label_visibility="collapsed")
    else:
        source = "Synthetic demo"
        st.caption("No personal database here, so this is the **synthetic demo**: a fictional person generated "
                   "by `uv run health demo`, processed by the same pipeline as real exports.")
is_demo = source == "Synthetic demo"
if is_demo:
    ensure_demo()
db_file = DEMO_DB if is_demo else REAL_DB
data = load(str(db_file), db_file.stat().st_mtime)
daily = data["daily"]

with st.sidebar:
    first, last = daily["date"].min().date(), daily["date"].max().date()
    start, end = st.slider("Period", min_value=first, max_value=last, value=(default_start(daily), last),
                           format="DD MMM YYYY")
    st.markdown("### Model")
    extra = st.slider("Extra kcal on unlogged days", 0, 1200, 600 if is_demo else 0, step=50,
                      help="Unlogged days are rarely ordinary days (cheat meals, trips). The model fills them "
                           "with the median logged intake plus this amount.")
    show_truth = is_demo and st.checkbox("Show the true values", value=True,
                                         help="Only the simulation knows them: a check on the estimates.")

truth = synthetic.load_truth(paths.DEMO_DIR) if is_demo else None
view = daily[(daily["date"].dt.date >= start) & (daily["date"].dt.date <= end)].set_index("date")
context = pd.concat([runs(view[c], label) for c, label in
                     [("sick", "Sick"), ("travel", "Travel"), ("high_load", "High load")] if c in view])

st.title("Health tracking")
st.markdown(f"<span style='color:{TEXT_2}'>Food diary, weigh-ins and watch data joined into one daily table. "
            f"{'Showing the <b>synthetic demo</b>.' if is_demo else 'Showing <b>my data</b>.'}</span>",
            unsafe_allow_html=True)

energy_tab, recovery_tab, food_tab, data_tab = st.tabs(["Energy balance", "Recovery", "Food", "Data"])

with energy_tab:
    df, states = fit_energy(daily, start, end, extra)
    now = states.iloc[-1]
    target = df["kcal_target"].dropna()
    target_now = target.iloc[-1] if len(target) else np.nan
    proj, proj_band = energy.project_weight(now["weight_smooth"], now["tdee_smooth"], now["tdee_smooth_sd"],
                                            intake=target_now, days=28)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Expenditure now", f"{now['tdee_smooth']:,.0f} kcal", f"± {now['tdee_smooth_sd']:.0f} kcal",
              delta_color="off", delta_arrow="off", chart_data=states["tdee_smooth"].round().tolist(),
              help="Kalman smoother estimate for the last day of the period, with one standard deviation.")
    c2.metric("Intake, last 7 days", f"{df['intake'].tail(7).mean():,.0f} kcal",
              chart_data=df["intake"].rolling(7, min_periods=4).mean().dropna().round().tolist(),
              help="Mean of the days with known intake; the sparkline is the 7-day mean.")
    c3.metric("Balance at target", f"{target_now - now['tdee_smooth']:+,.0f} kcal",
              chart_data=(df["kcal_target"] - states["tdee_smooth"]).dropna().round().tolist(),
              help="Daily kcal target minus the expenditure estimate: the surplus (or deficit) per day.")
    c4.metric("Weight in 4 weeks at target", f"{proj:.1f} kg",
              f"{proj - now['weight_smooth']:+.2f} kg ± {proj_band:.2f}", delta_color="off", delta_arrow="off",
              chart_data=states["weight_smooth"].round(2).tolist())

    w = pd.DataFrame({"scale": df["weight_kg"], "trend": states["weight_smooth"],
                      "lo": states["weight_smooth"] - 1.96 * states["weight_smooth_sd"],
                      "hi": states["weight_smooth"] + 1.96 * states["weight_smooth_sd"]})
    series = {"trend": ("Weight trend (model)", BLUE, False)}
    if show_truth:
        w["true"] = truth["weight_true"]
        series["true"] = ("True weight (simulation)", TEXT, True)
    st.markdown("#### Weight")
    st.altair_chart(time_chart(w, series, "kg", band=("lo", "hi", BLUE), points=("scale", "Scale"), fmt=".2f"),
                    width="stretch")

    t = pd.DataFrame({"tdee": states["tdee_smooth"], "lo": states["tdee_smooth"] - 1.96 * states["tdee_smooth_sd"],
                      "hi": states["tdee_smooth"] + 1.96 * states["tdee_smooth_sd"],
                      "intake": df["intake"].rolling(7, min_periods=4).mean(), "target": df["kcal_target"]})
    series = {"tdee": ("Expenditure (model, 95 % band)", BLUE, False), "intake": ("Intake, 7-day mean", ORANGE, False),
              "target": ("Target", GREY, True)}
    if show_truth:
        t["true"] = truth["tdee_true"].rolling(7, center=True, min_periods=4).mean()
        series["true"] = ("True expenditure (simulation)", TEXT, True)
    st.markdown("#### Expenditure vs intake")
    st.altair_chart(time_chart(t, series, "kcal/day", band=("lo", "hi", BLUE), bands=context), width="stretch")
    st.caption("Expenditure comes from a state-space model of true weight and expenditure (Kalman filter and "
               "smoother): weight goes up when intake exceeds expenditure, and the scale adds noise. Days with "
               "unknown intake count, but with a large uncertainty.")

with recovery_tab:
    hr = view[["rhr_bpm", "sleep_hr_bpm"]].astype(float)
    recent, before = hr.tail(7).mean(), hr.iloc[-35:-7].mean()
    sleep = view["sleep_total_min"].astype(float)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sleep HR, last 7 nights", f"{recent['sleep_hr_bpm']:.1f} bpm",
              f"{recent['sleep_hr_bpm'] - before['sleep_hr_bpm']:+.1f} vs previous 4 weeks", delta_color="inverse",
              chart_data=hr["sleep_hr_bpm"].rolling(7, min_periods=4).mean().dropna().round(1).tolist())
    c2.metric("Resting HR, last 7 days", f"{recent['rhr_bpm']:.1f} bpm",
              f"{recent['rhr_bpm'] - before['rhr_bpm']:+.1f} vs previous 4 weeks", delta_color="inverse",
              chart_data=hr["rhr_bpm"].rolling(7, min_periods=4).mean().dropna().round(1).tolist())
    c3.metric("Sleep, last 7 nights", f"{sleep.tail(7).mean() / 60:.1f} h",
              f"{(sleep.tail(7).mean() - sleep.iloc[-35:-7].mean()):+.0f} min vs previous 4 weeks", delta_color="normal",
              chart_data=(sleep.rolling(7, min_periods=4).mean().dropna() / 60).round(2).tolist())
    deep_min = view["sleep_deep_min"].astype(float)
    c4.metric("Deep sleep, last 7 nights", f"{deep_min.tail(7).mean():.0f} min",
              f"{deep_min.tail(7).mean() - deep_min.iloc[-35:-7].mean():+.0f} min vs previous 4 weeks",
              chart_data=deep_min.rolling(7, min_periods=4).mean().dropna().round().tolist())

    roll = hr.rolling(7, min_periods=4).mean().rename(columns=lambda c: c + "_7d")
    st.markdown("#### Heart rate")
    st.altair_chart(time_chart(hr.join(roll), {
        "rhr_bpm_7d": ("Resting HR, 7-day mean", BLUE, False), "sleep_hr_bpm_7d": ("Sleep HR, 7-day mean", ORANGE, False),
    }, "bpm", bands=context, fmt=".1f"), width="stretch")
    st.caption("Grey bands come from the hand-written context log (illness, trips, periods of high load).")

    st.markdown("#### What moves the following night")
    x = recovery.night_after(daily, str(start), str(end))
    gym = data["gym"].assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["start"].dt.hour.reindex(x.index)
    x["morning_gym"] = ((x["trained"] == 1) & (gym < 18)).astype(float)
    x["evening_gym"] = ((x["trained"] == 1) & (gym >= 18)).astype(float)
    x["high_load"] = x["high_load"].astype(float)
    xm = x[~(x["sick"] | x["sick"].shift(-1, fill_value=False))]
    labels = {"morning_gym": "Gym before 18:00", "evening_gym": "Gym from 18:00", "steps_k": "+1000 steps",
              "bed_hour": "Bed 1 h later", "weekend_night": "Friday or Saturday night",
              "unknown_intake": "Unknown-intake day"}
    predictors = [*labels, "high_load", "day_index"]
    if xm["next_sleep_hr_bpm"].notna().sum() < 40:
        st.info("Pick a period with at least 40 nights to fit the models.")
    else:
        a, b = st.columns(2)
        for col, outcome, title, unit in [(a, "next_sleep_hr_bpm", "Sleep HR", "bpm"),
                                          (b, "next_sleep_deep_min", "Deep sleep", "minutes")]:
            fx = recovery.fit_effects(xm, outcome, predictors).drop(index=["high_load", "day_index"]).rename(index=labels)
            col.markdown(f"**{title}** · effect and 95 % interval")
            col.altair_chart(forest(fx, unit), width="stretch")
        st.caption(f"Regression on {int(xm['next_sleep_hr_bpm'].notna().sum())} nights with Newey-West errors, "
                   "controlling for time and for the high-load period; sick days and the day before are left out. "
                   "Many intervals are shown at once, so one crossing zero by chance is expected.")

with food_tab:
    weekly = data["weekly"].assign(week=lambda d: pd.to_datetime(d["week"]))
    weekly = weekly[(weekly["week"].dt.date >= start) & (weekly["week"].dt.date <= end)]
    macros = view[["protein_g", "carbs_g", "fat_g"]].astype(float)
    kcal = pd.DataFrame({"Protein": macros["protein_g"] * 4, "Carbs": macros["carbs_g"] * 4, "Fat": macros["fat_g"] * 9})
    kcal = kcal[view["intake_source"] == "logged"].resample("W-MON", label="left", closed="left").mean().dropna(how="all")
    long = kcal.reset_index(names="week").melt("week", var_name="macro", value_name="kcal")
    c1, c2, c3 = st.columns(3)
    logged = view["intake_source"] == "logged"
    c1.metric("Protein per day", f"{macros.loc[logged, 'protein_g'].mean():.0f} g")
    c2.metric("Protein per kg", f"{macros.loc[logged, 'protein_g'].mean() / view['weight_kg'].dropna().iloc[-1]:.1f} g/kg")
    c3.metric("Fully logged days", f"{logged.mean():.0%}")
    st.markdown("#### Where the energy comes from (fully logged days, weekly mean)")
    bars = alt.Chart(long).mark_bar(stroke="#f7f5f0", strokeWidth=2, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("yearmonthdate(week):O", title=None,
                axis=alt.Axis(format="%d %b", labelAngle=0, labelOverlap="greedy"), scale=alt.Scale(paddingInner=0.25)),
        y=alt.Y("kcal:Q", title="kcal/day", stack=True),
        color=alt.Color("macro:N", scale=alt.Scale(domain=["Protein", "Carbs", "Fat"], range=[BLUE, ORANGE, AQUA])),
        order=alt.Order("macro:N"),
        tooltip=[alt.Tooltip("week:T", title="Week of", format="%d %b %Y"), "macro:N", alt.Tooltip("kcal:Q", format=",.0f")])
    st.altair_chart(bars.properties(height=280), width="stretch")
    st.markdown("#### Foods that supply the most energy")
    top = data["top_foods"][["food", "brand", "times_logged", "total_kcal", "total_protein_g", "pct_of_kcal"]]
    st.dataframe(top, hide_index=True, width="stretch", column_config={
        "food": "Food", "brand": "Brand", "times_logged": st.column_config.NumberColumn("Times logged"),
        "total_kcal": st.column_config.NumberColumn("Total kcal", format="%d"),
        "total_protein_g": st.column_config.NumberColumn("Protein (g)", format="%d"),
        "pct_of_kcal": st.column_config.ProgressColumn("Share of kcal", format="%.1f %%", min_value=0,
                                                       max_value=float(top["pct_of_kcal"].max())),
    })
    st.caption("Ranked over the whole diary, not only the selected period.")

with data_tab:
    st.markdown("#### Coverage")
    coverage = pd.DataFrame({
        "intake known": view["intake_kcal"].notna(), "weighed": view["weight_kg"].notna(),
        "sleep recorded": view["sleep_total_min"].notna(), "watch worn all day": view["steps_partial"].eq(False),
    }).astype(float).resample("W-MON", label="left", closed="left").mean()
    cov = coverage.reset_index(names="week").melt("week", var_name="measure", value_name="share")
    heat = alt.Chart(cov).mark_rect(stroke="#f7f5f0", strokeWidth=2, cornerRadius=2).encode(
        x=alt.X("yearmonthdate(week):O", title=None, axis=alt.Axis(format="%d %b", labelAngle=0, labelOverlap="greedy")),
        y=alt.Y("measure:N", title=None, sort=list(coverage.columns), axis=alt.Axis(labelLimit=220)),
        color=alt.Color("share:Q", scale=alt.Scale(domain=[0, 1], range=["#ebe7de", BLUE], interpolate="rgb"),
                        legend=alt.Legend(format="%", title="Share of days", orient="right", gradientLength=90)),
        tooltip=[alt.Tooltip("week:T", title="Week of", format="%d %b %Y"), "measure:N", alt.Tooltip("share:Q", format=".0%")])
    st.altair_chart(heat.properties(height=alt.Step(30)), width="stretch")
    a, b = st.columns(2)
    a.markdown("#### How intake was estimated")
    counts = view["intake_source"].fillna("unknown").value_counts().rename_axis("source").reset_index(name="days")
    a.dataframe(counts, hide_index=True, width="stretch")
    a.caption("*logged*: full diary · *target*: a main meal eaten off the app, intake = target · *unknown*: left empty.")
    b.markdown("#### Context log")
    events = data["events"].assign(start_date=lambda d: pd.to_datetime(d["start_date"]).dt.date,
                                   end_date=lambda d: pd.to_datetime(d["end_date"]).dt.date)
    b.dataframe(events, hide_index=True, width="stretch")
    st.markdown("#### Raw sources")
    st.dataframe(data["sources"], hide_index=True, width="stretch")
