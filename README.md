# health-tracking

**Live demo: [health-tracking-marwan.streamlit.app](https://health-tracking-marwan.streamlit.app)**
(runs on synthetic data; it may take ~30 s to wake up)

A personal data pipeline that joins a food diary, a weight log and a smartwatch export into one
daily table, and the analysis built on it: real energy expenditure from intake and weight, and what
drives sleep and recovery.

I built it for my own data, which never leaves my laptop. Everything in this repository runs on a
**synthetic person** instead: six months of food diary, weigh-ins, minute-level watch data and life
events, generated in the same raw formats as the real exports and processed by the same code. Because
the simulation knows the true values, every estimate can be checked against the answer.

![Kalman smoother vs rolling window vs true expenditure](docs/tdee_vs_truth.png)

## What's inside

- **Parsers** for three messy sources: MyFitnessPal printable diary (HTML), a weekly weight
  spreadsheet (Excel) and a Zepp/Amazfit account export (CSVs with mixed time zones).
- **Incremental pipeline** into DuckDB: raw files are fingerprinted (SHA-256), only changed sources
  are rebuilt, every table is validated with pandera before anything is written, and writes happen in
  one transaction.
- **Energy expenditure** from a state-space model (Kalman filter + Rauch-Tung-Striebel smoother) of
  true weight and expenditure, with a profile likelihood for the intake on unlogged days.
- **Recovery analysis**: each day paired with the night after it, regressions with Newey-West errors,
  change points, and an early-illness alert from sleep heart rate.
- **Synthetic data generator** with planted effects, used for the demo and for end-to-end tests.
- **Streamlit dashboard** that runs on the synthetic person, or on real data when it exists locally.

## Quick start

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run health demo                      # generate the synthetic person and build demo/health.duckdb
uv run streamlit run app/dashboard.py   # dashboard
uv run pytest                           # parsers, pipeline, models and end-to-end tests
```

The notebooks in `notebooks/` are committed with their outputs and open directly on GitHub; they
rebuild the demo themselves if it is missing.

## Results on the synthetic person

**Expenditure.** The Kalman smoother tracks the true 7-day expenditure with a mean absolute error of
~60 kcal/day, against ~100 for a 28-day rolling window, and gives estimates from the first weeks
([notebook 01](notebooks/01_energy_expenditure.ipynb)).

**The days you don't log are not ordinary days.** Unknown-intake days are filled with the median
logged intake, but this person skips logging exactly on cheat meals and trips. That data is *missing
not at random* and biases expenditure ~50 kcal/day low. The weigh-ins reject "unlogged days are
ordinary", but cannot pin down by how much: water retained after a big meal looks like eaten energy.

![Profile likelihood and bias for the extra intake on unlogged days](docs/missing_not_at_random.png)

**Recovery.** The regressions recover the planted effects (−15 min of deep sleep after morning
training, +2 bpm sleep HR after evening training, +3 bpm in high-load weeks), and also produce the
false alarm that multiple comparisons predict. A simple rule (sleep HR ≥ 2-week median + 3 bpm)
fires the night before the first symptoms of a simulated flu
([notebook 02](notebooks/02_recovery.ipynb)).

![Sleep HR around the simulated flu](docs/illness_alert.png)

## How the pipeline works

1. Each source is **fingerprinted** (path, size and SHA-256 of every raw file). Only sources whose
   fingerprint changed since the last successful run are rebuilt.
2. Parsers (`src/health_tracking/{mfp,weight,zepp,context}.py`) turn raw files into tables.
3. Every table is **validated** with pandera (`validate.py`): unique and continuous days, plausible
   ranges, food kcal matching the diary's own totals. Any failure stops the run and lists what failed
   and on which date.
4. Tables are written to DuckDB in **one transaction**; `sql/daily.sql` builds the daily table and
   `sql/views.sql` the views. If anything fails, the previous database is left untouched.

| Table | Grain |
|---|---|
| `daily` | one row per calendar day, all sources joined |
| `weekly` (view), `top_foods` (view) | week / food |
| `mfp_foods`, `mfp_daily`, `mfp_exercise` | logged food / day / exercise |
| `weight_daily`, `weight_notes` | day / weekly note |
| `zepp_daily`, `zepp_workouts` | day / workout |
| `events` | hand-written period of life context |
| `_sources` | fingerprint of every raw file processed |

```bash
uv run health --demo status                         # tables, date ranges, last processing time
uv run health --demo sql "SELECT * FROM weekly ORDER BY week DESC LIMIT 4"
```

## Decisions worth knowing

**Missing is not zero.** Days with nothing logged, nights without sleep data and unweighed days stay
empty everywhere.

**Estimated intake.** A fully logged day uses the logged total. A day that looks complete but lacks a
main meal was finished outside the app to hit the target, so its intake is the day's kcal target.
Half-logged days (flagged against the median of nearby days) stay unknown.

**Time zones.** In the Zepp export, heart rate and activity minutes are local time while sleep and
workout timestamps are UTC. On the autumn DST change the repeated hour is written as `24:xx` and
dropped. A night belongs to the day you wake up on.

**Two heart-rate metrics**, both the 5th percentile of minute-level HR: `rhr_bpm` while awake and
still (it matches the resting HR the Zepp app shows) and `sleep_hr_bpm` while asleep, a cleaner
recovery marker.

**Day → following night.** To ask "does what I did today change tonight's sleep", day D is paired
with the night that ends on D+1. Getting this wrong by one day silently produces nonsense, so it has
its own tests.

## Using it with real data

Raw files go in `data/raw/` (git-ignored); `HEALTH_DATA_DIR` points the pipeline anywhere else.

| Source | Expected file |
|---|---|
| MyFitnessPal printable diary, saved from the browser month by month | `data/raw/mfp/mfp_printable_<from>_<to>.html` |
| Weight sheet: sheet `Seguimiento peso`, one row per week, columns `Lunes` … `Domingo`; numeric notes in `Observaciones` are kcal targets | `data/raw/weight/<name>.xlsx` |
| Zepp account export, unzipped | `data/raw/zepp/<user>_<timestamp>/` |
| Context log: `kind` (`sick`, `travel`, `active_job`, `office_job`, `high_load`), `start_date`, `end_date` (empty while ongoing), `days` (`all`, `weekdays`, `weekends`), `note` | `data/raw/context/events.csv` |

```bash
uv run health update   # rebuild data/health.duckdb (only changed sources)
```

Analyses of real data go in `personal/`, which is git-ignored too.

## Layout

```
app/dashboard.py          Streamlit dashboard
notebooks/                analysis on the synthetic person, with outputs
src/health_tracking/      parsers, pipeline, validation, models, synthetic generator, CLI
  sql/                    daily table and views
tests/                    unit, pipeline and end-to-end tests
```

## Deploying the dashboard

On [Streamlit Community Cloud](https://streamlit.io/cloud), point a new app at `app/dashboard.py`
and choose Python 3.13. Dependencies come from `requirements.txt` (exported from `uv.lock` with
`uv export --no-dev --no-hashes -o requirements.txt`). With no `data/` folder the app generates the
synthetic person on first load.
