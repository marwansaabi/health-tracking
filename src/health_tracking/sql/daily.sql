-- One row per calendar day joining diet, weight and watch data.
-- Missing values stay NULL: a day without data is never a day with 0.
CREATE OR REPLACE TABLE daily AS
WITH bounds AS (
    SELECT
        least((SELECT min(date) FROM mfp_daily), (SELECT min(date) FROM weight_daily), (SELECT min(date) FROM zepp_daily)) AS first_day,
        greatest((SELECT max(date) FROM mfp_daily), (SELECT max(date) FROM weight_daily), (SELECT max(date) FROM zepp_daily)) AS last_day
),
calendar AS (
    SELECT CAST(day AS DATE) AS date
    FROM bounds, generate_series(first_day, last_day, INTERVAL 1 DAY) AS t(day)
),
-- Expand each hand-written period into the days it covers; an open period runs to the last day.
event_days AS (
    SELECT CAST(t.day AS DATE) AS date, e.kind
    FROM events AS e, bounds,
         generate_series(e.start_date, coalesce(e.end_date, bounds.last_day), INTERVAL 1 DAY) AS t(day)
    WHERE e.days = 'all'
       OR (e.days = 'weekdays' AND isodow(t.day) <= 5)
       OR (e.days = 'weekends' AND isodow(t.day) >= 6)
),
context AS (
    SELECT
        date,
        bool_or(kind = 'sick') AS sick,
        bool_or(kind = 'travel') AS travel,
        bool_or(kind = 'active_job') AS active_job,
        bool_or(kind = 'office_job') AS office_job,
        bool_or(kind = 'high_load') AS high_load
    FROM event_days
    GROUP BY date
),
joined AS (
    SELECT
        c.date,
        m.kcal, m.protein_g, m.carbs_g, m.fat_g, m.n_meals, m.meals_logged, m.kcal_flag,
        w.weight_kg, w.weight_7d_mean, w.weight_7d_n, w.kcal_target,
        z.steps, z.hr_minutes,
        z.sleep_start, z.sleep_end, z.sleep_total_min, z.sleep_deep_min, z.sleep_light_min, z.sleep_rem_min,
        z.sleep_awake_min, z.sleep_hr_bpm, z.rhr_bpm,
        z.trained, z.gym_minutes, z.gym_kcal, z.auto_sessions, z.auto_minutes, z.zepp_kcal,
        -- A day outside every recorded period is a normal day, so false rather than unknown.
        coalesce(e.sick, false) AS sick,
        coalesce(e.travel, false) AS travel,
        coalesce(e.active_job, false) AS active_job,
        coalesce(e.office_job, false) AS office_job,
        coalesce(e.high_load, false) AS high_load
    FROM calendar AS c
    LEFT JOIN mfp_daily AS m USING (date)
    LEFT JOIN weight_daily AS w USING (date)
    LEFT JOIN zepp_daily AS z USING (date)
    LEFT JOIN context AS e USING (date)
),
intake AS (
    SELECT
        *,
        kcal_flag = 'ok' AND list_has_all(string_split(meals_logged, ','), ['Breakfast', 'Lunch', 'Dinner']) AS fully_logged
    FROM joined
)
SELECT
    * EXCLUDE (fully_logged),
    -- Best estimate of kcal eaten. A day that looks complete but lacks a main meal was finished
    -- outside the app to hit the target; half-logged days stay unknown.
    CASE
        WHEN fully_logged THEN kcal
        WHEN kcal_flag = 'ok' AND kcal_target IS NOT NULL THEN kcal_target
    END AS intake_kcal,
    CASE
        WHEN fully_logged THEN 'logged'
        WHEN kcal_flag = 'ok' AND kcal_target IS NOT NULL THEN 'target'
    END AS intake_source,
    -- Fewer than 20 h of heart-rate readings: the watch was off part of the day, steps undercount.
    hr_minutes < 1200 AS steps_partial,
    -- The watch export is taken mid-day, so its last day is incomplete for every source.
    date = (SELECT max(date) FROM zepp_daily) AS partial_day,
    kcal IS NOT NULL AND weight_kg IS NOT NULL AND steps IS NOT NULL AS has_all_sources
FROM intake
ORDER BY date;
