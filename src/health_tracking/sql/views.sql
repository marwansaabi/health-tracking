-- Weekly summary (weeks start on Monday). Averages skip missing days instead of counting them as 0.
CREATE OR REPLACE VIEW weekly AS
SELECT
    CAST(date_trunc('week', date) AS DATE) AS week,
    count(*) AS days,
    round(avg(intake_kcal)) AS intake_kcal,
    count(intake_kcal) AS days_with_intake,
    round(avg(protein_g)) AS protein_g,
    round(avg(weight_kg), 2) AS weight_kg,
    round(avg(steps)) AS steps,
    round(avg(sleep_total_min) / 60, 2) AS sleep_h,
    round(avg(rhr_bpm), 1) AS rhr_bpm,
    round(avg(sleep_hr_bpm), 1) AS sleep_hr_bpm,
    count(*) FILTER (WHERE trained) AS gym_days,
    max(kcal_target) AS kcal_target
FROM daily
GROUP BY ALL
ORDER BY week;

-- Food ranking: what actually supplies the energy and protein.
CREATE OR REPLACE VIEW top_foods AS
SELECT
    food,
    any_value(brand) AS brand,
    count(*) AS times_logged,
    round(sum(kcal)) AS total_kcal,
    round(sum(protein_g)) AS total_protein_g,
    round(100 * sum(kcal) / sum(sum(kcal)) OVER (), 1) AS pct_of_kcal
FROM mfp_foods
GROUP BY food
ORDER BY total_kcal DESC;
