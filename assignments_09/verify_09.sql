-- Query 1: Row count and date range

SELECT COUNT(*) AS total_rows,
       MIN(date) AS earliest_date,
       MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-12-30

-- Query 2: Missing values

SELECT COUNT(*) AS missing_rows
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result:
-- missing_rows: 0

-- Reflection:
-- My SQL results match my Python verification results.
-- I expected 365 records for 2023, but the table contains
-- 366 because of the additional warmup test record.
-- This also explains why the latest date is 2026-12-30
-- instead of 2023-12-31.