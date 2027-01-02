-- Query 1: Raw Weather Summary
SELECT COUNT(*) AS total_rows,
       MAX(loaded_at) AS most_recent_loaded_at
FROM weather_raw;

-- Result:
-- Total rows: 366
-- Most recent loaded_at: 2026-12-30 22:07:52.620163+00


-- Query 2: Enriched Weather Summary
SELECT COUNT(*) AS total_rows,
       MAX(enriched_at) AS most_recent_enriched_at,
       ROUND(
           100.0 * (
               SELECT COUNT(*)
               FROM weather_enriched
               WHERE good_for_running = true
           ) / COUNT(*), 1
       ) AS good_running_percentage
FROM weather_enriched;

-- Result:
-- Total rows: 366
-- Most recent enriched_at: 2027-01-01 21:04:53.612092+00
-- Good running percentage: 40.4%


-- Analysis:
-- Both timestamps are from previous pipeline runs.
-- DEFAULT now() sets a timestamp when a record is inserted.
-- Upserting existing dates did not refresh loaded_at.
-- The incremental check skipped all previously enriched
-- records, so enriched_at remained unchanged.

-- The 40.4% result seems reasonable for Atlanta because
-- seasonal heat, rainfall, and changing weather conditions
-- can affect the suitability of outdoor running.