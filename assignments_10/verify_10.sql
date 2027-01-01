-- Query 1: Dates with no enrichment
SELECT r.date
FROM weather_raw r
LEFT JOIN weather_enriched e ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;

-- Before Transform:
-- Total rows: 366
-- First date: 2023-01-01
-- Last date: 2026-12-30

-- Query 1 After Transform:
-- Total rows: 0 (no unprocessed dates remain)

-- Query 2: Good vs. not good
SELECT good_for_running, COUNT(*) AS total_days
FROM weather_enriched
GROUP BY good_for_running;

-- After Transform:
-- Total enriched rows: 366
-- Good running days: 148
-- Not good running days: 218
-- Unprocessed records: 0
-- Fallback summaries used due to insufficient API credits.
-- Closing Analysis:
-- Query 1 returned 366 unprocessed dates before the
-- transform and zero afterward, confirming completion.
-- Query 2 reports 148 good and 218 not-good running days.
-- The 148 good running days match the Step 5 Python count.
