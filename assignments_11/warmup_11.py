from prefect import task, get_run_logger

# Prefect Orchestration

# Question 1
# A task represents an individual unit of work, while a
# flow coordinates tasks into a complete workflow.
# I would not decorate a simple temperature conversion
# because it does not involve I/O or need orchestration.

# Question 2
# @task(retries=3, retry_delay_seconds=30)

# Question 3
# I would open the failed transform task in the Prefect UI
# and review its logs, error message, and traceback to
# identify what caused the failure.

# Production Patterns

# Question 1
# raise_for_status() raises an exception when an HTTP
# request fails. Prefect can detect the failure, retry
# the task, and prevent dependent tasks from continuing.
# Simply printing an error could allow the pipeline
# to continue with invalid or missing data.

# Question 2
# Upsert updates existing records instead of creating
# duplicates when the pipeline runs again.
# Plain insert could cause duplicate-key errors because
# the dates already exist.

# Question 3
@task
def log_upserts(enrichment_records: list):
    get_run_logger().info(
        f"Upserted {len(enrichment_records)} enrichment records."
    )

# Question 4
# Incremental processing skips dates that have already
# been enriched. Processing every record again would
# increase API costs and processing time, and could
# overwrite existing summaries unnecessarily.