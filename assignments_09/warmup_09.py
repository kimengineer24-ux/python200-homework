# Week 9 Warmup: Data in the Cloud

import os
from datetime import date
from dotenv import load_dotenv
from supabase import create_client


# --- Supabase Connection ---

# Q1
# Supabase requires a project URL and an API key.
# These can be found in the Supabase project dashboard.
# Credentials should not be hardcoded because they
# could be exposed when sharing code on GitHub.


# Q2
def get_client():
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        raise ValueError("Missing Supabase credentials.")

    return create_client(url, key)


# Q3
# Row Level Security (RLS) controls which rows users
# can access or modify in a database.
# We disabled it for this course to simplify database
# access while learning.
# In a real-world application, I would enable RLS
# to protect private customer or account information.

# --- Supabase CRUD ---

# Q1
def insert_test_record(supabase):
    record = {
        "date": date.today().isoformat(),
        "temperature_2m_max": 22.0,
        "temperature_2m_min": 12.0,
        "precipitation_sum": 0.0,
        "wind_speed_10m_max": 15.0
    }

    response = supabase.table("weather_raw").insert(record).execute()
    print(response.data)


# Running insert twice with the same date would cause
# a duplicate primary key error.
# Using upsert instead would prevent this error.


# Q2
def get_records_by_date_range(supabase, start, end):
    response = supabase.table("weather_raw").select("*").gte(
        "date", start
    ).lte("date", end).execute()

    return response.data


# Q3
# Insert adds a new record, while upsert adds or updates
# a record if it already exists.
# I would use insert for a new record and upsert
# when refreshing existing weather data.

def safe_upsert(supabase, records):
    response = supabase.table("weather_raw").upsert(
        records, on_conflict="date"
    ).execute()

    print("Rows affected:", len(response.data))


# --- Idempotency ---

# Q1
# Idempotency allows a pipeline to run multiple times
# without creating duplicate records.
# If a pipeline crashes halfway through, restarting
# it could create duplicate rows without upsert.


if __name__ == "__main__":
    supabase = get_client()
    today = date.today().isoformat()

    insert_test_record(supabase)
    records = get_records_by_date_range(
        supabase, today, today
    )

    print(records)
    safe_upsert(supabase, records)