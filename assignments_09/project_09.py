# Week 9 Project Video:
# https://drive.google.com/file/d/1xCMSQSEzH8UQdUn4UHWZAnJjvM_i7W1x/view?usp=sharing
# # Week 9 Project: Extract + Load Pipeline
# City: Atlanta, Georgia


import requests
from warmup_09 import get_client

# Step 1: Extract

url = "https://archive-api.open-meteo.com/v1/archive"

variables = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max"
]

params = {
    "latitude": 33.749,
    "longitude": -84.388,
    "start_date": "2023-01-01",
    "end_date": "2023-12-31",
    "daily": ",".join(variables),
    "timezone": "America/New_York"
}

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

daily = response.json()["daily"]

print("Weather data retrieved successfully.")
print("Days retrieved:", len(daily["time"]))

# Step 2: Transform

records = []

for i, day in enumerate(daily["time"]):
    record = {"date": day}

    for variable in variables:
        record[variable] = daily[variable][i]

    records.append(record)

print("First record:", records[0])
print("Last record:", records[-1])
print("Total records:", len(records))

# Expected: 365 records because 2023 was not a leap year.


# Step 3: Load

supabase = get_client()

result = supabase.table("weather_raw").upsert(
    records, on_conflict="date"
).execute()

print("Rows upserted:", len(result.data))

# Step 4: Verify

total = supabase.table("weather_raw").select(
    "date", count="exact"
).limit(1).execute()

earliest = supabase.table("weather_raw").select(
    "date"
).order("date").limit(1).execute()

latest = supabase.table("weather_raw").select(
    "date"
).order("date", desc=True).limit(1).execute()

july_fourth = supabase.table("weather_raw").select(
    "*"
).eq("date", "2023-07-04").execute()

print("\n--- Verification Results ---")
print("Total rows:", total.count)
print("Earliest date:", earliest.data[0]["date"])
print("Latest date:", latest.data[0]["date"])
print("July 4 weather:", july_fourth.data)

# Transformation Results:
# I expected 365 records for 2023 and received 365.

# Idempotency Results:
# I ran the pipeline twice, and the total remained
# at 366 rows. This confirms that upsert prevents
# duplicate records when the pipeline is rerun.
# The extra row is from the warmup test record.