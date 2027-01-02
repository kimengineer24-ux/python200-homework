
# Video demonstration: https://drive.google.com/file/d/1jEiHCWXlH8UJ1nnPThJdZ-Om36FUHjUR/view?usp=sharing
import os
from pathlib import Path


import requests
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow
from weather_model.classifier import WeatherClassifier

load_dotenv()

MODEL_PATH = Path(__file__).parent / "models" / "weather_classifier.pkl"

FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]


def get_client():
    return create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_KEY"]
    )


# Task 1: Extract
@task(retries=2, retry_delay_seconds=10)
def extract():
    response = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": 33.749,
            "longitude": -84.388,
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
            "daily": ",".join(FEATURES),
            "timezone": "America/New_York",
        },
        timeout=30,
    )

    response.raise_for_status()
    daily = response.json()["daily"]

    records = []

    for i, date in enumerate(daily["time"]):
        record = {"date": date}

        for feature in FEATURES:
            record[feature] = daily[feature][i]

        records.append(record)

    print(f"Extracted {len(records)} weather records.")
    return records


# Task 2: Load Raw
@task(retries=2, retry_delay_seconds=5)
def load_raw(records):
    client = get_client()

    client.table("weather_raw").upsert(
        records, on_conflict="date"
    ).execute()

    print(f"Upserted {len(records)} raw records.")


# Task 3: Transform and Enrich
@task
def transform():
    client = get_client()

    raw = client.table("weather_raw").select("*").execute().data

    existing = client.table("weather_enriched").select(
        "date"
    ).execute().data

    processed_dates = {row["date"] for row in existing}

    pending = [
        row for row in raw
        if row["date"] not in processed_dates
    ]

    print(f"Raw records: {len(raw)}")
    print(f"Already enriched: {len(existing)}")
    print(f"Unprocessed records: {len(pending)}")

    if not pending:
        print("No new records require enrichment.")
        return []

    classifier = WeatherClassifier(MODEL_PATH)

    features = [
        {name: row[name] for name in FEATURES}
        for row in pending
    ]

    predictions = classifier.predict(features)
    enriched = []

    try:
        ai = OpenAI()
    except Exception:
        ai = None

    for i, (row, prediction) in enumerate(
        zip(pending, predictions), start=1
    ):
        good = prediction.label == "good"

        fallback = (
            "The classifier recommends running today."
            if good else
            "The classifier recommends skipping running today."
        )

        summary = fallback

        if ai is not None:
            try:
                response = ai.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{
                        "role": "user",
                        "content": (
                            f"Weather data: {row}. "
                            f"Classifier recommendation: {fallback} "
                            "Explain the recommendation in one sentence."
                        )
                    }]
                )

                summary = response.choices[0].message.content or fallback

            except Exception:
                summary = fallback

        enriched.append({
            "date": row["date"],
            "good_for_running": good,
            "confidence": float(prediction.probability),
            "llm_summary": summary,
        })

        if i % 50 == 0 or i == len(pending):
            print(f"Processed {i}/{len(pending)} records.")

    return enriched


# Task 4: Load Enriched
@task(retries=2, retry_delay_seconds=5)
def load_enriched(records):
    if not records:
        print("No new enriched records to load.")
        return

    client = get_client()

    client.table("weather_enriched").upsert(
        records, on_conflict="date"
    ).execute()

    print(f"Upserted {len(records)} enriched records.")


# Prefect Flow
@flow(log_prints=True)
def weather_etl():
    records = extract()
    load_raw(records)
    enriched = transform()
    load_enriched(enriched)

    print("Cloud ETL pipeline completed successfully.")


if __name__ == "__main__":
    weather_etl()