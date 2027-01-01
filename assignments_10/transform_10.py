# Video demonstration: https://drive.google.com/file/d/1De6eFN737vw29NurqxiV7VFWTjdVGGn3/view?usp=sharing
# Week 10: Double-Transform Pipeline

import os
import re
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow
from weather_model.classifier import WeatherClassifier

load_dotenv()

MODEL_PATH = Path(__file__).parent / "models" / "weather_classifier.pkl"


def get_client():
    return create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_KEY"]
    )


# Step 1: Incremental Read
@task
def read():
    client = get_client()
    raw = client.table("weather_raw").select("*").execute().data
    enriched = client.table("weather_enriched").select("date").execute().data

    existing_dates = {row["date"] for row in enriched}
    pending = [
        row for row in raw
        if row["date"] not in existing_dates
    ]

    print(f"Raw records: {len(raw)}")
    print(f"Already enriched: {len(enriched)}")
    print(f"Records to process: {len(pending)}")

    return pending


# Step 2: ML Transform
@task
def classify(records):
    if not records:
        return []

    classifier = WeatherClassifier(MODEL_PATH)

    features = [
        {key: row[key] for key in classifier.FEATURES}
        for row in records
    ]

    predictions = classifier.predict(features)
    results = []

    for row, prediction in zip(records, predictions):
        results.append({
            "date": row["date"],
            "good_for_running": prediction.label == "good",
            "confidence": prediction.probability,
            "weather": row
        })

    good_days = sum(row["good_for_running"] for row in results)
    probabilities = [row["confidence"] for row in results]

    print(f"Good running days: {good_days}")
    print(f"Confidence range: {min(probabilities):.3f} to "
          f"{max(probabilities):.3f}")

    return results


# Step 3: LLM Transform
SYSTEM_PROMPT = (
    "Write exactly one sentence recommending whether to run "
    "or skip running based on the supplied weather conditions "
    "and classifier prediction. Do not contradict the prediction "
    "or invent weather information."
)


def build_message(record):
    weather = record["weather"]

    return (
        f"Maximum temperature: {weather['temperature_2m_max']} C. "
        f"Minimum temperature: {weather['temperature_2m_min']} C. "
        f"Precipitation: {weather['precipitation_sum']} mm. "
        f"Maximum wind speed: {weather['wind_speed_10m_max']} km/h. "
        f"Good for running: {record['good_for_running']}. "
        f"Probability of good weather: {record['confidence']:.3f}."
    )


@task
def enrich(records):
    if not records:
        return []

    client = OpenAI(max_retries=0)

    for index, record in enumerate(records, start=1):
        fallback = (
            "The classifier recommends running today."
            if record["good_for_running"]
            else "The classifier recommends skipping running today."
        )

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_message(record)}
                ],
                max_tokens=100
            )

            summary = (
                response.choices[0].message.content or ""
            ).strip()

            sentences = re.split(r"(?<=[.!?])\s+", summary)

            if summary and len(sentences) == 1:
                record["llm_summary"] = summary
            else:
                record["llm_summary"] = fallback

        except Exception as error:
            print(f"API error for {record['date']}: "
                  f"{type(error).__name__}")
            record["llm_summary"] = fallback

        del record["weather"]

        if index % 50 == 0:
            print(f"Enriched {index} records")

    return records


# Step 4: Load
@task
def load(records):
    if not records:
        print("No new records to load.")
        return

    client = get_client()

    response = client.table("weather_enriched").upsert(
        records, on_conflict="date"
    ).execute()

    print(f"Rows upserted: {len(response.data)}")


# Step 5: Verify
def verify():
    
    client = get_client()

    rows = client.table("weather_enriched").select(
        "date,good_for_running,confidence,llm_summary"
    ).order("date").execute().data

    print("\nVerification Results")
    print(f"Total enriched rows: {len(rows)}")

    for row in rows[:5]:
        print(row)

    good_days = sum(row["good_for_running"] for row in rows)
    print(f"Total good running days: {good_days}")


# Step 7: Prefect Orchestration
# Step 5: Verify Summary Evaluation
# The January 1 summary clearly recommends running and
# agrees with the classifier's prediction.
# The January 3 summary recommends skipping running but
# does not explain which weather conditions influenced
# the decision. Both are fallback summaries because the
# OpenAI API had insufficient credits.

# Step 8: Reflection
# 1. A model trained on one city's weather may perform
# differently in another city with a different climate.
# Testing it with local data would help evaluate accuracy.
# 2. The LLM should not override the classifier's prediction.
# Its purpose is to explain the recommendation clearly.
# 3. At 50,000 records, my main concern would be API costs,
# rate limits, and processing time. Incremental processing
# and batching could help manage these challenges.

@flow(log_prints=True)
def weather_transform():
    records = read()
    classified = classify(records)
    enriched = enrich(classified)
    load(enriched)
    verify()


if __name__ == "__main__":
    weather_transform()