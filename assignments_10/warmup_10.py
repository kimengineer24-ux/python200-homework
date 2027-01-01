# Week 10 Warmup

# ML/LLM Question 1
# The ML classifier predicts whether weather conditions are good
# for running and provides a confidence score.
# The LLM explains the prediction in natural language.
# Swapping them could produce inconsistent predictions, while
# the classifier cannot generate written recommendations.

# ML/LLM Question 2
# 1. Deterministic code: Date conversion follows fixed rules.
# 2. LLM: Job postings require interpretation of freeform text.
# 3. ML: Customer churn can be predicted using labeled data.
# 4. Deterministic code: City names can be normalized using a mapping.
# 5. Deterministic code: Summing revenue requires arithmetic.

# ML/LLM Question 3
# Incremental processing only processes new or unfinished records.
# Reprocessing every record would increase API costs and processing
# time and could unnecessarily overwrite existing recommendations.

# Prompt Question 1
system_prompt = (
    "Write exactly two sentences. "
    "The first sentence must state the running prediction. "
    "The second sentence must explain the reasoning using "
    "the provided weather conditions."
)

# Validation should require exactly two sentences instead of one
# and confirm that both sentences are present.

# Prompt Question 2
import time


def call_with_retry(client, messages, max_retries=3):
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )
        except Exception:
            if attempt == max_retries:
                return None
            time.sleep(2)


# In production, retries help handle temporary API failures
# without immediately interrupting the pipeline. 