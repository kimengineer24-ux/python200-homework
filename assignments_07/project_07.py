
from pathlib import Path
import pandas as pd
from smolagents import tool, CodeAgent, OpenAIServerModel
from scipy.stats import pearsonr
import os
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
DATA_DIR = Path(__file__).parent / "happiness_project"

df = None

COLUMN_NAMES = {
    "Country": "country",
    "Regional indicator": "region",
    "Happiness score": "happiness_score",
    "Ladder score": "happiness_score",
    "GDP per capita": "gdp_per_capita",
}



@tool
def load_happiness_data() -> dict:
    """Load and combine all yearly World Happiness CSV files.

    Returns:
        dict: The dataset shape and column names, or an error.
    """
    global df

    frames = []

    for path in sorted(DATA_DIR.glob("world_happiness_*.csv")):
        year_df = pd.read_csv(path, sep=";", decimal=",")
        year_df = year_df.rename(columns=COLUMN_NAMES)
        year_df["year"] = int(path.stem.split("_")[-1])
        frames.append(year_df)

    if not frames:
        return {"error": "No World Happiness CSV files found."}

    df = pd.concat(frames, ignore_index=True)

    return {
        "shape": df.shape,
        "columns": list(df.columns)
    }

@tool
def summarize_column(column: str) -> dict:
    """Return descriptive statistics for a single column.

    Args:
        column: The name of the dataset column to summarize.

    Returns:
        A dictionary containing descriptive statistics or an error.
    """
    if df is None:
        return {"error": "Data not loaded. Call load_happiness_data first."}

    if column not in df.columns:
        return {"error": f"Column not found: {column}"}

    return df[column].describe().to_dict()

@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Calculate Pearson correlation between two numeric columns.

    Args:
        col1: First column name.
        col2: Second column name.

    Returns:
        Correlation coefficient and p-value, or an error.
    """
    if df is None:
        return {"error": "Data not loaded. Call load_happiness_data first."}

    if col1 not in df.columns or col2 not in df.columns:
        return {"error": "One or both columns were not found."}

    if not pd.api.types.is_numeric_dtype(df[col1]) or not pd.api.types.is_numeric_dtype(df[col2]):
        return {"error": "Both columns must contain numeric data."}

    try:
        data = df[[col1, col2]].dropna()

        if len(data) < 2:
            return {"error": "Not enough data to calculate correlation."}

        if data[col1].nunique() < 2 or data[col2].nunique() < 2:
            return {"error": "Both columns must have varying values."}

        correlation, p_value = pearsonr(data[col1], data[col2])

        return {
            "col1": col1,
            "col2": col2,
            "pearson_r": round(float(correlation), 4),
            "p_value": round(float(p_value), 4)
        }

    except Exception as e:
        return {"error": str(e)}

@tool
def get_top_n_countries(column: str, year: int, n: int = 5) -> dict:
    """Return the top N countries ranked by a given column for a specific year.

    Args:
        column: Numeric column to rank by.
        year: Year to filter the dataset to.
        n: Number of top countries to return. Defaults to 5.

    Returns:
        A dictionary containing the year, column, and top countries, or an error.
    """
    if df is None:
        return {"error": "Data not loaded. Call load_happiness_data first."}

    if "year" not in df.columns or "country" not in df.columns:
        return {"error": "Required year or country column not found."}

    if column not in df.columns:
        return {"error": f"Column not found: {column}"}

    if not pd.api.types.is_numeric_dtype(df[column]):
        return {"error": "The ranking column must be numeric."}

    if n < 1:
        return {"error": "n must be at least 1."}

    year_data = df[df["year"] == year]

    if year_data.empty:
        return {"error": f"No data found for year {year}."}

    top = year_data.sort_values(
        by=column, ascending=False
    ).head(n)

    results = top[["country", column]].to_dict(orient="records")

    return {
        "year": year,
        "column": column,
        "results": results
    }
# --- Task 2: Build the Agent ---

model = OpenAIServerModel(api_key=api_key, model_id="gpt-4o-mini")

SYSTEM_PROMPT = """
You are a data analyst assistant for the World Happiness dataset.
Use the available tools for loading data, summarizing columns, computing correlations,
and ranking countries. Write Python code directly only when the tools are not sufficient
(for example, when creating custom plots or computing something the tools don't cover).
Be concise and student-friendly in your responses.
"""

agent = CodeAgent(
    tools=[load_happiness_data, summarize_column, compute_correlation, get_top_n_countries],
    model=model,
    instructions=SYSTEM_PROMPT,
    additional_authorized_imports=["pandas", "matplotlib.pyplot", "scipy.stats"],
    max_steps=8,
)

if __name__ == "__main__":
    queries = [
        "Load the happiness data and tell me its shape and column names.",
        "Summarize the happiness_score column.",
        "What is the correlation between gdp_per_capita and happiness_score? Is it statistically significant?",
        "Show me the top 5 happiest countries in 2020.",
        "Plot happiness_score over the years as a line chart, with one line per region. Save the plot to outputs/happiness_by_region.png.",
    ]

    for query in queries:
        print(f"\n--- Query: {query} ---")
        response = agent.run(query, reset=False)
        print(response)

