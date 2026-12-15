
# ==========================================
# PYTHON 200 - WEEK 7
# AI AGENTS: BUILDING AUTONOMOUS SYSTEMS
# ==========================================

import os
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if api_key:
    print("API key loaded successfully.")
else:
    print("Warning: Check your .env file.")

client = OpenAI(api_key=api_key) if api_key else None
API_DISABLED = False


# ==========================================
# LESSON 02: TOOL DEFINITIONS AND REACT
# ==========================================

# Q1

def celsius_to_fahrenheit(celsius: float) -> str:
    """Convert a Celsius temperature to Fahrenheit and return it as a formatted string."""
    fahrenheit = (celsius * 9 / 5) + 32
    return f"{celsius}°C is {fahrenheit}°F"


celsius_to_fahrenheit_schema = {
    "type": "function",
    "function": {
        "name": "celsius_to_fahrenheit",
        "description": "Convert a temperature from Celsius to Fahrenheit.",
        "parameters": {
            "type": "object",
            "properties": {
                "celsius": {
                    "type": "number",
                    "description": "Temperature in Celsius."
                }
            },
            "required": ["celsius"]
        }
    }
}


# Q2: Current time tool

def get_current_time():
    """Return the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


get_current_time_schema = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "Get the current date and time.",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    }
}


def make_api_request(messages, tools):
    global API_DISABLED

    if client is None:
        return None, "No API key was found."

    if API_DISABLED:
        return None, "API requests paused because credits are unavailable."

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        return response, None

    except Exception as error:
        error_text = str(error).lower()

        if "g9" in error_text or "insufficient_quota" in error_text:
            API_DISABLED = True

        return None, str(error)


def run_agent(user_message, include_celsius=False):
    messages = [{"role": "user", "content": user_message}]

    available_tools = {
        "get_current_time": get_current_time
    }

    tools = [get_current_time_schema]

    if include_celsius:
        tools.append(celsius_to_fahrenheit_schema)
        available_tools["celsius_to_fahrenheit"] = celsius_to_fahrenheit

    for _ in range(5):
        response, error = make_api_request(messages, tools)

        if error:
            return f"API unavailable: {error}"

        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            return message.content

        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            result = available_tools[function_name](**arguments)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result)
            })

    return "Agent reached the maximum number of tool rounds."


# Q3: Multi-tool testing

# ==========================================
# LESSON 03: MULTI-TOOL AGENT
# ==========================================

class CsvManager:

    def __init__(self):
        self.df = None

    def load_csv(self, filename):
        """Load a CSV file into a pandas DataFrame."""

        path = Path(filename)

        if not path.exists():
            path = Path("resources") / filename

        if not path.exists():
            return {"error": f"File not found: {path}"}

        self.df = pd.read_csv(path)

        return {
            "filename": str(path),
            "shape": self.df.shape,
            "columns": list(self.df.columns)
        }

    def summarize_column(self, column):
        """Return descriptive statistics for a column."""

        if self.df is None:
            return {"error": "No CSV has been loaded."}

        if column not in self.df.columns:
            return {"error": f"Column not found: {column}"}

        return self.df[column].describe().to_dict()

    def plot_scatter(self, x_col, y_col):
        """Create and save a scatter plot."""

        if self.df is None:
            return {"error": "No CSV has been loaded."}

        if x_col not in self.df.columns or y_col not in self.df.columns:
            return {"error": "One or both columns were not found."}

        import matplotlib.pyplot as plt

        Path("outputs").mkdir(exist_ok=True)

        plt.figure(figsize=(8, 5))
        plt.scatter(self.df[x_col], self.df[y_col], c="blue")
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title(f"{y_col} vs {x_col}")
        plt.savefig(f"outputs/{y_col}_vs_{x_col}.png")
        plt.close()

        return {"message": "Scatter plot saved successfully."}

    # Q4: New correlation method

    def compute_correlation(self, col1: str, col2: str):
        """
        Compute the Pearson correlation between two columns.
        Returns the correlation coefficient and p-value.
        """

        if self.df is None:
            return {"error": "No CSV has been loaded."}

        if col1 not in self.df.columns or col2 not in self.df.columns:
            return {"error": "One or both columns were not found."}

        from scipy.stats import pearsonr

        data = self.df[[col1, col2]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()

        if len(data) < 2:
            return {"error": "Not enough valid data to calculate correlation."}

        correlation, p_value = pearsonr(data[col1], data[col2])

        return {
            "col1": col1,
            "col2": col2,
            "pearson_r": round(float(correlation), 4),
            "p_value": round(float(p_value), 4)
        }


csv_manager = CsvManager()


# Q4: Tool schemas

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "load_csv",
            "description": "Load a CSV file for analysis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"}
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_column",
            "description": "Summarize a column in the loaded CSV.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"}
                },
                "required": ["column"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "plot_scatter",
            "description": "Create a scatter plot using two CSV columns.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x_col": {"type": "string"},
                    "y_col": {"type": "string"}
                },
                "required": ["x_col", "y_col"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compute_correlation",
            "description": "Calculate Pearson correlation and p-value between two columns.",
            "parameters": {
                "type": "object",
                "properties": {
                    "col1": {"type": "string"},
                    "col2": {"type": "string"}
                },
                "required": ["col1", "col2"]
            }
        }
    }
]


node_tools = {
    "load_csv": csv_manager.load_csv,
    "summarize_column": csv_manager.summarize_column,
    "plot_scatter": csv_manager.plot_scatter,
    "compute_correlation": csv_manager.compute_correlation
}


SYSTEM_PROMPT = """
You are a helpful data analysis assistant.
Use the available tools to load, summarize, plot,
and analyze CSV data. Use the tools when appropriate.
Be concise and explain your results clearly.
"""


def run_agent_cycle(messages, user_message):

    messages.append({
        "role": "user",
        "content": user_message
    })

    for _ in range(5):

        response, error = make_api_request(messages, tools_schema)

        if error:
            return f"API unavailable: {error}"

        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            return message.content

        for tool_call in message.tool_calls:

            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            result = node_tools[function_name](**arguments)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result, default=str)
            })

    return "Agent reached the maximum number of tool rounds."


# ==========================================
# LESSON 04: SMOLAGENTS
# ==========================================

try:
    from smolagents import (
        ToolCallingAgent,
        CodeAgent,
        OpenAIServerModel,
        tool
    )
    SMOLAGENTS_AVAILABLE = True

except ImportError:
    SMOLAGENTS_AVAILABLE = False
    print("Install smolagents to complete Q7 and Q8.")


if SMOLAGENTS_AVAILABLE:

    # Q7: Wrap correlation as a smolagents tool

    @tool
    def load_csv(filename: str) -> dict:
        """
        Load a bike commute CSV file.

        Args:
            filename: Name of the CSV file to load.

        Returns:
            Dictionary containing the file shape and column names.
        """
        return csv_manager.load_csv(filename)

    @tool
    def summarize_column(column: str) -> dict:
        """
        Summarize a column in the loaded dataset.

        Args:
            column: Name of the column to summarize.

        Returns:
            Descriptive statistics for the selected column.
        """
        return csv_manager.summarize_column(column)

    @tool
    def compute_correlation(col1: str, col2: str) -> dict:
        """
        Calculate Pearson correlation and p-value.

        Args:
            col1: First numeric column.
            col2: Second numeric column.

        Returns:
            Dictionary containing correlation and p-value.
        """
        return csv_manager.compute_correlation(col1, col2)
   
    @tool
    def plot_scatter(x_col: str, y_col: str) -> dict:
        """
        Create a scatter plot using two columns.

        Args:
            x_col: Column for the horizontal axis.
            y_col: Column for the vertical axis.

        Returns:
            Confirmation that the plot was saved.
        """
        return csv_manager.plot_scatter(x_col, y_col)

    TOOLS = [
        load_csv,
        summarize_column,
        compute_correlation,
        plot_scatter
    ]


# ==========================================
# RUN ASSIGNMENT
# ==========================================

if __name__ == "__main__":

    print("\n--- Q1: Celsius Conversion ---")

    for temperature in [0, 100, -40]:
        print(celsius_to_fahrenheit(temperature))

    print("\n--- Q2: Agent Prediction ---")

    # Prediction: The agent should not call get_current_time.
    # The question asks for a temperature conversion, not the current time.
    # I predict one API call because the model can answer without using a tool.

    result = run_agent("Convert 100 degrees Celsius to Fahrenheit")
    print("Q2 Result:", result)

    # Compare the actual result with the prediction above.

    print("\n--- Q3: Multi-Tool Agent ---")

    response_a = run_agent(
        "What is 37 degrees Celsius in Fahrenheit?",
        include_celsius=True
    )
    print("Response A:", response_a)
    # A tool should be called because the question requests a conversion.

    response_b = run_agent(
        "What is the boiling point of water in plain English?",
        include_celsius=True
    )
    print("Response B:", response_b)
    # A tool is not necessary because the model can answer directly.

    print("\n--- Q5: Correlation Agent ---")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    result = run_agent_cycle(
        messages,
        "Load bike_commute.csv and compute the correlation between avg_traffic_density and avg_speed_kmh."
    )

    print("Final response:", result)

    print("\n--- Q6: ReAct Messages ---")

    # system: instructions governing the agent.
    # user: the question or request.
    # assistant: the model's reasoning and tool requests.
    # tool: the results returned by the functions.

    print(json.dumps(messages, indent=2, default=str))

    print("\n--- Q7: Smolagents Tool Description ---")

    if SMOLAGENTS_AVAILABLE:
        print(compute_correlation.description)

        # smolagents generates the tool description from the function name,
        # type annotations, and docstring. Clear documentation helps it
        # understand when and how to use the tool.

    print("\n--- Q8: ToolCallingAgent vs CodeAgent ---")

    if SMOLAGENTS_AVAILABLE and api_key and not API_DISABLED:

        try:
            model = OpenAIServerModel(
                api_key=api_key,
                model_id="gpt-4o-mini"
            )

            tool_agent = ToolCallingAgent(
                tools=TOOLS,
                model=model,
                max_steps=5
            )

            code_agent = CodeAgent(
                tools=TOOLS,
                model=model,
                additional_authorized_imports=[
                    "pandas",
                    "matplotlib.pyplot"
                ],
                max_steps=5
            )

            prompt = (
                "Load bike_commute.csv. Plot avg_heart_rate "
                "vs duration_min as a scatter plot with green dots."
            )

            response_tool = tool_agent.run(prompt)
            print("ToolCallingAgent:", response_tool)

            response_code = code_agent.run(
                prompt,
                additional_args={"csv_manager": csv_manager}
            )
            print("CodeAgent:", response_code)

            # ToolCallingAgent is limited to its predefined tools.
            # Our plot tool does not accept a color parameter.
            # CodeAgent can generate custom matplotlib code and set green dots.
            # ToolCallingAgent is useful for predictable actions.
            # CodeAgent offers greater flexibility for open-ended tasks.

        except Exception as error:
            print("Agent execution issue:", error)

    print("\n--- Q9: Final Reflection ---")

    # A ToolCallingAgent is a better choice for a task such as checking
    # a customer's order status. It can use a predefined, approved tool
    # with specific inputs and predictable results.
    #
    # One risk of a CodeAgent is that generated code can perform unintended
    # actions, such as modifying or deleting files. A ToolCallingAgent is
    # restricted to the tools explicitly provided by its developer.

    print("Week 7 warmup execution finished.")
