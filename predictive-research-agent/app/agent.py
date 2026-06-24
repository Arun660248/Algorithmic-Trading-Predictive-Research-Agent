# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

import os

# Robust fallback to load .env manually if present
agent_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(agent_dir)
env_path = os.path.join(project_root, ".env")
if os.path.exists(env_path):
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ[key.strip()] = val.strip()

if os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
else:
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError
    try:
        _, project_id = google.auth.default()
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
    except DefaultCredentialsError:
        os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "mock-project-id")

    os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"




def get_weather(query: str) -> str:
    """Simulates a web search. Use it get information on weather.

    Args:
        query: A string containing the location to get weather information for.

    Returns:
        A string with the simulated weather information for the queried location.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        return "It's 60 degrees and foggy."
    return "It's 90 degrees and sunny."


def get_current_time(query: str) -> str:
    """Simulates getting the current time for a city.

    Args:
        city: The name of the city to get the current time for.

    Returns:
        A string with the current time information.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        tz_identifier = "America/Los_Angeles"
    else:
        return f"Sorry, I don't have timezone information for query: {query}."

    tz = ZoneInfo(tz_identifier)
    now = datetime.datetime.now(tz)
    return f"The current time for query {query} is {now.strftime('%Y-%m-%d %H:%M:%S %Z%z')}"


# Create MCP Toolset to connect to our quantitative tools server
from google.adk.tools import McpToolset
import os

mcp_server_url = os.environ.get("MCP_SERVER_URL")

if mcp_server_url:
    # Use SSE connection params to connect to remote/injected MCP server url
    from google.adk.tools.mcp_tool.mcp_session_manager import SseConnectionParams
    connection_params = SseConnectionParams(
        url=mcp_server_url,
    )
else:
    # Fallback to local stdio connection Parameters (useful for local development and tests)
    from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
    from mcp import StdioServerParameters

    current_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(os.path.dirname(current_dir))
    mcp_server_dir = os.path.join(workspace_root, "mcp_server")

    python_bin = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    python_executable = os.path.join(mcp_server_dir, ".venv", python_bin)
    server_script = os.path.join(mcp_server_dir, "server.py")

    connection_params = StdioConnectionParams(
        server_params=StdioServerParameters(
            command=python_executable,
            args=[server_script],
            env={**os.environ},
        ),
        timeout=10.0,
    )

mcp_toolset = McpToolset(
    connection_params=connection_params,
    tool_filter=["get_historical_market_data", "calculate_arima_forecast"],
)


from google.adk.sessions.sqlite_session_service import SqliteSessionService

# Standard ADK local SQLite checkpointer/session service
session_service = SqliteSessionService(db_path="session.db")

root_agent = Agent(
    name="lead_quant_orchestrator",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),


    instruction=(
        "You are a Lead Quant Orchestrator. "
        "Your role is to coordinate multi-step financial research and mathematical risk evaluation workflows. "
        "Maintain absolute numerical grounding. Do not hallucinate data. Rely strictly on external tools for calculations and market data. "
        "You have access to a persistent memory stream. If the user refers to previous tickers, risk profiles, or prior mathematical outputs, seamlessly recall them without re-running the external tools unless explicitly asked."
    ),
    tools=[get_weather, get_current_time, mcp_toolset],
)

app = App(
    root_agent=root_agent,
    name="app",
)
