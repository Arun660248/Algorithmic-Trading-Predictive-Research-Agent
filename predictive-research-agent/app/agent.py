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


import copy
import logging
from typing import AsyncGenerator
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions.sqlite_session_service import SqliteSessionService

logger = logging.getLogger("quant_agent.resilient_gemini")

from google.genai import Client

def validate_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key or not isinstance(key, str) or not key.strip():
        raise RuntimeError("API Key is missing inside Docker!")
    return key.strip()

@property
def patched_api_client(self) -> Client:
    if not hasattr(self, "_cached_api_client"):
        from google.genai import Client
        api_key = validate_gemini_api_key()
        last_four = api_key[-4:] if len(api_key) >= 4 else api_key
        print(f"Connecting to AI Studio with API Key ending in: {last_four}", flush=True)
        kwargs = {
            'vertexai': False,
            'api_key': api_key,
            'http_options': types.HttpOptions(
                headers=self._tracking_headers(),
                retry_options=self.retry_options,
                base_url=self.base_url,
            )
        }
        self._cached_api_client = Client(**kwargs)
    return self._cached_api_client

@property
def patched_live_api_client(self) -> Client:
    if not hasattr(self, "_cached_live_api_client"):
        from google.genai import Client
        api_key = validate_gemini_api_key()
        last_four = api_key[-4:] if len(api_key) >= 4 else api_key
        print(f"Connecting to AI Studio with API Key ending in: {last_four}", flush=True)
        kwargs = {
            'vertexai': False,
            'api_key': api_key,
            'http_options': types.HttpOptions(
                headers=self._tracking_headers(),
                api_version=self._live_api_version,
                base_url=self.base_url,
            )
        }
        self._cached_live_api_client = Client(**kwargs)
    return self._cached_live_api_client

def is_retryable_exception(e):
    from google.genai.errors import APIError
    if isinstance(e, APIError) and e.code in (429, 503):
        return True
    err_str = str(e).upper()
    if "429" in err_str or "503" in err_str or "RESOURCE_EXHAUSTED" in err_str or "UNAVAILABLE" in err_str:
        return True
    return False

async def patched_generate_content_async(
    self, llm_request: LlmRequest, stream: bool = False
) -> AsyncGenerator[LlmResponse, None]:
    # Failsafe check before attempting to call the API
    api_key = validate_gemini_api_key()
    
    # Multi-tiered fallback chain to avoid free-tier rate limits and 503 errors.
    models_to_try = [
        llm_request.model,
        "gemini-2.5-flash",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "gemini-3.1-flash-lite",
    ]
    seen = set()
    models_to_try = [m for m in models_to_try if m is not None and not (m in seen or seen.add(m))]
    
    from tenacity import AsyncRetrying, stop_after_attempt, wait_exponential, retry_if_exception
    import copy
    
    last_exception = None
    
    for model_name in models_to_try:
        fallback_request = copy.copy(llm_request)
        fallback_request.model = model_name
        
        async def call_and_collect():
            current_key = validate_gemini_api_key()
            last_four = current_key[-4:] if len(current_key) >= 4 else current_key
            print(f"Connecting to AI Studio with API Key ending in: {last_four}", flush=True)
            
            collected = []
            async for response in self._original_generate_content_async(fallback_request, stream):
                collected.append(response)
            return collected

        # Tenacity retry configuration: wait 3 seconds, scale up exponentially, try up to 4 times
        retrier = AsyncRetrying(
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=3, min=3),
            retry=retry_if_exception(is_retryable_exception),
            reraise=True
        )
        
        try:
            print(f"[DIAGNOSTIC] Overhauled retry block: attempting '{model_name}'", flush=True)
            collected_chunks = await retrier(call_and_collect)
            print(f"[DIAGNOSTIC] Model '{model_name}' invocation succeeded.", flush=True)
            for response in collected_chunks:
                yield response
            return  # Success, exit generator
            
        except Exception as e:
            last_exception = e
            print(f"[DIAGNOSTIC] Model '{model_name}' execution failed after retries: {e}", flush=True)
            # Proceed to the next model
            
    # If all models and retries have failed, yield a valid quantitative status warning report to keep the UI active
    print("[DIAGNOSTIC] All fallback models and retries exhausted. Yielding graceful fallback report.", flush=True)
    fallback_text = (
        "### ⚠️ Quant Orchestrator Service Status\n\n"
        "**Status:** Temporary Rate Limit / 503 Service Unavailable\n\n"
        "The primary AI models are experiencing exceptionally high demand. To keep your research session active, "
        "we have captured this status gracefully.\n\n"
        "#### How to permanently resolve this:\n"
        "1. **Set Up Billing:** Go to [Google AI Studio](https://aistudio.google.com/) and click **Set up billing** to transition to the pay-as-you-go tier (which offers high RPM/RPD limits).\n"
        "2. **Quota Reset:** If you are using the free tier, wait for your daily Requests Per Day (RPD) limits to reset.\n"
        "3. **Check Keys:** Verify that your `GEMINI_API_KEY` is active and correct in your `.env` file.\n\n"
        "*Your session states and ARIMA configurations are preserved in `session.db`.*"
    )
    fallback_response = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(text=fallback_text)]
        ),
        partial=False,
        turn_complete=True
    )
    yield fallback_response

# Apply monkeypatches to base Gemini class to cover all registry/runtime instances
Gemini.api_client = patched_api_client
Gemini._live_api_client = patched_live_api_client
Gemini._original_generate_content_async = Gemini.generate_content_async
Gemini.generate_content_async = patched_generate_content_async


# Standard ADK local SQLite checkpointer/session service
session_service = SqliteSessionService(db_path="session.db")

root_agent = Agent(
    name="lead_quant_orchestrator",
    model=Gemini(
        model="gemini-2.5-flash",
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
