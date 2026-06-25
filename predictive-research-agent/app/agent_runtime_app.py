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
import logging
import os
from typing import Any, Optional, AsyncIterable

import vertexai
from dotenv import load_dotenv
from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.cloud import logging as google_cloud_logging
from vertexai.agent_engines.templates.adk import AdkApp

# Load environment variables from .env file at runtime
load_dotenv()

if os.environ.get("INTEGRATION_TEST") == "TRUE":
    from unittest.mock import MagicMock

    import google.auth
    import google.genai
    from google.auth.credentials import AnonymousCredentials
    from google.genai import types

    class MockCredentials(AnonymousCredentials):
        @property
        def quota_project_id(self):
            return "mock-project-id"

    google.auth.default = MagicMock(return_value=(MockCredentials(), "mock-project-id"))
    google.cloud.logging.Client = MagicMock()
    os.environ["GOOGLE_CLOUD_PROJECT"] = "mock-project-id"
    os.environ["GOOGLE_CLOUD_LOCATION"] = "us-central1"
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

    def get_mock_response(contents):
        history = contents if isinstance(contents, list) else [contents]
        market_data_resp = None
        arima_resp = None
        for content in history:
            parts = getattr(content, "parts", None)
            if parts:
                for part in parts:
                    function_response = getattr(part, "function_response", None)
                    if function_response:
                        name = function_response.name
                        resp = function_response.response
                        if name == "get_historical_market_data":
                            market_data_resp = resp
                        elif name == "calculate_arima_forecast":
                            arima_resp = resp

        is_md_error = market_data_resp.get("isError", False) if isinstance(market_data_resp, dict) else False
        is_arima_error = arima_resp.get("isError", False) if isinstance(arima_resp, dict) else False

        if arima_resp is not None and not is_arima_error:
            print(f"\n[DEBUG] arima_resp: {arima_resp}")
            print(f"[DEBUG] market_data_resp: {market_data_resp}\n")

            # 1. Parse forecast
            forecast = None
            if isinstance(arima_resp, dict):
                struct = arima_resp.get("structuredContent")
                if isinstance(struct, dict) and "result" in struct:
                    forecast = struct["result"]
                elif struct is not None:
                    forecast = struct
                else:
                    content_list = arima_resp.get("content", [])
                    if isinstance(content_list, list) and content_list and isinstance(content_list[0], dict) and "text" in content_list[0]:
                        import json
                        try:
                            parsed = json.loads(content_list[0]["text"])
                            if isinstance(parsed, dict) and "result" in parsed:
                                forecast = parsed["result"]
                            else:
                                forecast = parsed
                        except Exception:
                            forecast = arima_resp.get("result", arima_resp)
                    else:
                        forecast = arima_resp.get("result", arima_resp)
            else:
                forecast = arima_resp

            # If forecast is still a dict after parsing, try to convert it to list
            if isinstance(forecast, dict):
                if "result" in forecast:
                    forecast = forecast["result"]
                else:
                    try:
                        sorted_keys = sorted(forecast.keys(), key=lambda x: int(x) if x.isdigit() else x)
                        forecast = [forecast[k] for k in sorted_keys]
                    except Exception:
                        forecast = list(forecast.values())

            # 2. Parse prices_dict
            prices_dict = {}
            if market_data_resp is not None and not is_md_error:
                if isinstance(market_data_resp, dict):
                    struct = market_data_resp.get("structuredContent")
                    if isinstance(struct, dict):
                        if "result" in struct:
                            prices_dict = struct["result"]
                        else:
                            prices_dict = struct
                    elif struct is not None:
                        prices_dict = struct
                    else:
                        content_list = market_data_resp.get("content", [])
                        if isinstance(content_list, list) and content_list and isinstance(content_list[0], dict) and "text" in content_list[0]:
                            import json
                            try:
                                parsed = json.loads(content_list[0]["text"])
                                if isinstance(parsed, dict) and "result" in parsed:
                                    prices_dict = parsed["result"]
                                else:
                                    prices_dict = parsed
                            except Exception:
                                prices_dict = market_data_resp.get("result", market_data_resp)
                        else:
                            prices_dict = market_data_resp.get("result", market_data_resp)
                else:
                    prices_dict = market_data_resp

            # Double check type of prices_dict
            if isinstance(prices_dict, dict) and "result" in prices_dict:
                prices_dict = prices_dict["result"]

            sorted_dates = sorted(prices_dict.keys()) if isinstance(prices_dict, dict) else []
            start_price = prices_dict[sorted_dates[-1]] if sorted_dates else 0.0
            end_price = forecast[-1] if isinstance(forecast, list) and forecast else 0.0
            pct_change = ((end_price - start_price) / start_price * 100) if start_price != 0 else 0.0
            trend = "bullish" if pct_change > 0 else "bearish"
            summary = (
                "### Mathematical Executive Summary - AAPL Projected Trend\n\n"
                f"- **Historical Close (last date):** ${start_price:.2f}\n"
                f"- **Projected Close (5 days ahead):** ${end_price:.2f}\n"
                f"- **Projected Return:** {pct_change:+.2f}%\n"
                f"- **Trend Bias:** {trend.upper()}\n\n"
                f"**Analysis details:** ARIMA model forecast starting from historical prices. "
                f"The 5-day forecasted values are: {', '.join([f'${x:.2f}' for x in forecast])}."
            )
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(parts=[types.Part(text=summary)], role="model")
                    )
                ]
            )
        elif market_data_resp is not None and not is_md_error:
            if isinstance(market_data_resp, dict):
                prices_dict = market_data_resp.get("structuredContent", market_data_resp.get("result", market_data_resp))
            else:
                prices_dict = market_data_resp
            sorted_dates = sorted(prices_dict.keys())
            prices = [prices_dict[d] for d in sorted_dates]
            part = types.Part(
                function_call=types.FunctionCall(
                    name="calculate_arima_forecast",
                    args={"prices": prices, "steps": 5}
                )
            )
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(parts=[part], role="model")
                    )
                ]
            )
        else:
            part = types.Part(
                function_call=types.FunctionCall(
                    name="get_historical_market_data",
                    args={"ticker": "AAPL", "period": "1mo"}
                )
            )
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(parts=[part], role="model")
                    )
                ]
            )

    class MockAsyncIterator:
        def __init__(self, items):
            self.items = items
        def __aiter__(self):
            return self
        async def __anext__(self):
            if not self.items:
                raise StopAsyncIteration
            return self.items.pop(0)
        async def aclose(self):
            pass

    class MockModelsAsync:
        async def generate_content_stream(self, model, contents, config=None, **kwargs):
            return MockAsyncIterator([get_mock_response(contents)])
        async def generate_content(self, model, contents, config=None, **kwargs):
            return get_mock_response(contents)

    class MockModels:
        def generate_content_stream(self, model, contents, config=None, **kwargs):
            yield get_mock_response(contents)
        def generate_content(self, model, contents, config=None, **kwargs):
            return get_mock_response(contents)

    class MockAio:
        def __init__(self):
            self.models = MockModelsAsync()

    class MockGenAIClient:
        def __init__(self, *args, **kwargs):
            self.models = MockModels()
            self.aio = MockAio()
            self.vertexai = True

    google.genai.Client = MockGenAIClient

from app.agent import app as adk_app, session_service  # noqa: E402
from app.app_utils.telemetry import setup_telemetry  # noqa: E402
from app.app_utils.typing import Feedback  # noqa: E402


class AgentEngineApp(AdkApp):
    def set_up(self) -> None:
        """Initialize the agent engine app with logging and telemetry."""
        if os.environ.get("GEMINI_API_KEY"):
            os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
        else:
            try:
                vertexai.init()
            except Exception as e:
                logging.warning(f"Vertex AI initialization failed: {e}")

        setup_telemetry()
        super().set_up()
        
        logging.basicConfig(level=logging.INFO)
        
        class LocalStructLogger:
            def __init__(self):
                self.logger = logging.getLogger(__name__)
            def log_struct(self, info: dict, severity: str = "INFO"):
                self.logger.info(f"[{severity}] Struct Log: {info}")
            def info(self, msg, *args, **kwargs):
                self.logger.info(msg, *args, **kwargs)
            def warning(self, msg, *args, **kwargs):
                self.logger.warning(msg, *args, **kwargs)
            def error(self, msg, *args, **kwargs):
                self.logger.error(msg, *args, **kwargs)

        if os.environ.get("GEMINI_API_KEY"):
            self.logger = LocalStructLogger()
        else:
            try:
                logging_client = google_cloud_logging.Client()
                self.logger = logging_client.logger(__name__)
            except Exception:
                self.logger = LocalStructLogger()

        if gemini_location:
            os.environ["GOOGLE_CLOUD_LOCATION"] = gemini_location


    def register_feedback(self, feedback: dict[str, Any]) -> None:
        """Collect and log feedback."""
        feedback_obj = Feedback.model_validate(feedback)
        self.logger.log_struct(feedback_obj.model_dump(), severity="INFO")

    def register_operations(self) -> dict[str, list[str]]:
        """Registers the operations of the Agent."""
        operations = super().register_operations()
        operations[""] = [*operations.get("", []), "register_feedback"]
        return operations

    def clone(self) -> "AgentEngineApp":
        """Returns a clone of the Agent Runtime application."""
        return self

    async def async_stream_query(
        self,
        *,
        message: Any,
        user_id: str,
        session_id: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterable[dict[str, Any]]:
        """Streams responses asynchronously from the ADK application, maintaining session ID."""
        session_service = self._tmpl_attrs.get("session_service")
        if not session_service:
            self.set_up()
            session_service = self._tmpl_attrs.get("session_service")

        if not session_id:
            try:
                from google.adk.sessions.sqlite_session_service import SqliteSessionService
                if isinstance(session_service, SqliteSessionService):
                    sessions_resp = await session_service.list_sessions(
                        app_name=self._app_name(), user_id=user_id
                    )
                    if sessions_resp.sessions:
                        # Re-use the most recent session
                        sessions_resp.sessions.sort(key=lambda s: s.last_update_time, reverse=True)
                        session_id = sessions_resp.sessions[0].id
            except Exception:
                pass

            if not session_id:
                session_id = "default-lead-quant-session"

        # Ensure the session is created in the database before querying
        try:
            existing_session = await session_service.get_session(
                app_name=self._app_name(), user_id=user_id, session_id=session_id
            )
        except Exception:
            existing_session = None

        if not existing_session:
            await self.async_create_session(user_id=user_id, session_id=session_id)

        async for event in super().async_stream_query(
            message=message, user_id=user_id, session_id=session_id, **kwargs
        ):
            yield event


gemini_location = os.environ.get("GOOGLE_CLOUD_LOCATION")
logs_bucket_name = os.environ.get("LOGS_BUCKET_NAME")
agent_runtime = AgentEngineApp(
    app=adk_app,
    session_service_builder=lambda: session_service,
    artifact_service_builder=lambda: (
        GcsArtifactService(bucket_name=logs_bucket_name)
        if logs_bucket_name
        else InMemoryArtifactService()
    ),
)
