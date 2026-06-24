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

import os
from unittest.mock import MagicMock

import google.auth
import google.cloud.logging
import google.genai
from google.auth.credentials import AnonymousCredentials
from google.genai import types


# Subclass AnonymousCredentials to mock quota_project_id correctly
class MockCredentials(AnonymousCredentials):
    @property
    def quota_project_id(self):
        return "mock-project-id"


# Mock google.auth.default to return our mock credentials
google.auth.default = MagicMock(return_value=(MockCredentials(), "mock-project-id"))

# Mock google.cloud.logging.Client to avoid real GCP resource access during tests
google.cloud.logging.Client = MagicMock()

# Set standard environment variables for Vertex AI and SDKs
os.environ["GOOGLE_CLOUD_PROJECT"] = "mock-project-id"
os.environ["GOOGLE_CLOUD_LOCATION"] = "us-central1"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


# Define mock response structure for Gemini
def make_mock_chunk(text):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(parts=[types.Part(text=text)], role="model")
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
        return MockAsyncIterator([make_mock_chunk("Hello from mocked Gemini!")])

    async def generate_content(self, model, contents, config=None, **kwargs):
        return make_mock_chunk("Hello from mocked Gemini!")


class MockAio:
    def __init__(self):
        self.models = MockModelsAsync()


class MockModels:
    def generate_content_stream(self, model, contents, config=None, **kwargs):
        yield make_mock_chunk("Hello from mocked Gemini!")

    def generate_content(self, model, contents, config=None, **kwargs):
        return make_mock_chunk("Hello from mocked Gemini!")


class MockGenAIClient:
    def __init__(self, *args, **kwargs):
        self.models = MockModels()
        self.aio = MockAio()
        self.vertexai = True


# Patch the Client class globally
google.genai.Client = MockGenAIClient
