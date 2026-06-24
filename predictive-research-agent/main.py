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
from google.adk.cli.fast_api import get_fast_api_app
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Set mock credentials context if integration test mode is enabled
if os.environ.get("INTEGRATION_TEST") == "TRUE":
    import google.auth
    from unittest.mock import MagicMock
    from google.auth.credentials import AnonymousCredentials
    
    class MockCredentials(AnonymousCredentials):
        @property
        def quota_project_id(self):
            return "mock-project-id"
            
    google.auth.default = MagicMock(return_value=(MockCredentials(), "mock-project-id"))
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "mock-project-id")
    os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "us-central1")

# Create the FastAPI app for the agent
app = get_fast_api_app(
    agents_dir="app",
    web=True,  # Enable the playground UI web assets
    allow_origins=["*"],
)

# Dynamically locate the frontend directory
frontend_dir = "frontend"
if not os.path.exists(frontend_dir) and os.path.exists("../frontend"):
    frontend_dir = "../frontend"

# Remove the default redirect route for '/' if it exists
app.routes[:] = [r for r in app.routes if getattr(r, "path", None) != "/"]

# Mount the frontend directory static assets
app.mount("/frontend", StaticFiles(directory=frontend_dir), name="frontend")

# Serve the main index page at root '/'
@app.get("/")
async def read_index():
    return FileResponse(os.path.join(frontend_dir, "index.html"))
