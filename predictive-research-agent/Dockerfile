# Production Dockerfile for orchestrator
FROM python:3.11-slim

# Install uv from the official build image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency definition and lock file
COPY pyproject.toml uv.lock ./

# Synchronize dependencies to build the virtualenv
RUN uv sync --frozen --no-cache

# Copy the server source code, agent application, and frontend static assets
COPY app/ ./app/
COPY main.py ./
COPY frontend/ ./frontend/

# Set environment to run with the synced virtualenv python
ENV PATH="/app/.venv/bin:$PATH"
ENV GEMINI_API_KEY=""

# Run as non-root user for security
RUN groupadd -r agent && useradd -r -g agent agent
USER agent

# Run the FastAPI app via Uvicorn on port 8080 (standard for Cloud Run)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
