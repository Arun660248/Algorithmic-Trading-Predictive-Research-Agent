# Production Dockerfile for mcp_server
FROM python:3.11-slim

# Install uv from the official build image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency definition and lock file
COPY pyproject.toml uv.lock README.md ./

# Synchronize dependencies to build the virtualenv
RUN uv sync --frozen --no-cache

# Copy the server source code
COPY server.py ./

# Set environment to run with the synced virtualenv python
ENV PATH="/app/.venv/bin:$PATH"

# Run as non-root user for security
RUN groupadd -r mcp && useradd -r -g mcp mcp
USER mcp

# Run the server
CMD ["python", "server.py"]
