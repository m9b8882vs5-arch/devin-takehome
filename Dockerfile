FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer caching)
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

# Copy entry points and the demo database (real run results)
COPY devin_demo.py ./
COPY devin_demo.db ./

EXPOSE 5000

# Default: serve the dashboard against the bundled real-run database
CMD ["python", "-m", "agent_orchestrator.dashboard.server", "--db", "devin_demo.db", "--host", "0.0.0.0"]