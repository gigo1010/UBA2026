# docs/COMMANDS.md — Commands, Code Style, Testing Rules

Read this when checking how to run something, writing tests,
or following code style requirements.

---

## Docker Commands

```bash
# Start all services
docker-compose up -d

# Stop all services
docker-compose down

# Restart one service
docker-compose restart kafka

# Check all service statuses
docker-compose ps

# View logs for a service
docker-compose logs -f spark

# Pull the Mistral model into Ollama (run once after first up)
docker-compose exec ollama ollama pull mistral
```

---

## Running Application Code (always via docker exec)

```bash
# Create Kafka topics — Giovanni, run once after first docker-compose up
docker-compose exec app python /app/scripts/kafka_setup.py

# Run the log simulator — Giovanni
docker-compose exec app python /app/scripts/log_generator.py synthetic \
  --users 50 --duration 300 --anomaly-rate 0.05

# Submit a Spark job — Guri
docker-compose exec spark /opt/spark/bin/spark-submit \
  --master local[*] /app/src/processing/spark_pipeline.py

# Start the FastAPI server — Angelica
docker-compose exec app uvicorn src.api.main:app \
  --host 0.0.0.0 --port 8000 --reload

# Test LLM explanation endpoint manually
docker-compose exec app python -c \
  "from src.models.llm_explainer import generate_explanation; \
   print(generate_explanation(['login_success','file_read','net_upload'], 0.87))"
```

---

## Testing

```bash
# Run all tests — Giovanni runs this every morning
docker-compose exec app pytest tests/ -v

# Run tests for one layer
docker-compose exec app pytest tests/test_ingestion/ -v
docker-compose exec app pytest tests/test_processing/ -v
docker-compose exec app pytest tests/test_models/ -v

# Run a single test function
docker-compose exec app pytest \
  tests/test_processing/test_sessionization.py::test_new_session_after_idle_timeout -v

# Run with coverage report
docker-compose exec app pytest tests/ --cov=src --cov-report=term-missing
```

---

## Code Quality

```bash
docker-compose exec app black src/ tests/
docker-compose exec app flake8 src/ tests/ --max-line-length=100
docker-compose exec app isort src/ tests/
```

---

## Code Style Rules

Apply to every file created or edited:

1. **Python 3.10+** — use `match/case`, `X | Y` union types where appropriate
2. **Type hints on every function signature** — no bare `Any` unless unavoidable
3. **Docstrings on every class and public method** — summary + Args + Returns
4. **Line length: 100 characters max**
5. **Import order:** stdlib → third-party → `src.*` — one blank line between groups
6. **No magic numbers** — use named constants or env vars
7. **Logging not print** — `logger = logging.getLogger(__name__)` at top of every module
8. **Never hardcode paths** — use `os.getenv()` or pass as arguments
9. **Never hardcode hostnames** — use env vars with internal/external split
10. **Catch specific exceptions** — never bare `except:` — log before re-raising
11. **Forward slashes in all paths** — use `os.path.join()` or `pathlib.Path`

### Canonical function signature

```python
import logging
from typing import Optional

logger = logging.getLogger(__name__)

def sessionize_events(
    events: list[dict],
    user_id: str,
    idle_timeout_minutes: int = 30
) -> list[dict]:
    """Group a flat list of events into user sessions by idle timeout.

    Args:
        events: Raw event dicts sorted by timestamp ascending.
        user_id: Pseudonymized user identifier.
        idle_timeout_minutes: Inactivity gap that triggers a new session.

    Returns:
        List of session dicts conforming to the Sessionized Event schema.

    Raises:
        ValueError: If events list is empty or not sorted by timestamp.
    """
```

---

## Testing Rules

1. One test file per source module
2. Test names describe behaviour: `test_new_session_starts_after_idle_timeout`
3. Tests must not require running Docker services — mock with `pytest-mock`
4. Use fixtures in `conftest.py` for shared sample data
5. Tests must be deterministic — fix random seeds, mock `datetime.now()`
6. Each acceptance criterion from `Plan_by_stages.pdf` becomes at least one test
7. Giovanni writes and runs all tests — Guri and Angelica describe expected behaviour in chat

---

## requirements.txt Baseline

```
kafka-python==2.0.2
pyspark==3.5.0
torch==2.2.0
torchvision==0.17.0
sdv==1.10.0
ctgan==0.10.0
pymining==0.2
elasticsearch==8.12.0
pyarrow==15.0.0
redis==5.0.0
fastapi==0.110.0
uvicorn==0.29.0
pydantic==2.6.0
shap==0.45.0
requests==2.31.0
mlflow==2.11.0
prometheus-client==0.20.0
pytest==8.1.0
pytest-mock==3.14.0
pytest-cov==5.0.0
black==24.3.0
flake8==7.0.0
isort==5.13.2
```