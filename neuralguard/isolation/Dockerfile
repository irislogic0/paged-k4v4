FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY k4v4_attention/ ./k4v4_attention/
COPY neuralguard/ ./neuralguard/

RUN pip install --no-cache-dir -e .

# Uruchamiamy agenta jako nieuprzywilejowanego użytkownika (nigdy jako root)
RUN useradd -m neuralagent
USER neuralagent

CMD ["python3", "-m", "pytest", "tests/test_neuralguard.py"]
