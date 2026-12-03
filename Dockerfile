# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY bridge.py config.py duplex.py echo.py realtime.py ./
USER 1000:1000
RUN --network=none --mount=type=bind,source=test_bridge.py,target=/app/test_bridge.py python -m unittest -v

ENTRYPOINT ["python", "bridge.py"]