# Dockerfile
FROM python:3.10-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

RUN apt-get update && apt-get install -y git gcc
RUN pip install --upgrade pip

# Install runtime deps
COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# Add source
COPY src/ /app/src/
WORKDIR /app/src

ENTRYPOINT ["python"]