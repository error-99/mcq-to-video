FROM python:3.11-slim

# FFmpeg + FFprobe for rendering, Noto fonts for Bengali/Unicode text
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

CMD ["sh", "-c", "exec uvicorn render_server:app --host 0.0.0.0 --port ${PORT:-8000}"]
