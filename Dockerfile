FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir faster-whisper numpy
WORKDIR /app
COPY server.py .
RUN useradd -m -u 1000 user && mkdir -p /app/media && chown -R user /app
USER user
ENV PORT=7860
EXPOSE 7860
CMD ["python", "server.py"]
