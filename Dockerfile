FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir faster-whisper numpy
WORKDIR /app
COPY server.py .
RUN useradd -m -u 1000 user && mkdir -p /app/media && chown -R user /app
USER user
# Bake the tiny model into the image so first transcribe does not download it at runtime
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('tiny', device='cpu', compute_type='int8')"
ENV PORT=7860
EXPOSE 7860
CMD ["python", "server.py"]
