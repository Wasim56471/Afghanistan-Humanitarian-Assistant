# Hugging Face Space (Docker SDK) — Afghanistan Humanitarian Data Assistant
FROM python:3.11-slim

# System deps sometimes needed by pandas/openpyxl wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

# HF Spaces run as a non-root user with UID 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR /home/user/app

# Install Python deps first (better layer caching)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the app + data (embeddings, datasets, PDFs) into the image
COPY --chown=user . .

# HF Spaces expect the app on port 7860
EXPOSE 7860

# Single worker (one in-memory copy of the 682 MB embeddings), threaded for concurrency.
# Long timeout because report generation can take 1-2 minutes.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", \
     "--timeout", "600", "app:app"]
