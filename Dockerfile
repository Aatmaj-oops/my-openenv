# ---- Base image ----
FROM python:3.10-slim

# ---- System deps ----
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ---- Working directory ----
WORKDIR /app

# ---- Python dependencies ----
# Copy requirements first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Copy source files ----
COPY app.py .
COPY tasks_easy.json .
COPY tasks_medium.json .
COPY tasks_hard.json .
COPY openenv.yaml .

# ---- Hugging Face Spaces requires the app to run as non-root ----
RUN useradd -m -u 1000 hfuser
USER hfuser

# ---- Expose port (HF Spaces default: 7860) ----
EXPOSE 7860

# ---- Health check ----
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# ---- Launch FastAPI via uvicorn ----
# app:app means: from app.py, load the FastAPI instance named `app`
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
