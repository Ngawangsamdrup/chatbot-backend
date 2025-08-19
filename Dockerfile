# ===== Base image =====
FROM python:3.11-slim

# (No system packages needed now; we removed numpy/scikit-learn/torch)

# ===== Set working directory =====
WORKDIR /app

# ===== Copy and install Python dependencies first (better caching) =====
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ===== Copy application code & resources =====
COPY mainC.py /app/
# Only copy the baked Chroma DB folder (keep this if your repo contains it)
COPY chroma_db /app/chroma_db

# ===== Environment variables =====
ENV PORT=8080
ENV TOKENIZERS_PARALLELISM=false
ENV CHROMA_TELEMETRY_DISABLED=true

# ===== Expose port for local Docker run =====
EXPOSE 8080

# ===== Start the FastAPI app =====
CMD ["sh", "-c", "uvicorn mainC:app --host 0.0.0.0 --port ${PORT}"]