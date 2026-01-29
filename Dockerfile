# Dockerfile for SageMaker Review Classifier
# Build a custom container for deployment

FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_NAME=all-MiniLM-L6-v2 \
    DEFAULT_THRESHOLD=0.34

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /opt/ml/code

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
    sentence-transformers \
    transformers \
    numpy

# Pre-download the model during build (faster cold starts)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application code
COPY inference.py .
COPY config.py .

# Create model directory
RUN mkdir -p /opt/ml/model

# Expose port for SageMaker
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8080/ping || exit 1

# Default command - will be overridden by SageMaker
ENTRYPOINT ["python", "-c", "from inference import *; print('Container ready')"]
