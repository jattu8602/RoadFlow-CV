FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 MODEL_CHECKPOINT=/app/models/vehicles.pt OMP_NUM_THREADS=2 PORT=8080
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY roadflow/ roadflow/
COPY models/vehicles.pt models/vehicles.pt
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn roadflow.api:app --host 0.0.0.0 --port \"${PORT}\""]
