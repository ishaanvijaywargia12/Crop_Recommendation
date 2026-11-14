# Python 3.9 matches the pinned dependency set the model was trained and tested with.
FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# libgomp1: OpenMP runtime needed by xgboost / scikit-learn on Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py ./
COPY crop_reco ./crop_reco
COPY templates ./templates
COPY static ./static
COPY models ./models

# Render sets $PORT; default 8000 for local runs. MONGO_URI is provided at runtime (forum only).
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 60 'app:create_app()'"]
