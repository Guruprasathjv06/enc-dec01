FROM python:3.12-slim

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY transformer ./transformer
COPY training/__init__.py ./training/__init__.py
COPY training/config.py ./training/config.py
COPY backend ./backend
COPY models/exports ./models/exports

ENV PYTHONPATH=/app
ENV APP_ENV=production
ENV MODEL_EXPORT_DIR=models/exports

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
