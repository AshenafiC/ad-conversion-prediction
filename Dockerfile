FROM python:3.12-slim
RUN apt-get update && apt-get install -y libgomp1
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/api.py src/
COPY model/ model/
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]