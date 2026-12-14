FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y libglib2.0-0
# сборка torch только для CPU: видеокарта отдана vLLM
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY scripts ./scripts
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
