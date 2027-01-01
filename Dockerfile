FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PORT=8000
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY artreal artreal
COPY config config
COPY static static
COPY examples examples
COPY models/artreal.onnx models/artreal-whole.onnx models/artreal-whole-1.bin models/artreal-whole-2.bin models/
COPY evaluation/results.json evaluation/results.json
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["python", "-m", "artreal.server"]
