FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py segment.py yolo11n.onnx mobilesam_encoder_v0.2.0.onnx mobilesam_box_decoder_v0.2.0.onnx ./
ENV CONF=0.25 THREADS=0 SAM_THREADS=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
