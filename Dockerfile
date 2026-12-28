FROM python:3.12-slim

WORKDIR /app

# CPU-only torch: the server has no GPU, and the default Linux build adds gigabytes of CUDA.
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

# ultralytics pulls in opencv-python, which needs desktop libraries this image lacks.
# Both OpenCV packages share one folder, so remove both and put the headless one back.
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt ultralytics==8.4.265 \
 && pip uninstall -y opencv-python opencv-python-headless \
 && pip install --no-cache-dir --no-deps opencv-python-headless

COPY backend/ backend/
COPY static/ static/
RUN chmod -R a+rX /app  # the app runs as nobody

ENV YOLO_CONFIG_DIR=/tmp YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1
USER nobody
WORKDIR /app/backend
# A camera frame is well under 1 MB; the limit stops anyone sending huge images.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--ws-max-size", "2000000"]
