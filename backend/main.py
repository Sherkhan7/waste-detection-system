import time
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

from bins import BINS
from detector import MODELS, Detector, load_detectors

app = FastAPI(title="Waste Detection API")
detectors = load_detectors()
DEFAULT = next(iter(detectors))
STATIC = Path(__file__).parent.parent / "static"


def pick(model: str | None) -> Detector:
    """Only loaded models can be chosen; anything else gets the default."""
    return detectors.get(model, detectors[DEFAULT])


class Static(StaticFiles):
    """Makes browsers check for newer files on every visit, so a deploy shows up at once."""
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": detectors[DEFAULT].mode}


@app.get("/api/bins")
def bins():
    return BINS


@app.get("/api/models")
def models():
    return {"default": DEFAULT, "models": [{"id": m, "name": MODELS.get(m, m)} for m in detectors]}


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), model: str | None = None):
    return {"detections": pick(model).detect(await file.read())}


@app.websocket("/ws/detect")
async def ws_detect(ws: WebSocket, model: str | None = None):
    """Client sends binary JPEG frames; server replies with JSON detections per frame."""
    detector = pick(model)
    await ws.accept()
    try:
        while True:
            frame = await ws.receive_bytes()
            t0 = time.perf_counter()
            detections = detector.detect(frame)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            await ws.send_json({"detections": detections, "ms": ms})
    except WebSocketDisconnect:
        pass


@app.get("/")
def root():
    return RedirectResponse("static/gamified/index.html")  # relative, so it works under /waste/ too


app.mount("/static", Static(directory=STATIC), name="static")
