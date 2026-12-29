"""Pluggable detector. Uses Ultralytics YOLO if weights exist, otherwise a demo stub."""
import os
import random
from pathlib import Path

import cv2
import numpy as np

from bins import resolve

WEIGHTS = Path(os.getenv("WEIGHTS", Path(__file__).parent / "weights" / "yolo26s_mix.pt"))  # the default model
# Models offered in the page menu, from the same folder as WEIGHTS. Missing files are skipped.
MODELS = {"yolo26s_mix": "Final (YOLO26s mix)", "yolo26n": "Fast (YOLO26n)", "yolo26s": "Accurate (YOLO26s)",
          "yolo26s_v3": "Accurate (YOLO26s v3)"}
CONF = float(os.getenv("CONF", "0.5"))


def pick_device() -> str:
    """DEVICE env var if set, otherwise CUDA, Apple GPU (mps) or CPU."""
    if os.getenv("DEVICE"):
        return os.environ["DEVICE"]
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Detector:
    def __init__(self, weights: Path = WEIGHTS):
        self.model = None
        self.mode = "demo"
        if weights.exists():
            from ultralytics import YOLO  # imported lazily so demo mode needs no torch
            self.model = YOLO(str(weights))
            self.device = pick_device()
            self.model.predict(np.zeros((480, 640, 3), np.uint8), device=self.device, verbose=False)  # warm-up
            self.mode = "yolo"

    def detect(self, jpeg: bytes) -> list[dict]:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return []
        h, w = img.shape[:2]
        if self.model is None:
            return self._demo()
        out = []
        res = self.model.predict(img, conf=CONF, device=self.device, verbose=False)[0]
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            label = res.names[int(b.cls)]
            out.append({
                "label": label,
                "confidence": round(float(b.conf), 3),
                "box": [x1 / w, y1 / h, x2 / w, y2 / h],  # normalised 0..1
                **resolve(label),
            })
        return sorted(out, key=lambda d: -d["confidence"])  # most confident first

    @staticmethod
    def _demo() -> list[dict]:
        """Fake detections so the UI can be developed without a trained model."""
        label = random.choice(["plastic", "paper", "glass", "can"])
        x, y = random.uniform(0.2, 0.5), random.uniform(0.2, 0.5)
        return [{"label": label, "confidence": round(random.uniform(0.6, 0.95), 3),
                 "box": [x, y, x + 0.25, y + 0.3], **resolve(label)}]


def load_detectors() -> dict[str, Detector]:
    """One detector per available model, the default first. Without any weights: the demo stub."""
    paths = dict.fromkeys([WEIGHTS, *(WEIGHTS.parent / f"{m}.pt" for m in MODELS)])
    return {p.stem: Detector(p) for p in [p for p in paths if p.exists()] or [WEIGHTS]}
