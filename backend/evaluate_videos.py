"""Run the trained model on the recorded validation clips.

The true class is taken from the file name: glass_01.mp4, paper_02.mov, can_01.mp4, plastic_03.mp4

    python evaluate_videos.py --videos ../videos --out ../results
"""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from detector import CONF, WEIGHTS, pick_device

CLASSES = ("glass", "paper", "can", "plastic")
EXT = {".mp4", ".mov", ".avi", ".m4v"}


def run_clip(model, path, out_dir, conf, device):
    truth = path.stem.split("_")[0].lower()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    votes, frames, correct, times, writer = Counter(), 0, 0, [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        res = model.predict(frame, conf=conf, device=device, verbose=False)[0]
        times.append((time.perf_counter() - t0) * 1000)
        frames += 1
        if len(res.boxes):
            best = int(res.boxes.conf.argmax())
            label = res.names[int(res.boxes.cls[best])]
            votes[label] += float(res.boxes.conf[best])
            correct += label == truth
        img = res.plot()
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / f"{path.stem}_result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(img)
    cap.release()
    if writer:
        writer.release()
    if not frames:
        raise SystemExit(f"Could not read {path.name}")
    predicted = votes.most_common(1)[0][0] if votes else "none"
    ms = float(np.median(times))
    return {"clip": path.name, "true": truth, "predicted": predicted, "correct": predicted == truth,
            "frames": frames, "frames_correct_pct": round(100 * correct / frames, 1),
            "camera_fps": round(fps, 1), "model_ms": round(ms, 1), "model_fps": round(1000 / ms, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, default=Path("../videos"))
    ap.add_argument("--out", type=Path, default=Path("../results"))
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--conf", type=float, default=CONF)
    a = ap.parse_args()

    clips = sorted(p for p in a.videos.iterdir() if p.suffix.lower() in EXT)
    bad = [p.name for p in clips if p.stem.split("_")[0].lower() not in CLASSES]
    if not clips or bad:
        raise SystemExit(f"Name clips like glass_01.mp4. Problem files: {bad or 'no clips found'}")
    a.out.mkdir(parents=True, exist_ok=True)
    model, device = YOLO(a.weights), pick_device()
    model.predict(np.zeros((480, 640, 3), np.uint8), device=device, verbose=False)  # warm-up

    rows = [run_clip(model, p, a.out, a.conf, device) for p in clips]
    with open(a.out / "video_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{'OK   ' if r['correct'] else 'WRONG'} {r['clip']:<18} -> {r['predicted']:<8} "
              f"{r['frames_correct_pct']:>5}% of frames, {r['model_fps']} FPS")
    print(f"\n{sum(r['correct'] for r in rows)} of {len(rows)} clips correct, device: {device}")


if __name__ == "__main__":
    main()
