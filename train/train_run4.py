"""EEE 517 project, fourth run: teach YOLO26s to find items in rooms and near people.

The third model ignored rooms, but also most items in them. New training images:
1. Single waste items are cut out of the training photos (GrabCut) and pasted into the COCO photos of
   people and rooms, sometimes partly covered, like an item in a hand.
2. COCO photos with drinking glasses are added as glass (other bottles, cups and bowls are greyed out).
Items and backgrounds for training, validation and test come from the same splits as before.

    python train_run4.py            # builds the images, quick check, about 50 minutes of training, comparison
    python train_run4.py --resume   # after an interruption
"""
import argparse
import csv
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN3 = HERE.parent / "run3"
OLD = RUN3 / "work/waste4_run3"
DATA = HERE / "work/waste4_run4"
RUNS = HERE / "runs"
CLASSES = ["glass", "paper", "can", "plastic"]


def boxes_of(label):
    return [(int(float(v[0])), *map(float, v[1:])) for v in (x.split() for x in label.read_text().splitlines())]


def image_of(label):
    return next((Path(str(label.parent).replace("/labels/", "/images/"))).glob(label.stem + ".*"))


def cutout(im, box):
    """The item with a transparent background, or None if the cut looks wrong."""
    H, W = im.shape[:2]
    _, x, y, w, h = box
    x1, y1 = max(1, int((x - w / 2) * W)), max(1, int((y - h / 2) * H))
    x2, y2 = min(W - 2, int((x + w / 2) * W)), min(H - 2, int((y + h / 2) * H))
    if x2 - x1 < 40 or y2 - y1 < 40:
        return None
    mask = np.zeros((H, W), np.uint8)
    try:
        cv2.grabCut(im, mask, (x1, y1, x2 - x1, y2 - y1), np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    a = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)[y1:y2, x1:x2]
    a = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((5, 5)))
    _, parts, stats, _ = cv2.connectedComponentsWithStats(a)
    if len(stats) < 2:
        return None
    a = np.where(parts == 1 + int(stats[1:, 4].argmax()), 255, 0).astype(np.uint8)
    if not 0.35 < (a > 0).mean() < 0.97:
        return None
    return np.dstack([im[y1:y2, x1:x2], cv2.GaussianBlur(a, (5, 5), 0)])


def paste(bg, item, cls, rng):
    """The picture and the normalised box of the pasted item, or None."""
    H, W = bg.shape[:2]
    s = rng.uniform(0.25, 0.85) * min(H, W) / max(item.shape[:2])
    it = cv2.resize(item, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        it = it[:, ::-1]
    h, w = it.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-25, 25), 1)
    c, n = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * n + w * c), int(h * c + w * n)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    it = cv2.warpAffine(it, M, (nw, nh))
    ys, xs = np.where(it[..., 3] > 100)
    if len(ys) < 100:
        return None
    it = it[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = it.shape[:2]
    if h >= H or w >= W:
        return None
    x, y = rng.randint(0, W - w), rng.randint(0, H - h)
    alpha = it[..., 3:4] / 255.0
    if cls == 0 and rng.random() < 0.6:               # clear glass lets the background through
        alpha = alpha * rng.uniform(0.55, 0.9)
    out = bg.copy()
    old = out[y:y + h, x:x + w].copy()
    new = (alpha * np.clip(it[..., :3] * rng.uniform(0.6, 1.1), 0, 255) + (1 - alpha) * old).astype(np.uint8)
    if rng.random() < 0.4:                            # partly covered, like by a hand
        ch, cw = int(h * rng.uniform(0.15, 0.35)), int(w * rng.uniform(0.4, 1.0))
        cy, cx = rng.randint(0, h - ch), rng.randint(0, w - cw)
        cover = np.zeros((h, w), np.uint8)
        cv2.ellipse(cover, (cx + cw // 2, cy + ch // 2), (max(cw // 2, 1), max(ch // 2, 1)), rng.uniform(-20, 20), 0, 360, 255, -1)
        tone = np.array(rng.choice([(110, 140, 200), (80, 110, 170), (50, 75, 130), (140, 170, 220)])) * rng.uniform(0.8, 1.1)
        new[cover > 0] = np.clip(tone + np.random.normal(0, 6, (int((cover > 0).sum()), 3)), 0, 255)
    out[y:y + h, x:x + w] = new
    if rng.random() < 0.3:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out, (cls, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H)


def make_pasted(split, wanted, rng):
    """Pastes items of one split into the background photos of the same split."""
    backgrounds = sorted((RUN3 / "coco" / split).glob("*.jpg"))
    pool = {c: [] for c in range(4)}
    for l in sorted((OLD / "labels" / split).glob("*.txt")):
        b = boxes_of(l)
        if 1 <= len(b) <= 2 and b[0][3] * b[0][4] < 0.9:
            pool[b[0][0]].append((l, b[0]))
    done, i = Counter(), 0
    for c, n in wanted.items():
        rng.shuffle(pool[c])
        items = []
        for l, b in pool[c]:
            if len(items) >= max(25, n // 2):
                break
            it = cutout(cv2.imread(str(image_of(l))), b)
            if it is not None:
                items.append(it)
        tries = 0
        while done[c] < n and tries < 4 * n:
            r = paste(cv2.imread(str(backgrounds[rng.randrange(len(backgrounds)) if split == "train" else i % len(backgrounds)])),
                      items[tries % len(items)], c, rng)
            tries += 1
            if r is None:
                continue
            name = f"paste_{i:05d}"
            cv2.imwrite(str(DATA / "images" / split / f"{name}.jpg"), r[0], [cv2.IMWRITE_JPEG_QUALITY, 88])
            (DATA / "labels" / split / f"{name}.txt").write_text(" ".join(map(str, r[1])))
            done[c] += 1
            i += 1
        print(split, CLASSES[c], len(items), "cut-out items,", done[c], "pictures", flush=True)


def build(small):
    if (DATA / "ready").exists():
        return
    shutil.rmtree(DATA, ignore_errors=True)
    for d in ("images", "labels"):
        for s in ("train", "val", "test"):
            (DATA / d / s).mkdir(parents=True)
    rng = random.Random(42)
    np.random.seed(42)
    k = 0.1 if small else 1

    def copy(split, labels):
        for l in labels:
            im = image_of(l)
            shutil.copy(im, DATA / "images" / split / im.name)
            shutil.copy(l, DATA / "labels" / split / l.name)

    train = {"waste": [], "food": [], "room": []}
    for l in sorted((OLD / "labels/train").glob("*.txt")):
        train["room" if l.stem.startswith("coco_") else "waste" if l.stat().st_size else "food"].append(l)
    for group, n in (("waste", 1300), ("food", 120), ("room", 350)):
        copy("train", rng.sample(train[group], int(n * k)))
    val = sorted((OLD / "labels/val").glob("*.txt"))
    copy("val", rng.sample([l for l in val if not l.stem.startswith("coco_")], int(200 * k)) + [l for l in val if l.stem.startswith("coco_")][:int(100 * k)])
    for l in sorted((HERE / "wine").glob("*.txt")):
        shutil.copy(l, DATA / "labels/train" / l.name)
        shutil.copy(l.with_suffix(".jpg"), DATA / "images/train" / (l.stem + ".jpg"))
    make_pasted("train", {0: int(450 * k), 1: int(270 * k), 2: int(350 * k), 3: int(380 * k)}, rng)
    make_pasted("val", {c: max(3, int(35 * k)) for c in range(4)}, rng)
    make_pasted("test", {c: max(3, int(30 * k)) for c in range(4)}, rng)
    (DATA / "data.yaml").write_text(f"path: {DATA}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: {CLASSES}\n")
    (DATA / "ready").touch()


def compare(models, device):
    """All models on the original test set, pasted items, food and photos of people and rooms."""
    single, food = [], []
    for l in sorted((OLD / "labels/test").glob("*.txt")):
        b = boxes_of(l)
        if len(b) == 1:
            single.append((image_of(l), b[0][0]))
        elif not b:
            food.append(image_of(l))
    pasted = [(image_of(l), boxes_of(l)[0][0]) for l in sorted((DATA / "labels/test").glob("*.txt"))]
    rooms = sorted((RUN3 / "coco/test").glob("*.jpg"))
    rows = [["model", "conf", "mAP50", "mAP50-95", *(f"single {c}" for c in CLASSES), *(f"in room {c}" for c in CLASSES), "false: food", "false: rooms"]]
    for name, weights in models.items():
        m = YOLO(str(weights))
        v = m.val(data=str(OLD / "data.yaml"), split="test", device=device, plots=False, verbose=False, project=str(RUNS), name=f"{name}_on_test", exist_ok=True)

        def look(files):
            out = []
            for f in files:
                b = m.predict(str(f), conf=0.25, device=device, verbose=False)[0].boxes
                out.append(max(((float(s), int(c)) for s, c in zip(b.conf, b.cls)), default=(0, None)))
            return out
        res = {"s": look([f for f, _ in single]), "p": look([f for f, _ in pasted]), "f": look(food), "r": look(rooms)}
        for conf in (0.25, 0.4):
            def right(key, truth):
                return [f"{sum(s >= conf and p == t == c for (s, p), (_, t) in zip(res[key], truth))} of {sum(t == c for _, t in truth)}" for c in range(4)]
            rows.append([name, conf, round(float(v.box.map50), 3), round(float(v.box.map), 3), *right("s", single), *right("p", pasted),
                         *(f"{sum(s >= conf for s, _ in res[key])} of {len(res[key])}" for key in ("f", "r"))])
            print("  ".join(map(str, rows[-1])), flush=True)
    with open(HERE / "results.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=0.8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--small", action="store_true", help="tiny data set, only to test the script")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    weights = REPO / "backend/weights"
    build(a.small)
    if a.resume:
        YOLO(str(RUNS / "yolo26s_v4/weights/last.pt")).train(resume=True)
    else:
        common = dict(data=str(DATA / "data.yaml"), imgsz=a.imgsz, batch=a.batch, device=a.device, workers=4, optimizer="AdamW",
                      lr0=0.0004, warmup_epochs=0.5, mosaic=0.4, close_mosaic=4, seed=42, project=str(RUNS), exist_ok=True)
        print("\n=== QUICK CHECK ===", flush=True)
        YOLO(str(weights / "yolo26s.pt")).train(epochs=1, fraction=0.03, plots=False, name="check", **common)
        print("\n=== CHECK PASSED. TRAINING STARTS NOW ===", flush=True)
        YOLO(str(weights / "yolo26s.pt")).train(time=a.hours, patience=15, name="yolo26s_v4", **common)
    best = HERE / "yolo26s_v4.pt"
    shutil.copy(RUNS / "yolo26s_v4/weights/best.pt", best)
    print("\n=== COMPARISON ===", flush=True)
    compare({"v2": weights / "yolo26s.pt", "v3": weights / "yolo26s_v3.pt", "v4": best}, a.device)
    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
