"""EEE 517 project, third run: continue training YOLO26s on the MacBook (Apple GPU).

In a live test the second model marked a whole room with a person in it as "paper". Changes to the training images:
1. 800 photos of people and rooms from COCO val2017 are added as background examples with no boxes.
2. Three out of four paper photos where the paper fills more than 80% of the picture are left out.
The split is the same as in the second run, so both models are compared on the same test images.

    python train_run3.py            # quick check, then training for up to 3.5 hours, then the comparison
    python train_run3.py --resume   # after an interruption
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = HERE / "work"
RUNS = HERE / "runs"
CLASSES = ["glass", "paper", "can", "plastic"]
REMAP = {"glass": "glass", "paper": "paper", "cardboard": "paper", "metal": "can", "plastic": "plastic"}

import random, shutil, zipfile
from collections import Counter, defaultdict
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def unpack(zips, dest):
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for z in zips:
        zipfile.ZipFile(z).extractall(dest)
    done = set()
    while True:                       # some downloads hold a ZIP inside the ZIP
        inner = [p for p in dest.rglob("*.zip") if p not in done]
        if not inner:
            return
        for p in inner:
            zipfile.ZipFile(p).extractall(p.with_suffix(""))
            done.add(p)

def find_names(src):
    for y in list(src.rglob("*.yaml")) + list(src.rglob("*.yml")):
        names = (yaml.safe_load(y.read_text()) or {}).get("names")
        if names:
            print("class names from", y.name)
            return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    for t in src.rglob("classes.txt"):
        return dict(enumerate(t.read_text().split()))
    return None

def find_pairs(src):
    labels = defaultdict(list)
    for t in src.rglob("*.txt"):
        labels[t.stem].append(t)
    pairs, missing = [], 0
    for im in sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT and "__MACOSX" not in p.parts):
        cands = labels.get(im.stem, [])
        want = Path(*["labels" if part == "images" else part for part in im.relative_to(src).parent.parts])
        lab = next((c for c in cands if c.relative_to(src).parent == want), cands[0] if len(cands) == 1 else None)
        if lab:
            pairs.append((im, lab))
        else:
            missing += 1
    return pairs, missing

def read_boxes(lab):
    out = []
    for line in lab.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, n = int(float(v[0])), [float(x) for x in v[1:]]
        if len(n) > 4:                # polygon -> bounding box
            xs, ys = n[0::2], n[1::2]
            n = [(min(xs)+max(xs))/2, (min(ys)+max(ys))/2, max(xs)-min(xs), max(ys)-min(ys)]
        out.append((c, n))
    return out


import re

def block(im):
    """Photos with neighbouring numbers often show the same object: keep each block of 10 together."""
    m = re.match(r"([a-zA-Z_ -]*?)(\d+)", im.stem)
    return (m[1].lower(), int(m[2]) // 10) if m else (im.stem.split(".rf.")[0], 0)

def prepare_mixed(pairs, names, out, seed=42):
    shutil.rmtree(out, ignore_errors=True)
    items = []
    for im, lab in pairs:
        raw = read_boxes(lab)
        rows = [(CLASSES.index(REMAP[names[c].lower()]), tuple(b)) for c, b in raw
                if names[c].lower() in REMAP and b[2] > 0 and b[3] > 0]
        if rows or raw:               # images with only food become background images
            items.append((im, list(dict.fromkeys(rows))))
    groups = defaultdict(list)
    for prefix, n in sorted({block(im) for im, _ in items}):
        groups[prefix].append(n)
    where, rng = {}, random.Random(seed)
    for prefix, ns in groups.items():
        rng.shuffle(ns)
        for i, n in enumerate(ns):
            where[prefix, n] = "test" if i < len(ns)*.1 else "val" if i < len(ns)*.2 else "train"
    counts = defaultdict(Counter)
    for i, (im, rows) in enumerate(items):
        s = where[block(im)]
        for d in ("images", "labels"):
            (out / d / s).mkdir(parents=True, exist_ok=True)
        shutil.copy(im, out / "images" / s / f"{i:06d}{im.suffix.lower()}")
        (out / "labels" / s / f"{i:06d}.txt").write_text(
            "\n".join(f"{c} " + " ".join(f"{x:.6f}" for x in b) for c, b in rows))
        counts[s]["images"] += 1
        counts[s]["background images"] += not rows
        for c, _ in rows:
            counts[s][CLASSES[c]] += 1
    (out / "data.yaml").write_text(yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": dict(enumerate(CLASSES))}, sort_keys=False))
    return counts


def build(dataset_zip):
    """Returns the data folder. Built once; a finished folder is reused."""
    data, raw = WORK / "waste4_run3", WORK / "raw"
    if (data / "ready").exists():
        return data
    unpack([dataset_zip], raw)
    pairs, _ = find_pairs(raw)
    prepare_mixed(pairs, find_names(raw), data)
    shutil.rmtree(raw)
    for s in ("train", "val"):
        for im in sorted((HERE / "coco" / s).glob("*.jpg")):
            shutil.copy(im, data / "images" / s / im.name)
            (data / "labels" / s / (im.stem + ".txt")).write_text("")
    full = []
    for l in sorted((data / "labels/train").glob("*.txt")):
        boxes = [list(map(float, x.split())) for x in l.read_text().splitlines()]
        if any(int(b[0]) == CLASSES.index("paper") and b[3] * b[4] > 0.8 for b in boxes):
            full.append(l)
    random.Random(42).shuffle(full)
    drop = full[len(full) // 4:]
    for l in drop:
        next((data / "images/train").glob(l.stem + ".*")).unlink()
        l.unlink()
    print(f"left out {len(drop)} of {len(full)} picture-filling paper photos")
    with open(HERE / "dataset_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "images", "background images", *CLASSES])
        for s in ("train", "val", "test"):
            texts = [l.read_text().splitlines() for l in (data / "labels" / s).glob("*.txt")]
            n = Counter(CLASSES[int(x.split()[0])] for t in texts for x in t)
            row = [s, len(texts), sum(not t for t in texts), *(n[c] for c in CLASSES)]
            w.writerow(row)
            print(row)
    (data / "ready").touch()
    return data


def compare(models, data, device):
    """Second and third model on the same test images."""
    test = []                                  # (image, true class or None, group)
    for im in sorted((data / "images/test").iterdir()):
        lines = (data / "labels/test" / (im.stem + ".txt")).read_text().splitlines()
        if len(lines) < 2:
            test.append((im, CLASSES[int(lines[0].split()[0])] if lines else None, "food"))
    test += [(im, None, "people and rooms") for im in sorted((HERE / "coco/test").glob("*.jpg"))]
    rows, single = [], []
    for name, weights in models.items():
        model = YOLO(str(weights))
        m = model.val(data=str(data / "data.yaml"), split="test", device=device, project=str(RUNS), name=f"{name}_on_test", exist_ok=True)
        for i, c in enumerate(m.box.ap_class_index):
            rows.append([name, CLASSES[int(c)], *(round(float(v), 3) for v in m.box.class_result(i))])
        rows.append([name, "all", *(round(float(v), 3) for v in (m.box.mp, m.box.mr, m.box.map50, m.box.map))])
        preds = []
        for im, _, _ in test:
            b = model.predict(str(im), conf=0.4, device=device, verbose=False)[0].boxes.cpu()
            preds.append([(float(b.conf[i]), CLASSES[int(b.cls[i])], float(b.xywhn[i][2] * b.xywhn[i][3])) for i in range(len(b))])
        for conf in (0.4, 0.55):
            n = Counter()
            for (_, true, group), boxes in zip(test, preds):
                boxes = [b for b in boxes if b[0] >= conf]
                if true:
                    n[true, "n"] += 1
                    n[true, "right"] += bool(boxes) and max(boxes)[1] == true
                else:
                    n[group, "n"] += 1
                    n[group, "false"] += bool(boxes)
                    n[group, "big"] += any(b[2] > 0.85 for b in boxes)
            single.append([name, conf, *(f"{n[c, 'right']} of {n[c, 'n']}" for c in CLASSES),
                           *(f"{n[g, 'false']} of {n[g, 'n']}" for g in ("food", "people and rooms")), n["people and rooms", "big"]])
    for file, head, body in (("results.csv", ["model", "class", "precision", "recall", "mAP50", "mAP50-95"], rows),
                             ("single_item.csv", ["model", "conf", *CLASSES, "false: food", "false: people and rooms", "picture-filling"], single)):
        with open(HERE / file, "w", newline="") as f:
            csv.writer(f).writerows([head, *body])
        print("\n" + "\n".join("  ".join(f"{str(v):<12}" for v in r) for r in [head, *body]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path.home() / "Downloads/Trash Detection Dataset/trash_detection_dataset.zip")
    ap.add_argument("--start", type=Path, default=REPO / "backend/weights/yolo26s.pt")
    ap.add_argument("--hours", type=float, default=3.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    last = RUNS / "yolo26s_v3/weights/last.pt"
    data = build(a.dataset)
    if a.resume:
        YOLO(str(last)).train(resume=True)
    else:
        common = dict(data=str(data / "data.yaml"), imgsz=a.imgsz, batch=a.batch, device=a.device, workers=4,
                      optimizer="AdamW", lr0=0.0005, warmup_epochs=1, mosaic=0.5, seed=42, project=str(RUNS), exist_ok=True)
        print("\n=== QUICK CHECK ===", flush=True)
        YOLO(str(a.start)).train(epochs=1, fraction=0.03, plots=False, name="check", **common)
        print("\n=== CHECK PASSED. TRAINING STARTS NOW, YOU CAN GO TO SLEEP ===", flush=True)
        YOLO(str(a.start)).train(time=a.hours, patience=15, name="yolo26s_v3", **common)
    best = HERE / "yolo26s_v3.pt"
    shutil.copy(RUNS / "yolo26s_v3/weights/best.pt", best)
    compare({"second": a.start, "third": best}, data, a.device)
    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
