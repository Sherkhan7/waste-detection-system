# Intelligent Waste Detection System

FastAPI backend + two vanilla-JS frontends (gamified and informational) sharing one detector.

## Run

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000 (camera needs localhost or HTTPS).
Four trained models are included in `backend/weights/`. Without them the API runs in **demo mode** (fake detections).
**Capture** freezes the picture, checks the still once more and can save it with its boxes. The picture is made in the
browser; the server stores nothing.
`GET /api/health` reports `"mode": "demo"` or `"yolo"`.

## Train

See `train/train.py`. To use a new model, replace a file in `backend/weights/`.

`train/train_run3.py`, `train/train_run4.py` and `train/mix_models.py` are the scripts of the later runs. They expect to
be run from `datasets/run3` and `datasets/run4` (run 4 and the mix), not from `train/`, because they look for their data
next to themselves. `datasets/` is not in the repo.

### Final model

The final model, `yolo26s_mix.pt`, is the average of the weights of `yolo26s` (run 2) and `yolo26s_v4` (run 4), made
with `train/mix_models.py`. It named 42 of my 62 validation videos correctly
([videos](https://drive.google.com/drive/folders/1vBnUjjRwRUwIEfEDEaeHXXT4gbOAa71v)).

### All models

The included models are [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 (AGPL-3.0), fine-tuned on
glass, paper, can and plastic. Pick one in the menu at the top of the page; the final model is the default. These
scores come from each training run's own validation set (the final model was not trained, so it has none):

| Model | Epochs | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| `yolo26n.pt` (fast) | 74 | 0.692 | 0.515 | 0.763 | 0.619 |
| `yolo26s.pt` (accurate) | 48 | 0.725 | 0.580 | 0.864 | 0.632 |
| `yolo26s_v3.pt` (accurate, fewer false detections) | 50 more | 0.751 | 0.590 | 0.799 | 0.693 |

`yolo26s.pt` often took people and rooms for paper. `yolo26s_v3.pt` continues its training with 800 photos of people
and rooms as background and fewer picture-filling paper photos. It misses more items that a person holds up. Both on
the same 538 test images, plus 100 photos of people and rooms (confidence 0.4):

| Model | mAP50 | mAP50-95 | Precision | Recall | False detections on people and rooms |
|---|---|---|---|---|---|
| `yolo26s.pt` | 0.750 | 0.566 | 0.812 | 0.681 | 81 of 100 |
| `yolo26s_v3.pt` | 0.751 | 0.565 | 0.820 | 0.676 | 2 of 100 |

The menu is filled from `MODELS` in `backend/detector.py`. The API takes the choice as `?model=yolo26s` or `?model=yolo26s_v3`.

## Test on recorded clips

Put clips named `glass_01.mp4`, `paper_01.mp4`, `can_01.mp4`, `plastic_01.mp4` in `videos/`, then:

```bash
cd backend
python evaluate_videos.py --videos ../videos --out ../results
```

This saves annotated clips and `video_results.csv`. Add `--weights weights/yolo26s_v3.pt` to test another model.

## Deploy

Runs in Docker on the server, behind nginx at https://esanov.uz/waste/:

```bash
docker compose up -d --build
curl http://127.0.0.1:8200/api/health
```

New weights only need `docker compose restart`. The nginx route is in the `platform-infra` repo
(`hosts/host1/nginx/sites/esanov.uz.conf`).

## Layout

- `backend/` – FastAPI (`/api/detect`, `/ws/detect`, `/api/bins`, `/api/models`), detector, class → bin mapping
- `static/common.js` – camera capture, WebSocket client, bounding-box overlay
- `static/gamified/` – score, streak, bin highlighting (awareness for kids)
- `static/informational/` – clean view with bin guidance
- `train/` – YOLO fine-tuning script
