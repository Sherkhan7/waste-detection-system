# Intelligent Waste Detection System

FastAPI backend + two vanilla-JS frontends (gamified and informational) sharing one detector.

## Run

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000 (camera needs localhost or HTTPS).
Two trained models are included in `backend/weights/`. Without them the API runs in **demo mode** (fake detections).
`GET /api/health` reports `"mode": "demo"` or `"yolo"`.

## Train

See `train/train.py`. To use a new model, replace a file in `backend/weights/`.

The included models are [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 (AGPL-3.0), fine-tuned on
glass, paper, can and plastic. Pick one in the menu at the top of the page; YOLO26n is the default. The scores come
from each training run's own validation set:

| Model | Epochs | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| `yolo26n.pt` (fast) | 74 | 0.692 | 0.515 | 0.763 | 0.619 |
| `yolo26s.pt` (accurate) | 48 | 0.725 | 0.580 | 0.864 | 0.632 |

The menu is filled from `MODELS` in `backend/detector.py`. The API takes the choice as `?model=yolo26s`.

## Test on recorded clips

Put clips named `glass_01.mp4`, `paper_01.mp4`, `can_01.mp4`, `plastic_01.mp4` in `videos/`, then:

```bash
cd backend
python evaluate_videos.py --videos ../videos --out ../results
```

This saves annotated clips and `video_results.csv`. Add `--weights weights/yolo26s.pt` to test the other model.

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
