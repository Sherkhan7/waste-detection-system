# Intelligent Waste Detection System

FastAPI backend + two vanilla-JS frontends (gamified and informational) sharing one detector.

## Run

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000 (camera needs localhost or HTTPS).
The trained model is included (`backend/weights/best.pt`). Without it the API runs in **demo mode** (fake detections).
`GET /api/health` reports `"mode": "demo"` or `"yolo"`.

## Train

See `train/train.py`. To use a new model, replace `backend/weights/best.pt`.

The included model is [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26n (AGPL-3.0), fine-tuned for
74 epochs on glass, paper, can and plastic. Validation: mAP50 0.692, mAP50-95 0.515, precision 0.763, recall 0.619.

## Test on recorded clips

Put clips named `glass_01.mp4`, `paper_01.mp4`, `can_01.mp4`, `plastic_01.mp4` in `videos/`, then:

```bash
cd backend
python evaluate_videos.py --videos ../videos --out ../results
```

This saves annotated clips and `video_results.csv`.

## Deploy

Runs in Docker on the server, behind nginx at https://esanov.uz/waste/:

```bash
docker compose up -d --build
curl http://127.0.0.1:8200/api/health
```

New weights only need `docker compose restart`. The nginx route is in the `platform-infra` repo
(`hosts/host1/nginx/sites/esanov.uz.conf`).

## Layout

- `backend/` – FastAPI (`/api/detect`, `/ws/detect`, `/api/bins`), detector, class → bin mapping
- `static/common.js` – camera capture, WebSocket client, bounding-box overlay
- `static/gamified/` – score, streak, bin highlighting (awareness for kids)
- `static/informational/` – clean view with bin guidance
- `train/` – YOLO fine-tuning script
