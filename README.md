# Intelligent Waste Detection System

FastAPI backend + two vanilla-JS frontends (gamified and informational) sharing one detector.

## Run

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000 (camera needs localhost or HTTPS).
Without `backend/weights/best.pt` the API runs in **demo mode** (fake detections) so you can build the UI first.
`GET /api/health` reports `"mode": "demo"` or `"yolo"`.

## Train

See `train/train.py`. Put the resulting `best.pt` in `backend/weights/`.

## Test on recorded clips

Put clips named `glass_01.mp4`, `paper_01.mp4`, `can_01.mp4`, `plastic_01.mp4` in `videos/`, then:

```bash
cd backend
python evaluate_videos.py --videos ../videos --out ../results
```

This saves annotated clips and `video_results.csv`.

## Deploy

Runs in Docker on the server, behind nginx at https://esanov.uz/waste/. Put `best.pt` in
`backend/weights/` first (Git ignores it), then:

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
- `static/informational/` – clean view with bin guidance and facts
- `train/` – YOLO fine-tuning script
