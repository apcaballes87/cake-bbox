# cake-bbox v0.1.0

A small API that finds every cake in an image and returns its bounding box.
It uses YOLO11n (COCO class "cake") on the CPU. It needs no GPU.

## Test results (2 vCPU, 8 GB RAM, same as a small VPS)

| Test | Result |
|---|---|
| Speed per image | about 100 ms (median) |
| Single-cake photos | 24 of 25 found |
| Collages with 2–4 cakes | 40 of 41 cakes found |
| Extra (wrong) boxes | 1 in 44 images |
| Cupcakes | each cupcake gets its own box |

Weak points: very small cakes (for example, a grid of thumbnails), and some
drawings or AI designs. When `needs_fallback` is true, send the image to Gemini.

## Deploy on Coolify

1. Push this folder to a Git repo (GitHub), or upload it to the server.
2. In Coolify, click **New Resource** > your repo.
3. Set **Build Pack** to **Dockerfile**.
4. Set **Ports Exposes** to `8000`.
5. Add the environment variables below (optional).
6. Click **Deploy**.
7. Open `https://<your-domain>/health`. It must show `{"ok": true, ...}`.

Server size: 1 vCPU and 1 GB RAM is enough. The Docker image is about 300 MB.

## Environment variables

| Name | Default | What it does |
|---|---|---|
| `API_KEY` | (empty) | If set, each call must send header `X-API-Key: <value>`. |
| `CONF` | `0.25` | Minimum confidence. Lower finds more cakes but adds wrong boxes. |
| `NEST` | `0.85` | Removes a box that is mostly inside a stronger box (topper, cake box). |
| `IOU` | `0.5` | Removes duplicate boxes. |
| `THREADS` | `0` | CPU threads. 0 = all cores. |

## Call the API

Upload a file:

```bash
curl -F file=@cake.jpg -H "X-API-Key: SECRET" https://<your-domain>/detect
```

Send an image URL:

```bash
curl -H "Content-Type: application/json" -H "X-API-Key: SECRET" \
  -d '{"url":"https://example.com/cake.jpg"}' https://<your-domain>/detect
```

Answer:

```json
{
  "count": 2,
  "cakes": [
    {"label": "cake", "confidence": 0.81,
     "box": [120, 340, 560, 900],
     "box_norm": [0.0937, 0.2656, 0.4375, 0.7031]}
  ],
  "width": 1280, "height": 1280,
  "needs_fallback": false,
  "ms": 98
}
```

- `box` is in pixels: `[x_min, y_min, x_max, y_max]`.
- `box_norm` is the same box as a fraction (0–1) of the width and height.
- The cakes are in reading order: top to bottom, then left to right.

## Run on your Mac (no Docker)

```bash
pip install -r requirements.txt
uvicorn app:app --port 8000
python test_api.py http://localhost:8000 some-cake.jpg
```

## License warning

YOLO11 weights come from Ultralytics and use the AGPL-3.0 license.
If Genie.ph uses this for paying users, you may have to publish your code
or buy an Ultralytics license. RF-DETR (Apache 2.0) is a free swap
with the same COCO "cake" class. It was not tested here.
