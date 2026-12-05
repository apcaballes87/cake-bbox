# cake-bbox v0.4.0

A small CPU-only API with three jobs. It needs no GPU and no paid service.

- `POST /detect` finds every cake in an image and returns its bounding box
  (YOLO11n, COCO class "cake").
- `POST /segment` (new in 0.2.0) outlines the object inside each box you send
  (MobileSAM, ONNX). Genie.ph sends the boxes of every item (toppers, support
  elements, cake messages) and gets polygons back. Since 0.3.0 a box can ask
  for every part of its mask (`"parts": "all"`), for example the letters of a message.
- `POST /icing-cutouts` (new in 0.4.0) cuts out the cake and its decorations
  (SAM 2.1 hiera-small, int8 ONNX) for the "change icing color" picker. Genie.ph
  (and later the C&M dashboard) sends Gemini's boxes for each cake tier, each
  separate decoration and the board, and gets two masks back. It then keeps the
  icing-colored pixels and recolors them in the shopper's browser.

The Docker image has only onnxruntime, numpy and Pillow for the models. It has no PyTorch and no OpenCV.

## Test results

### /detect (2 vCPU, 8 GB RAM)

| Test | Result |
|---|---|
| Speed per image | about 100 ms (median) |
| Single-cake photos | 24 of 25 found |
| Collages with 2–4 cakes | 40 of 41 cakes found |
| Extra (wrong) boxes | 1 in 44 images |
| Cupcakes | each cupcake gets its own box |

Weak points: very small cakes (for example, a grid of thumbnails), and some
drawings or AI designs. When `needs_fallback` is true, send the image to Gemini.

### /segment (20 recent Genie.ph uploads, 51 topper boxes)

| Test | Result |
|---|---|
| Outlines found | 51 of 51 (0 empty) |
| Outline fill (mask area / box area) | median 53%, min 12%, max 77% |
| ONNX vs PyTorch (ultralytics) masks | IoU median 0.998, min 0.987 |
| Time per photo, Mac (Apple M-series), 2 threads, file upload | median 427 ms, max 585 ms |
| Time per photo, VPS (2 vCPU EPYC), 2 threads, image URL | median 1.2–1.4 s, max 2.9–5.2 s (busy server) |
| Time per photo, VPS (2 vCPU EPYC), 1 thread, image URL | median 1.6–1.8 s, max 2.3–2.4 s |
| Peak memory, Linux container (whole service) | about 650 MB (limit 1 GB, no OOM) |

The time includes reading the image, the encoder, all boxes and the polygons.

### /segment with every item (0.3.0: 20 uploads, 126 boxes, Mac, 2 threads)

| Items | Boxes | Empty | Median fill | Parts per box |
|---|---|---|---|---|
| Toppers (`largest`) | 58 | 0 | 55% | 1 |
| Support elements (`largest`, spread-out ones `all`) | 52 | 0 | 58% | median 1, max 5 |
| Cake messages (`all`) | 16 | 0 | 57% | median 1, max 2 |

Time per photo (about 6 boxes): median 552 ms, max 1.7 s on the Mac (peak memory about 900 MB).
On the VPS (1 thread, image URL): median 2.1–2.2 s, max 3.1 s; peak memory 721 MB in a 1 GB container, no OOM.
Script text is often one connected part; separate letters come back as separate polygons.
The default is 1 thread (`SAM_THREADS=1`): the VPS has 2 cores and the web app needs one.

Weak points: flat edible prints on the cake top get a rough outline. A wrong
box gives a wrong outline (the model outlines what is in the box).

### /icing-cutouts (0.4.0: 30 random Genie.ph designs, Mac, 1 thread)

| Test | Result |
|---|---|
| Same show/hide verdict as the C&M Node version (dashboard PR #275) | 30 of 30 |
| Final icing mask vs the Node version | IoU mean 0.98 |
| Time per photo (SAM 2.1 only, image already loaded) | mean 1.7 s, max 2.5 s |
| Peak memory (whole Python process) | about 1.6–1.8 GB |

On the C&M server the same model needed about 9 s per photo on the 2-vCPU VPS
(1 thread) and peaked at 2.43 GB in its container. A tier guess may stick out of
its box by 15% of what is inside (`ICING_MAX_OUTSIDE`, as in C&M). 20% rescued one
borderline Genie.ph cake (15.1% out) but showed a wrong C&M cut-out that 15% hides.

## Deploy on Coolify

1. Push this folder to a Git repo (GitHub), or upload it to the server.
2. In Coolify, click **New Resource** > your repo.
3. Set **Build Pack** to **Dockerfile**.
4. Set **Ports Exposes** to `8000`.
5. Add the environment variables below (optional).
6. Click **Deploy**.
7. Open `https://<your-domain>/health`. It must show `{"ok": true, "segment": true, ...}`.

Server size: 1 vCPU is enough. Give the container 3 GB of memory: one
`/icing-cutouts` call needs about 1.6–1.8 GB more than the idle service (SAM 2.1
loads on the first call), one `/segment` call about 600 MB. Only one photo is
worked on at a time, by either model (one shared lock); other calls wait, so a
`/segment` caller should allow for one SAM 2.1 photo (about 9 s on the VPS) ahead
of it. Genie.ph waits up to 45 s.

## Environment variables

| Name | Default | What it does |
|---|---|---|
| `API_KEY` | (empty) | If set, each call must send header `X-API-Key: <value>`. |
| `CONF` | `0.25` | /detect: minimum confidence. Lower finds more cakes but adds wrong boxes. |
| `NEST` | `0.85` | /detect: removes a box that is mostly inside a stronger box (topper, cake box). |
| `IOU` | `0.5` | /detect: removes duplicate boxes. |
| `THREADS` | `0` | /detect: CPU threads. 0 = all cores. |
| `SAM_THREADS` | `1` | /segment: CPU threads. 2 is about 25% faster but uses both cores of a 2-core server. |
| `MAX_BOXES` | `30` | /segment: most boxes in one call. |
| `SEG_MAX_POINTS` | `60` | /segment: most points in one polygon. |
| `SEG_MIN_SHARE` | `0.03` | /segment: a mask smaller than this share of its box is `empty`. |
| `SEG_BOX_MARGIN` | `0.1` | /segment: the mask is cut to the box plus this share on each side. |
| `SEG_DECODER_CHUNK` | `4` | /segment: boxes per decoder run (each box needs about 25 MB). |
| `SEG_MAX_PARTS` | `24` | /segment, `parts: "all"`: most polygons per box. |
| `SEG_PART_MIN_SHARE` | `0.004` | /segment, `parts: "all"`: smaller parts (share of the box) are dropped. |
| `SEG_MAX_TOTAL_POINTS` | `160` | /segment, `parts: "all"`: most points over all polygons of a box. |
| `ICING_THREADS` | `SAM_THREADS` | /icing-cutouts: CPU threads. |
| `MAX_ICING_BOXES` | `12` | /icing-cutouts: most boxes in one call. |
| `MAX_ICING_SIDE` | `4096` | /icing-cutouts: larger photos are refused (413). |
| `ICING_MAX_OUTSIDE` | `0.15` | /icing-cutouts: how far a tier guess may stick out of its box (share of what is inside). |
| `ICING_MAX_DECORATION_SHARE` | `0.85` | /icing-cutouts: a decoration cut-out covering more of the cake than this is ignored. |

## Call /detect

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

## Call /segment

Each box is `[ymin, xmin, ymax, xmax]` on a 0–1000 scale of the photo, with
the origin at the top left (the Genie.ph `box_2d` format). Send at most 30 boxes.
Add `"parts": "all"` to a box to get every part of its mask; the default
`"largest"` gives only the biggest part.

Send an image URL:

```bash
curl -H "Content-Type: application/json" -H "X-API-Key: SECRET" \
  -d '{"url":"https://example.com/cake.jpg",
       "boxes":[{"id":"t1:0","box_2d":[253,309,360,508]},
                {"id":"msg:0","box_2d":[453,691,567,888],"parts":"all"}]}' \
  https://<your-domain>/segment
```

Upload a file (`boxes` is a JSON text field):

```bash
curl -H "X-API-Key: SECRET" -F file=@cake.jpg \
  -F 'boxes=[{"id":"t1:0","box_2d":[253,309,360,508]}]' https://<your-domain>/segment
```

Answer:

```json
{
  "count": 2,
  "outlines": [
    {"id": "t1:0", "polygon": [[0.3121, 0.2544], [0.3388, 0.2531], ...],
     "polygons": [[[0.3121, 0.2544], [0.3388, 0.2531], ...]],
     "area_share": 0.5412, "score": 0.9431, "empty": false},
    {"id": "msg:0", "polygon": [], "polygons": [], "area_share": 0.0, "score": 0.0,
     "empty": true, "skipped": "bad box"}
  ],
  "width": 1024, "height": 1280,
  "model": "mobilesam-onnx-v0.3.0",
  "ms": 431
}
```

- The outlines are in the same order as the boxes, with the same `id`.
- `polygons` is a list of polygons, largest first. Points are `[x, y]` as a
  fraction (0–1) of the photo's width and height. With `"largest"` there is one
  polygon (the largest outer contour, at most 60 points); with `"all"` there is
  one per part (at most 24 parts and 160 points in all).
- `polygon` is the largest part (the 0.2.0 field, kept for old callers).
- `area_share` is the mask area divided by the box area.
- `score` is MobileSAM's own quality guess (0–1).
- `empty: true` means no usable outline: the mask is under 3% of its box, or
  the box is missing, all zeros or upside down (`skipped: "bad box"`).
- `width` and `height` are the size the service read (a big JPEG is read at a smaller scale).

## Call /icing-cutouts

```bash
curl -s -X POST https://<your-domain>/icing-cutouts -H 'Content-Type: application/json' -H 'X-API-Key: ...' \
  -d '{"url": "https://.../cake.webp", "boxes": [
        {"kind": "cake", "box_2d": [380, 120, 900, 880]},
        {"kind": "decoration", "box_2d": [120, 300, 420, 700]},
        {"kind": "board", "box_2d": [860, 40, 990, 960]}]}'
```

Or send the photo itself (multipart `file` + `boxes` as JSON text), when you cut
out a re-encoded copy: the masks then match that copy exactly.

Boxes are `[ymin, xmin, ymax, xmax]` on 0–1000: one `cake` box per tier, up to
12 boxes in all, at least one `cake`. The answer:

```json
{
  "width": 1024, "height": 1024,
  "cake_png": "<base64 PNG, 0 or 255: every tier's cut-out together>",
  "labels_png": "<base64 PNG: 0 nothing, 1-254 which decoration, 255 the board>",
  "skipped": 0,
  "model": "sam2.1-hiera-small-int8-onnx",
  "ms": 1830
}
```

Both masks have the photo's own size. For each tier the biggest of SAM's three
guesses that stays inside its box is kept; each decoration and the board gets
SAM's best-scored guess, and one covering more than 85% of the cake (SAM cutting
out the cake itself) is skipped (`skipped`).

## Run on your Mac (no Docker)

```bash
pip install -r requirements.txt -r requirements-dev.txt
uvicorn app:app --port 8000
pytest
python test_api.py http://localhost:8000 some-cake.jpg
```

## Rebuild the MobileSAM models

The two ONNX files come from the MobileSAM weights in ultralytics. Build them
in a separate venv (PyTorch is needed only for this step, not in the service):

```bash
pip install ultralytics onnx onnxscript
python tools/export_mobilesam.py . v0.2.0     # writes mobilesam_*_v0.2.0.onnx
python tools/compare_torch_onnx.py . . samples.json   # checks ONNX against PyTorch
```

Give each new build a new version name. Do not overwrite old model files.

## License warning

YOLO11 weights come from Ultralytics and use the AGPL-3.0 license.
If Genie.ph uses this for paying users, you may have to publish your code
or buy an Ultralytics license. RF-DETR (Apache 2.0) is a free swap
with the same COCO "cake" class. It was not tested here.

MobileSAM (code and weights) uses the Apache 2.0 license.

SAM 2.1 (Meta) and the ONNX export in sam2/ (onnx-community/sam2.1-hiera-small-ONNX,
int8 files) use the Apache 2.0 license. The image build checks them against sam2/SHA256SUMS.
