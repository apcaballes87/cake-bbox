"""Cake box detector and topper outline API (CPU only).

POST /detect   find cakes (YOLO11n, COCO class "cake")
               multipart field "file", or JSON {"url": "..."}
POST /segment  item outlines for given boxes (MobileSAM, ONNX); parts "largest" or "all"
               multipart "file" + "boxes" (JSON text), or JSON {"url": "...", "boxes": [...]}
POST /icing-cutouts  cake + decoration cut-outs for the icing color picker (SAM 2.1, ONNX)
               JSON {"url": "...", "boxes": [{"kind": "cake"|"decoration"|"board", "box_2d": [...]}]},
               or multipart "file" + "boxes" (JSON text)
GET  /health
"""
import base64
import io
import json
import os
import threading
import time

import numpy as np
import onnxruntime as ort
import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps

VERSION = "0.4.0"

MODEL_PATH = os.getenv("MODEL_PATH", "yolo11n.onnx")
CONF = float(os.getenv("CONF", "0.25"))  # lower = find more cakes, more false boxes
IOU = float(os.getenv("IOU", "0.5"))  # overlap limit for duplicate boxes
NEST = float(os.getenv("NEST", "0.85"))  # drop a box this much inside a stronger box
IMGSZ = int(os.getenv("IMGSZ", "640"))
CAKE = 55  # "cake" in the 80 COCO classes
API_KEY = os.getenv("API_KEY", "")  # if set, callers must send header X-API-Key

opts = ort.SessionOptions()
opts.intra_op_num_threads = int(os.getenv("THREADS", "0"))  # 0 = all cores
sess = ort.InferenceSession(MODEL_PATH, opts, providers=["CPUExecutionProvider"])
INPUT = sess.get_inputs()[0].name
app = FastAPI(title="cake-bbox", version=VERSION)

SAM_ENCODER = os.getenv("SAM_ENCODER", "mobilesam_encoder_v0.2.0.onnx")
SAM_DECODER = os.getenv("SAM_DECODER", "mobilesam_box_decoder_v0.2.0.onnx")
SAM_THREADS = int(os.getenv("SAM_THREADS", "1"))
MAX_BOXES = int(os.getenv("MAX_BOXES", "30"))
SEG_MODEL = f"mobilesam-onnx-v{VERSION}"
segmenter = None
if os.path.exists(SAM_ENCODER) and os.path.exists(SAM_DECODER):
    from segment import SIZE as SAM_SIZE, Segmenter

    segmenter = Segmenter(SAM_ENCODER, SAM_DECODER, threads=SAM_THREADS)

# One photo at a time across both SAM models: MobileSAM needs ~600 MB per photo, SAM 2.1 ~1.5-2 GB.
ML_LOCK = segmenter.lock if segmenter is not None else threading.Lock()
ICING_ENCODER = os.getenv("ICING_ENCODER", "sam2/vision_encoder_int8.onnx")
ICING_DECODER = os.getenv("ICING_DECODER", "sam2/prompt_encoder_mask_decoder_int8.onnx")
ICING_THREADS = int(os.getenv("ICING_THREADS", str(SAM_THREADS)))
MAX_ICING_BOXES = int(os.getenv("MAX_ICING_BOXES", "12"))
MAX_ICING_SIDE = int(os.getenv("MAX_ICING_SIDE", "4096"))
ICING_MODEL = "sam2.1-hiera-small-int8-onnx"
icing = None
if os.path.exists(ICING_ENCODER) and os.path.exists(ICING_DECODER):
    from icing import KINDS as ICING_KINDS, IcingSam

    icing = IcingSam(ICING_ENCODER, ICING_DECODER, threads=ICING_THREADS, lock=ML_LOCK)


def letterbox(im: Image.Image):
    w, h = im.size
    r = min(IMGSZ / w, IMGSZ / h)
    nw, nh = round(w * r), round(h * r)
    canvas = Image.new("RGB", (IMGSZ, IMGSZ), (114, 114, 114))
    px, py = (IMGSZ - nw) // 2, (IMGSZ - nh) // 2
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, r, px, py


def iou(a, b):
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9), inter / (area(b) + 1e-9)


def detect(im: Image.Image):
    im = ImageOps.exif_transpose(im).convert("RGB")
    W, H = im.size
    x, r, px, py = letterbox(im)
    out = sess.run(None, {INPUT: x})[0][0]  # shape (84, 8400): cx, cy, w, h, 80 scores
    scores = out[4 + CAKE]
    keep = scores >= CONF
    if not keep.any():
        return [], W, H
    cx, cy, bw, bh = out[:4, keep]
    s = scores[keep]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / r
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / r
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
    order = s.argsort()[::-1]
    boxes, s = boxes[order], s[order]
    picked = []
    for i in range(len(boxes)):
        if picked:
            # ov: overlap with stronger boxes; inside_i: share of box i inside one;
            # inside_p: share of a stronger box inside box i (box i is a wrapper around it)
            ov, inside_p = iou(boxes[i], boxes[picked])
            P = boxes[picked]
            x1 = np.maximum(boxes[i, 0], P[:, 0]); y1 = np.maximum(boxes[i, 1], P[:, 1])
            x2 = np.minimum(boxes[i, 2], P[:, 2]); y2 = np.minimum(boxes[i, 3], P[:, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            inside_i = inter / ((boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]) + 1e-9)
            if (ov > IOU).any() or (inside_i > NEST).any() or (inside_p > NEST).any():
                continue
        picked.append(i)
    res = []
    for i in picked:
        x1, y1, x2, y2 = boxes[i].tolist()
        res.append({
            "label": "cake",
            "confidence": round(float(s[i]), 3),
            "box": [round(x1), round(y1), round(x2), round(y2)],  # pixels: x_min, y_min, x_max, y_max
            "box_norm": [round(x1 / W, 4), round(y1 / H, 4), round(x2 / W, 4), round(y2 / H, 4)],
        })
    res.sort(key=lambda d: (d["box"][1] // max(1, H // 4), d["box"][0]))  # top-to-bottom, left-to-right
    return res, W, H


@app.get("/health")
def health():
    return {"ok": True, "version": VERSION, "model": os.path.basename(MODEL_PATH), "conf": CONF,
            "segment": segmenter is not None, "icing": icing is not None}


def check_key(request: Request):
    if API_KEY and request.headers.get("x-api-key") != API_KEY:
        raise HTTPException(401, "bad api key")


def fetch_url(url: str) -> bytes:
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return resp.content


def open_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "not an image")


@app.post("/detect")
async def detect_endpoint(request: Request, file: UploadFile | None = File(None)):
    check_key(request)
    if file is not None:
        data = await file.read()
    else:
        try:
            url = (await request.json())["url"]
        except Exception:
            raise HTTPException(400, "send a file (multipart 'file') or JSON {'url': ...}")
        data = fetch_url(url)
    im = open_image(data)
    t = time.perf_counter()
    cakes, W, H = detect(im)
    return {
        "count": len(cakes),
        "cakes": cakes,
        "width": W,
        "height": H,
        "needs_fallback": len(cakes) == 0,  # send to Gemini when true
        "ms": round((time.perf_counter() - t) * 1000),
    }


def valid_box(b) -> bool:
    """[ymin, xmin, ymax, xmax] on 0-1000, not all zeros, with size."""
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return False
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b):
        return False
    return any(b) and b[2] > b[0] and b[3] > b[1]


def parse_boxes(raw):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raise HTTPException(400, "boxes must be JSON")
    if not isinstance(raw, list) or not raw:
        raise HTTPException(400, "send boxes: a list of {id, box_2d: [ymin, xmin, ymax, xmax]} (0-1000)")
    if len(raw) > MAX_BOXES:
        raise HTTPException(400, f"too many boxes ({len(raw)}); the limit is {MAX_BOXES}")
    boxes = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise HTTPException(400, f"box {i} must be an object")
        box_id = str(item.get("id", i))
        b = item.get("box_2d")
        if valid_box(b):
            b = [min(1000.0, max(0.0, float(v))) for v in b]
            ok = b[2] > b[0] and b[3] > b[1]
        else:
            ok = False
        parts = item.get("parts", "largest")
        if parts not in ("largest", "all"):
            raise HTTPException(400, f"box {i}: parts must be 'largest' or 'all'")
        boxes.append({"id": box_id, "box_2d": b, "ok": ok, "parts": parts})
    return boxes


def load_for_segment(im: Image.Image) -> Image.Image:
    try:
        if im.format == "JPEG":
            im.draft("RGB", (SAM_SIZE, SAM_SIZE))  # decode big JPEGs at a smaller scale; boxes are relative
        return ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        raise HTTPException(400, "not an image")


@app.post("/segment")
async def segment_endpoint(request: Request, file: UploadFile | None = File(None), boxes: str | None = Form(None)):
    """Outline each box's object. Boxes are [ymin, xmin, ymax, xmax] on 0-1000 of the photo."""
    check_key(request)
    if segmenter is None:
        raise HTTPException(503, "segment models are not loaded")
    t = time.perf_counter()
    if file is not None:
        parsed = parse_boxes(boxes)
        data = await file.read()
    else:
        try:
            body = await request.json()
            url, raw_boxes = body["url"], body.get("boxes")
        except Exception:
            raise HTTPException(400, "send multipart 'file' + 'boxes', or JSON {'url': ..., 'boxes': [...]}")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise HTTPException(400, "url must be http(s)")
        parsed = parse_boxes(raw_boxes)
        try:
            data = await run_in_threadpool(fetch_url, url)
        except requests.RequestException as e:
            raise HTTPException(502, f"could not fetch the image: {type(e).__name__}")
    im = open_image(data)
    im = await run_in_threadpool(load_for_segment, im)
    good = [b for b in parsed if b["ok"]]
    found = iter(await run_in_threadpool(segmenter.outlines, im, good)) if good else iter(())
    outlines = [
        next(found) if b["ok"]
        else {"id": b["id"], "polygon": [], "polygons": [], "area_share": 0.0, "score": 0.0, "empty": True,
              "skipped": "bad box"}
        for b in parsed
    ]
    return {
        "count": len(outlines),
        "outlines": outlines,
        "width": im.width,
        "height": im.height,
        "model": SEG_MODEL,
        "ms": round((time.perf_counter() - t) * 1000),
    }


def parse_icing_boxes(raw):
    if not isinstance(raw, list) or not raw:
        raise HTTPException(400, "send boxes: a list of {kind, box_2d: [ymin, xmin, ymax, xmax]} (0-1000)")
    if len(raw) > MAX_ICING_BOXES:
        raise HTTPException(400, f"too many boxes ({len(raw)}); the limit is {MAX_ICING_BOXES}")
    boxes = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or item.get("kind") not in ICING_KINDS:
            raise HTTPException(400, f"box {i} needs kind cake, decoration or board")
        b = item.get("box_2d")
        if not valid_box(b):
            raise HTTPException(400, f"box {i} has a bad box_2d")
        boxes.append({"kind": item["kind"], "box_2d": [min(1000.0, max(0.0, float(v))) for v in b]})
    if not any(b["kind"] == "cake" for b in boxes):
        raise HTTPException(400, "send at least one cake box")
    return boxes


def png_b64(mask) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(mask, dtype=np.uint8)).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_full(im: Image.Image) -> Image.Image:
    try:
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        raise HTTPException(400, "not an image")
    if max(im.size) > MAX_ICING_SIDE:
        raise HTTPException(413, f"image is larger than {MAX_ICING_SIDE} px")
    return im


@app.post("/icing-cutouts")
async def icing_cutouts_endpoint(request: Request, file: UploadFile | None = File(None), boxes: str | None = Form(None)):
    """Cut the cake and its decorations out of the photo at its own size, for the icing color picker.

    JSON {"url", "boxes"} (genie.ph: the stored photo), or multipart "file" + "boxes" (JSON text) when the
    caller cut out a re-encoded copy (the C&M dashboard sends the exact JPEG it works on).
    """
    check_key(request)
    if icing is None:
        raise HTTPException(503, "icing models are not loaded")
    t = time.perf_counter()
    if file is not None:
        if boxes is None:
            raise HTTPException(400, "send boxes with the file")
        try:
            raw_boxes = json.loads(boxes)
        except ValueError:
            raise HTTPException(400, "boxes must be JSON")
        parsed = parse_icing_boxes(raw_boxes)
        data = await file.read()
    else:
        try:
            body = await request.json()
            url, raw_boxes = body["url"], body.get("boxes")
        except Exception:
            raise HTTPException(400, "send JSON {'url': ..., 'boxes': [...]}, or multipart 'file' + 'boxes'")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise HTTPException(400, "url must be http(s)")
        parsed = parse_icing_boxes(raw_boxes)
        try:
            data = await run_in_threadpool(fetch_url, url)
        except requests.RequestException as e:
            raise HTTPException(502, f"could not fetch the image: {type(e).__name__}")
    im = await run_in_threadpool(load_full, open_image(data))
    cake, labels, skipped = await run_in_threadpool(icing.cutouts, im, parsed)
    return {
        "width": im.width,
        "height": im.height,
        "cake_png": png_b64((cake * 255).astype("uint8")),
        "labels_png": png_b64(labels),
        "skipped": skipped,
        "model": ICING_MODEL,
        "ms": round((time.perf_counter() - t) * 1000),
    }
