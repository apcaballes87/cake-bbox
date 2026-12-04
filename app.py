"""Cake box detector API (YOLO11n, COCO class "cake", CPU only).

POST /detect  (multipart field "file", or JSON {"url": "..."})
GET  /health
"""
import io
import os
import time

import numpy as np
import onnxruntime as ort
import requests
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, ImageOps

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
app = FastAPI(title="cake-bbox", version="0.1.0")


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
    return {"ok": True, "model": os.path.basename(MODEL_PATH), "conf": CONF}


@app.post("/detect")
async def detect_endpoint(request: Request, file: UploadFile | None = File(None)):
    if API_KEY and request.headers.get("x-api-key") != API_KEY:
        raise HTTPException(401, "bad api key")
    if file is not None:
        data = await file.read()
    else:
        try:
            url = (await request.json())["url"]
        except Exception:
            raise HTTPException(400, "send a file (multipart 'file') or JSON {'url': ...}")
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.content
    try:
        im = Image.open(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "not an image")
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
