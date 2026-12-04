"""Send images to the API and save a copy with the boxes drawn on it.

Usage: python test_api.py http://localhost:8000 img1.jpg [img2.jpg ...]
Set API_KEY in the environment if the server uses one.
"""
import os
import sys

import requests
from PIL import Image, ImageDraw, ImageOps

base = sys.argv[1].rstrip("/")
headers = {"X-API-Key": os.environ["API_KEY"]} if os.getenv("API_KEY") else {}
for path in sys.argv[2:]:
    with open(path, "rb") as f:
        r = requests.post(f"{base}/detect", files={"file": f}, headers=headers, timeout=30)
    r.raise_for_status()
    d = r.json()
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    draw = ImageDraw.Draw(im)
    for i, c in enumerate(d["cakes"], 1):
        draw.rectangle(c["box"], outline="lime", width=max(3, im.width // 150))
        draw.text((c["box"][0] + 6, c["box"][1] + 6), f"{i} {c['confidence']:.2f}", fill="lime")
    out = os.path.splitext(path)[0] + "_boxes.jpg"
    im.save(out, quality=90)
    flag = "  -> send to Gemini" if d["needs_fallback"] else ""
    print(f"{path}: {d['count']} cakes, {d['ms']} ms, saved {out}{flag}")
