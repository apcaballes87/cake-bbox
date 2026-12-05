"""Item outlines with MobileSAM (ONNX, CPU only, no PyTorch).

The image encoder runs once per photo. The decoder then gives a mask for
every box. Each mask becomes polygons traced with numpy and simplified
(Douglas-Peucker): by default only the largest outer contour (at most
MAX_POINTS points); with parts="all" every outer contour that is big enough
(text, where each letter is a part), at most MAX_TOTAL_POINTS points in all.
"""
import os
import threading

import numpy as np
import onnxruntime as ort
from PIL import Image

SIZE = 1024  # MobileSAM input (longest side)
LOW = 256  # decoder mask size (SIZE / 4)
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
PAD = 114  # padding colour before normalization, as in ultralytics' LetterBox

MAX_POINTS = int(os.getenv("SEG_MAX_POINTS", "60"))
MIN_SHARE = float(os.getenv("SEG_MIN_SHARE", "0.03"))  # masks smaller than this share of the box are empty
BOX_MARGIN = float(os.getenv("SEG_BOX_MARGIN", "0.1"))  # mask is cut to the box plus this share on each side
DECODER_CHUNK = int(os.getenv("SEG_DECODER_CHUNK", "4"))  # boxes per decoder run; each box needs about 25 MB
MAX_PARTS = int(os.getenv("SEG_MAX_PARTS", "24"))  # parts="all": most polygons per box
PART_MIN_SHARE = float(os.getenv("SEG_PART_MIN_SHARE", "0.004"))  # parts="all": smaller parts (share of the box) are dropped
MAX_TOTAL_POINTS = int(os.getenv("SEG_MAX_TOTAL_POINTS", "160"))  # parts="all": most points over all polygons of a box


def _session(path: str, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False  # lower peak memory, same speed
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


class Segmenter:
    def __init__(self, encoder_path: str, decoder_path: str, threads: int = 2):
        self.encoder = _session(encoder_path, threads)
        self.decoder = _session(decoder_path, threads)
        self.lock = threading.Lock()  # one photo at a time keeps memory low

    @staticmethod
    def preprocess(im: Image.Image):
        """RGB image -> (1, 3, 1024, 1024) input, scale r, resized width and height."""
        w, h = im.size
        r = min(SIZE / w, SIZE / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        canvas = np.full((SIZE, SIZE, 3), PAD, np.float32)
        canvas[:nh, :nw] = np.asarray(im.resize((nw, nh), Image.BILINEAR), np.float32)
        x = ((canvas - MEAN) / STD).transpose(2, 0, 1)[None]
        return np.ascontiguousarray(x, dtype=np.float32), r, nw, nh

    def masks(self, im: Image.Image, boxes_2d):
        """Masks for boxes [ymin, xmin, ymax, xmax] (0-1000). Returns (logits_list, scores, r, nw, nh).

        Each logits item is the 1024-space mask cropped to the photo: shape (nh, nw), > 0 is the object.
        """
        w, h = im.size
        x, r, nw, nh = self.preprocess(im)
        b = np.asarray(boxes_2d, np.float32)
        # [ymin, xmin, ymax, xmax] 0-1000 -> xyxy in the 1024 input space
        xyxy = np.stack([b[:, 1] / 1000 * w, b[:, 0] / 1000 * h, b[:, 3] / 1000 * w, b[:, 2] / 1000 * h], 1) * r
        xyxy = xyxy.astype(np.float32)
        lows, scores = [], []
        with self.lock:
            emb = self.encoder.run(None, {"image": x})[0]
            for i in range(0, len(xyxy), DECODER_CHUNK):
                lo, sc = self.decoder.run(None, {"image_embeddings": emb, "boxes": xyxy[i:i + DECODER_CHUNK]})
                lows.append(lo)
                scores.append(sc)
        low, scores = np.concatenate(lows), np.concatenate(scores)
        out = []
        for m in low[:, 0]:
            up = np.asarray(Image.fromarray(m.astype(np.float32), mode="F").resize((SIZE, SIZE), Image.BILINEAR))
            out.append(up[:nh, :nw])
        return out, scores[:, 0], r, nw, nh

    def outlines(self, im: Image.Image, boxes):
        """boxes: list of {"id", "box_2d"}. Returns one result per box, in the same order."""
        logits, scores, _, nw, nh = self.masks(im, [bx["box_2d"] for bx in boxes])
        results = []
        for bx, lg, score in zip(boxes, logits, scores):
            ymin, xmin, ymax, xmax = bx["box_2d"]
            x1, y1, x2, y2 = xmin / 1000 * nw, ymin / 1000 * nh, xmax / 1000 * nw, ymax / 1000 * nh
            mx, my = (x2 - x1) * BOX_MARGIN, (y2 - y1) * BOX_MARGIN
            cx1, cy1 = max(0, int(np.floor(x1 - mx))), max(0, int(np.floor(y1 - my)))
            cx2, cy2 = min(nw, int(np.ceil(x2 + mx))), min(nh, int(np.ceil(y2 + my)))
            box_area = max(1.0, (x2 - x1) * (y2 - y1))
            crop = lg[cy1:cy2, cx1:cx2] > 0
            share = float(crop.sum()) / box_area
            res = {"id": bx["id"], "polygon": [], "polygons": [], "area_share": round(share, 4), "score": round(float(score), 4)}
            loops = outer_contours(crop) if share >= MIN_SHARE else []
            if bx.get("parts") == "all":
                min_area = max(4.0, PART_MIN_SHARE * box_area)
                loops = [lp for lp in loops if lp[0] >= min_area][:MAX_PARTS]
                budget = max(8, MAX_TOTAL_POINTS // max(1, len(loops)))
                simplified = [simplify_closed(pts, min(MAX_POINTS, budget)) for _, pts in loops]
            else:
                simplified = [simplify_closed(loops[0][1], MAX_POINTS)] if loops else []
            polygons = []
            offset, scale = np.array([cx1, cy1], np.float64), np.array([nw, nh], np.float64)
            for pts in simplified:
                if len(pts) < 3:
                    continue
                norm = np.clip((pts + offset) / scale, 0, 1)
                polygons.append([[round(float(px), 4), round(float(py), 4)] for px, py in norm])
            if not polygons:
                res["empty"] = True
                results.append(res)
                continue
            res["polygons"] = polygons
            res["polygon"] = polygons[0]  # the largest part (the 0.2.0 field)
            res["empty"] = False
            results.append(res)
        return results


# Directions for boundary edges, walking with the object on the right-hand
# side (image coordinates, y down): east, south, west, north.
_DX = (1, 0, -1, 0)
_DY = (0, 1, 0, -1)


def largest_outer_contour(mask: np.ndarray):
    """The largest outer contour of a boolean mask as (K, 2) float x, y corners, or None."""
    loops = outer_contours(mask)
    return loops[0][1] if loops else None


def outer_contours(mask: np.ndarray):
    """Pixel-edge outer boundaries of a boolean mask: [(area, (K, 2) float x, y corners)], largest first.

    Outer boundaries run clockwise and have a positive area; holes run the other
    way and have a negative area, so the largest positive loop is the outer
    contour with the largest area (diagonal pixels count as connected).
    """
    if not mask.any():
        return []
    m = np.pad(mask, 1).astype(bool)
    H, W = m.shape
    stride = W + 1  # vertex grid is (H + 1) x (W + 1)
    ys, xs = np.nonzero(m[1:-1, 1:-1])
    ys, xs = ys + 1, xs + 1
    edges = {}  # start vertex -> list of directions

    def add(sel, vx, vy, d):
        for v in (vy[sel] * stride + vx[sel]).tolist():
            edges.setdefault(v, []).append(d)

    add(~m[ys - 1, xs], xs, ys, 0)  # top side: east from (x, y)
    add(~m[ys, xs + 1], xs + 1, ys, 1)  # right side: south from (x+1, y)
    add(~m[ys + 1, xs], xs + 1, ys + 1, 2)  # bottom side: west from (x+1, y+1)
    add(~m[ys, xs - 1], xs, ys + 1, 3)  # left side: north from (x, y+1)

    loops = []
    while edges:
        # start each loop at a plain corner, not at a saddle (two ways out)
        start = next((k for k, o in edges.items() if len(o) == 1), None)
        if start is None:
            start = next(iter(edges))
        v, prev_d, pts = start, None, []
        while True:
            outs = edges.get(v)
            if not outs:
                break
            if prev_d is None or len(outs) == 1:
                d = outs[0]
            else:
                # a saddle: turn left first, so diagonal pixels stay joined
                d = next((nd for nd in ((prev_d - 1) % 4, prev_d, (prev_d + 1) % 4) if nd in outs), outs[0])
            outs.remove(d)
            if not outs:
                del edges[v]
            if d != prev_d:
                pts.append((v % stride, v // stride))  # keep corners only
            prev_d = d
            v += _DX[d] + _DY[d] * stride
            if v == start:
                break
        if len(pts) < 3:
            continue
        p = np.asarray(pts, np.float64)
        area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
        if area > 0:  # outer boundary (holes run the other way)
            loops.append((area, p - 1.0))  # undo the 1-pixel pad
    loops.sort(key=lambda lp: -lp[0])
    return loops


def _dp(points: np.ndarray, eps: float) -> np.ndarray:
    """Douglas-Peucker on an open polyline; keeps both ends."""
    keep = np.zeros(len(points), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg = points[b] - points[a]
        rel = points[a + 1:b] - points[a]
        norm = np.hypot(*seg)
        if norm == 0:
            dist = np.hypot(rel[:, 0], rel[:, 1])
        else:
            dist = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / norm
        i = int(np.argmax(dist))
        if dist[i] > eps:
            k = a + 1 + i
            keep[k] = True
            stack.append((a, k))
            stack.append((k, b))
    return points[keep]


def simplify_closed(points: np.ndarray, max_points: int) -> np.ndarray:
    """Simplify a closed polygon to at most max_points points (no repeated end point)."""
    if len(points) <= max_points:
        return points
    # split the ring at its first point and the point farthest from it
    far = int(np.argmax(np.hypot(*(points - points[0]).T)))
    a = points[: far + 1]
    b = np.vstack([points[far:], points[:1]])
    eps = 0.75
    while True:
        out = np.vstack([_dp(a, eps)[:-1], _dp(b, eps)[:-1]])
        if len(out) <= max_points:
            return out
        eps *= 1.3
