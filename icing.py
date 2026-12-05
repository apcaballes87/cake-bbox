"""Icing cut-outs with SAM 2.1 (hiera-small, int8 ONNX, CPU only).

Port of the C&M dashboard's src/server/icingSam.ts (cakes-and-memories-dashboard
PR #275), so genie.ph and C&M cut cakes out the same way. The caller sends boxes
from Gemini: one per cake tier ("cake"), separate objects on the cake
("decoration") and the board ("board"). This returns:

- cake:   0/255 per pixel, every tier's cut-out together
- labels: 0 = nothing, 1..254 = which decoration covers the pixel, 255 = board

The caller keeps the icing-colored pixels of the cake that no decoration covers
and decides whether the result is safe to show (genie.ph
src/lib/server/icingCutoutMask.ts).

Model: onnx-community/sam2.1-hiera-small-ONNX (Apache-2.0), the four int8 files
in sam2/. The photo step needs about 1.5-2 GB while it runs, so the sessions keep
no memory arena: that memory goes back after each photo. One photo at a time
(the lock is shared with MobileSAM in app.py).
"""
import os
import threading

import numpy as np
import onnxruntime as ort
from PIL import Image

SIZE = 1024
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# A decoration cut-out covering more than this share of the cake is SAM cutting out the cake itself: ignored.
MAX_DECORATION_SHARE = float(os.getenv("ICING_MAX_DECORATION_SHARE", "0.85"))
# A tier guess may stick out of its box by this share of what is inside; more is SAM grabbing the board or the
# background. 0.15 as in the C&M original (graded on 96 lab + 20 production cakes): 0.2 rescued one borderline
# genie cake but showed a wrong C&M cut-out that 0.15 hides (2026-12-05).
MAX_OUTSIDE = float(os.getenv("ICING_MAX_OUTSIDE", "0.15"))
BOARD_LABEL = 255
KINDS = ("cake", "decoration", "board")


def to_pixels(box_2d, width: int, height: int):
    """[ymin, xmin, ymax, xmax] on 0-1000 -> (x0, y0, x1, y1) photo pixels, rounded like JS Math.round."""
    ymin, xmin, ymax, xmax = (min(1000.0, max(0.0, float(v))) for v in box_2d)
    r = lambda v: int(np.floor(v + 0.5))  # noqa: E731
    return r(xmin / 1000 * width), r(ymin / 1000 * height), r(xmax / 1000 * width), r(ymax / 1000 * height)


def upsample(logits: np.ndarray, width: int, height: int) -> np.ndarray:
    """A low-resolution logit map -> boolean mask at the photo's size (bilinear, > 0 = inside)."""
    up = Image.fromarray(np.ascontiguousarray(logits, dtype=np.float32)).resize((width, height), Image.BILINEAR)
    return np.asarray(up) > 0


def pick_whole_cake(masks, box) -> np.ndarray:
    """Of SAM's guesses for a cake tier, the biggest one that stays inside the box (not just its border piping)."""
    x0, y0, x1, y1 = box
    best, best_inside = None, -1
    for m in masks:
        inside = int(m[y0:y1, x0:x1].sum())
        total = int(m.sum())
        if total - inside > MAX_OUTSIDE * max(1, inside):
            continue
        if inside > best_inside:
            best, best_inside = m, inside
    return best if best is not None else masks[0]


def combine(width: int, height: int, cake_masks, others):
    """Tier cut-outs -> cake; decoration/board cut-outs -> labels (first one wins). Returns (cake, labels, skipped)."""
    cake = np.zeros((height, width), bool)
    for m in cake_masks:
        cake |= m
    cake_count = int(cake.sum())
    labels = np.zeros((height, width), np.uint8)
    skipped = 0
    for index, (kind, m) in enumerate(others):
        if int((m & cake).sum()) > MAX_DECORATION_SHARE * max(1, cake_count):
            skipped += 1
            continue
        label = BOARD_LABEL if kind == "board" else min(254, index + 1)
        labels[m & (labels == 0)] = label
    return cake, labels, skipped


class IcingSam:
    def __init__(self, encoder_path: str, decoder_path: str, threads: int = 1, lock=None):
        self.encoder_path, self.decoder_path, self.threads = encoder_path, decoder_path, threads
        self.lock = lock or threading.Lock()
        self._sessions = None

    def sessions(self):
        """Loaded on first use, so the service only holds SAM 2.1 once someone asks for a cut-out."""
        if self._sessions is None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = ["CPUExecutionProvider"]
            self._sessions = (
                ort.InferenceSession(self.encoder_path, opts, providers=providers),
                ort.InferenceSession(self.decoder_path, opts, providers=providers),
            )
        return self._sessions

    def cutouts(self, im: Image.Image, boxes):
        """boxes: [{"kind", "box_2d"}] (already checked). Returns (cake bool HxW, labels uint8 HxW, skipped)."""
        width, height = im.size
        x = np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        with self.lock:
            encoder, decoder = self.sessions()
            emb = encoder.run(None, {"pixel_values": np.ascontiguousarray(x)})
            names = [o.name for o in encoder.get_outputs()]
            feeds = dict(zip(names, emb))

            def guesses(px):
                scaled = np.array([[[px[0] * SIZE / width, px[1] * SIZE / height, px[2] * SIZE / width, px[3] * SIZE / height]]], np.float32)
                scores, masks = decoder.run(["iou_scores", "pred_masks"], {
                    # Box-only prompt: one padding point (label -10 is ignored by SAM 2).
                    "input_points": np.zeros((1, 1, 1, 2), np.float32),
                    "input_labels": np.full((1, 1, 1), -10, np.int64),
                    "input_boxes": scaled,
                    **feeds,
                })
                return [upsample(m, width, height) for m in masks[0, 0]], scores[0, 0].tolist()

            cake_masks, others = [], []
            for b in boxes:
                px = to_pixels(b["box_2d"], width, height)
                masks, scores = guesses(px)
                if b["kind"] == "cake":
                    cake_masks.append(pick_whole_cake(masks, px))
                else:
                    others.append((b["kind"], masks[int(np.argmax(scores))]))
            del emb, feeds
        return combine(width, height, cake_masks, others)
