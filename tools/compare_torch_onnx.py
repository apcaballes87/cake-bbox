"""Compare ONNX MobileSAM masks (cake-bbox segment.py) with ultralytics PyTorch masks.

Usage: python compare_torch_onnx.py <cake-bbox dir> <models dir> <samples.json>
"""
import json
import statistics
import sys
import time

import numpy as np
from PIL import Image, ImageOps

repo, models, samples_path = sys.argv[1:4]
sys.path.insert(0, repo)
from segment import Segmenter  # noqa: E402
from ultralytics import SAM  # noqa: E402

seg = Segmenter(f"{models}/mobilesam_encoder_v0.2.0.onnx", f"{models}/mobilesam_box_decoder_v0.2.0.onnx", threads=2)
torch_sam = SAM(f"{models}/mobile_sam.pt")
samples = json.load(open(samples_path))
ious, times = [], []
for s in samples:
    im = ImageOps.exif_transpose(Image.open(s["path"])).convert("RGB")
    W, H = im.size
    b = np.array([bx["box_2d"] for bx in s["boxes"]], np.float32)
    xyxy = np.stack([b[:, 1] / 1000 * W, b[:, 0] / 1000 * H, b[:, 3] / 1000 * W, b[:, 2] / 1000 * H], 1)
    res = torch_sam.predict(np.asarray(im)[..., ::-1].copy(), bboxes=xyxy.tolist(), conf=0.0, verbose=False)[0]
    tm = res.masks.data.cpu().numpy().astype(np.uint8)  # (N, H, W)
    t = time.perf_counter()
    logits, scores, r, nw, nh = seg.masks(im, b.tolist())
    times.append(time.perf_counter() - t)
    for i, lg in enumerate(logits):
        # compare at the photo's own size, where ultralytics gives its masks
        om = np.asarray(Image.fromarray(lg.astype(np.float32), mode="F").resize((W, H), Image.BILINEAR)) > 0
        ref = tm[i] > 0
        inter, union = np.logical_and(om, ref).sum(), np.logical_or(om, ref).sum()
        ious.append(inter / union if union else 1.0)
    print(f"{s['id'][:8]} {W}x{H} boxes={len(s['boxes'])} onnx={times[-1]*1000:.0f}ms "
          f"iou_min={min(ious[-len(logits):]):.3f}")
print(f"\n{len(ious)} masks: IoU min {min(ious):.3f}, median {statistics.median(ious):.3f}, "
      f"mean {statistics.mean(ious):.3f}, under 0.95: {sum(i < 0.95 for i in ious)}")
print(f"ONNX encoder+decoder per photo (2 threads): median {statistics.median(times)*1000:.0f} ms, "
      f"max {max(times)*1000:.0f} ms")
