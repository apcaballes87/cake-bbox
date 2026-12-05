"""Export MobileSAM (ultralytics weights) to two ONNX files for cake-bbox.

1. Image encoder: image (1, 3, 1024, 1024), normalized RGB -> image_embeddings (1, 256, 64, 64).
2. Box decoder: image_embeddings + boxes (N, 4) xyxy in the 1024 input space
   -> low_res_masks (N, 1, 256, 256) logits, iou_predictions (N, 1).
   The prompt encoder is inside (box corners only, no mask input). It gives
   mask token 0, the same as ultralytics with multimask_output=False.

Usage: python export_mobilesam.py <out_dir> <version>
"""
import math
import os
import sys

import torch
import torch.nn as nn
from ultralytics import SAM

out_dir, version = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
sam = SAM("mobile_sam.pt").model.eval()


class BoxDecoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        pe = model.prompt_encoder
        self.md = model.mask_decoder
        self.register_buffer("gauss", pe.pe_layer.positional_encoding_gaussian_matrix.detach().clone())
        self.register_buffer("dense_pe", pe.get_dense_pe().detach().clone())  # (1, 256, 64, 64)
        corners = torch.cat([pe.point_embeddings[2].weight, pe.point_embeddings[3].weight], 0)
        self.register_buffer("corners", corners.detach().clone()[None])  # (1, 2, 256)
        self.register_buffer("no_mask", pe.no_mask_embed.weight.detach().clone().reshape(1, -1, 1, 1))
        self.size = float(pe.input_image_size[0])

    def forward(self, image_embeddings, boxes):
        md = self.md
        coords = (boxes + 0.5).reshape(-1, 2, 2) / self.size
        c = (2 * coords - 1) @ self.gauss
        c = 2 * math.pi * c
        sparse = torch.cat([torch.sin(c), torch.cos(c)], dim=-1) + self.corners  # (N, 2, 256)
        n = sparse.shape[0]
        out_tokens = torch.cat([md.iou_token.weight, md.mask_tokens.weight], 0)[None].expand(n, -1, -1)
        tokens = torch.cat([out_tokens, sparse], dim=1)
        src = image_embeddings.expand(n, -1, -1, -1) + self.no_mask
        pos = self.dense_pe.expand(n, -1, -1, -1)
        b, ch, h, w = src.shape
        hs, src = md.transformer(src, pos, tokens)
        iou_out = hs[:, 0, :]
        mask_out = hs[:, 1, :]  # mask token 0
        up = md.output_upscaling(src.transpose(1, 2).reshape(b, ch, h, w))
        b, ch, h, w = up.shape
        hyper = md.output_hypernetworks_mlps[0](mask_out)  # (N, ch)
        masks = (hyper[:, None, :] @ up.reshape(b, ch, h * w)).reshape(b, 1, h, w)
        iou = md.iou_prediction_head(iou_out)[:, 0:1]
        return masks, iou


enc_path = os.path.join(out_dir, f"mobilesam_encoder_{version}.onnx")
dec_path = os.path.join(out_dir, f"mobilesam_box_decoder_{version}.onnx")

with torch.no_grad():
    img = torch.randn(1, 3, 1024, 1024)
    torch.onnx.export(sam.image_encoder, (img,), enc_path, opset_version=17, dynamo=False,
                      input_names=["image"], output_names=["image_embeddings"])
    emb = sam.image_encoder(img)

    # LayerNorm2d reads x.shape[1:2], which the tracer cannot make constant
    # with a dynamic box count. Same math, written with mean/var (as in SAM).
    from ultralytics.nn.modules.transformer import LayerNorm2d

    def _ln2d(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]

    _orig_ln2d = LayerNorm2d.forward
    LayerNorm2d.forward = _ln2d
    dec = BoxDecoder(sam).eval()
    boxes = torch.tensor([[100.0, 120.0, 400.0, 500.0], [500.0, 200.0, 800.0, 700.0]])
    torch.onnx.export(dec, (emb, boxes), dec_path, opset_version=17, dynamo=False,
                      input_names=["image_embeddings", "boxes"],
                      output_names=["low_res_masks", "iou_predictions"],
                      dynamic_axes={"boxes": {0: "n"}, "low_res_masks": {0: "n"}, "iou_predictions": {0: "n"}})

    # Check the wrapper against ultralytics' own prompt encoder + mask decoder.
    m, s = dec(emb, boxes)
    LayerNorm2d.forward = _orig_ln2d
    sp, de = sam.prompt_encoder(points=None, boxes=boxes, masks=None)
    ref_m, ref_s = sam.mask_decoder(image_embeddings=emb, image_pe=sam.prompt_encoder.get_dense_pe(),
                                    sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=False)
    print("wrapper vs ultralytics: max mask diff", float((m - ref_m).abs().max()),
          "max score diff", float((s - ref_s).abs().max()))

for p in (enc_path, dec_path):
    print(p, round(os.path.getsize(p) / 1e6, 1), "MB")
