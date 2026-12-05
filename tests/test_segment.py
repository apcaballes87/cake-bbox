"""Tests for /segment, the contour tracer and the polygon simplifier.

Run from the repo root: pytest
The API tests need the three ONNX files in the repo root.
"""
import io
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ["API_KEY"] = "test-key"

from segment import largest_outer_contour, outer_contours, simplify_closed  # noqa: E402


def shoelace(p):
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


# ---------- contour tracer ----------

def test_square_contour_is_its_corners():
    m = np.zeros((10, 10), bool)
    m[2:5, 3:7] = True  # 3 rows, 4 columns
    c = largest_outer_contour(m)
    assert sorted(map(tuple, c.tolist())) == sorted([(3, 2), (7, 2), (7, 5), (3, 5)])
    assert shoelace(c) == pytest.approx(12)


def test_keeps_the_largest_blob():
    m = np.zeros((40, 40), bool)
    m[2:6, 2:6] = True  # 16 px
    m[10:30, 10:30] = True  # 400 px
    c = largest_outer_contour(m)
    assert shoelace(c) == pytest.approx(400)
    assert c[:, 0].min() == 10 and c[:, 0].max() == 30


def test_outer_contour_of_a_ring_includes_the_hole():
    m = np.zeros((30, 30), bool)
    m[5:25, 5:25] = True
    m[10:20, 10:20] = False  # hole
    c = largest_outer_contour(m)
    assert shoelace(c) == pytest.approx(400)


def test_diagonal_pixels_are_joined():
    m = np.zeros((6, 6), bool)
    m[1, 1] = m[2, 2] = m[3, 3] = True
    c = largest_outer_contour(m)
    assert shoelace(c) == pytest.approx(3)


def test_mask_touching_the_edge():
    m = np.ones((8, 8), bool)
    c = largest_outer_contour(m)
    assert shoelace(c) == pytest.approx(64)
    assert c.min() == 0 and c.max() == 8


def test_empty_mask_has_no_contour():
    assert largest_outer_contour(np.zeros((5, 5), bool)) is None
    assert outer_contours(np.zeros((5, 5), bool)) == []


def test_outer_contours_lists_every_part_largest_first_without_holes():
    m = np.zeros((40, 40), bool)
    m[2:6, 2:6] = True  # 16 px
    m[10:30, 10:30] = True  # 400 px, with a hole
    m[15:20, 15:20] = False
    areas = [round(a) for a, _ in outer_contours(m)]
    assert areas == [400, 16]


# ---------- simplifier ----------

def test_simplify_keeps_shape_with_few_points():
    t = np.linspace(0, 2 * np.pi, 800, endpoint=False)
    circle = np.stack([100 + 50 * np.cos(t), 100 + 50 * np.sin(t)], 1)
    out = simplify_closed(circle, 60)
    assert 8 <= len(out) <= 60
    assert shoelace(out) == pytest.approx(shoelace(circle), rel=0.03)


def test_simplify_leaves_small_polygons_alone():
    sq = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], float)
    assert np.array_equal(simplify_closed(sq, 60), sq)


# ---------- API ----------

needs_models = pytest.mark.skipif(
    not os.path.exists(os.path.join(ROOT, "mobilesam_encoder_v0.2.0.onnx")), reason="ONNX models not present")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    import app as app_module

    return TestClient(app_module.app)


def photo(w=640, h=480):
    """A plain background with a dark disc (the 'topper') in a known place."""
    im = Image.new("RGB", (w, h), (235, 225, 210))
    ImageDraw.Draw(im).ellipse([200, 120, 360, 280], fill=(40, 60, 160))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


DISC_BOX = [int(110 / 480 * 1000), int(190 / 640 * 1000), int(290 / 480 * 1000), int(370 / 640 * 1000)]
HEADERS = {"X-API-Key": "test-key"}


@needs_models
def test_health_reports_segment(client):
    body = client.get("/health").json()
    assert body["ok"] and body["segment"] and body["version"] == "0.4.0" and body["icing"]


@needs_models
def test_segment_needs_the_api_key(client):
    r = client.post("/segment", files={"file": ("a.png", photo(), "image/png")},
                    data={"boxes": json.dumps([{"id": "a", "box_2d": DISC_BOX}])})
    assert r.status_code == 401


@needs_models
def test_segment_outlines_the_disc(client):
    boxes = [{"id": "disc:0", "box_2d": DISC_BOX}]
    r = client.post("/segment", headers=HEADERS, files={"file": ("a.png", photo(), "image/png")},
                    data={"boxes": json.dumps(boxes)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["count"] == 1 and body["model"] == "mobilesam-onnx-v0.4.0"
    out = body["outlines"][0]
    assert out["id"] == "disc:0" and out["empty"] is False
    assert 3 <= len(out["polygon"]) <= 60
    pts = np.array(out["polygon"])
    assert pts.min() >= 0 and pts.max() <= 1
    # the disc spans x 200-360 of 640 and y 120-280 of 480
    assert pts[:, 0].min() == pytest.approx(200 / 640, abs=0.03)
    assert pts[:, 0].max() == pytest.approx(360 / 640, abs=0.03)
    assert pts[:, 1].min() == pytest.approx(120 / 480, abs=0.03)
    assert pts[:, 1].max() == pytest.approx(280 / 480, abs=0.03)
    # disc area / box area = pi/4 * (160*160) / (180*180)
    assert out["area_share"] == pytest.approx(np.pi / 4 * (160 / 180) ** 2, abs=0.08)


def two_discs():
    im = Image.new("RGB", (640, 480), (235, 225, 210))
    d = ImageDraw.Draw(im)
    d.ellipse([200, 160, 280, 240], fill=(40, 60, 160))
    d.ellipse([360, 160, 440, 240], fill=(40, 60, 160))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


TWO_DISC_BOX = [int(140 / 480 * 1000), int(180 / 640 * 1000), int(260 / 480 * 1000), int(460 / 640 * 1000)]


@needs_models
def test_parts_all_keeps_every_part(client):
    boxes = [{"id": "all", "box_2d": TWO_DISC_BOX, "parts": "all"}, {"id": "largest", "box_2d": TWO_DISC_BOX}]
    r = client.post("/segment", headers=HEADERS, files={"file": ("a.png", two_discs(), "image/png")},
                    data={"boxes": json.dumps(boxes)})
    assert r.status_code == 200, r.text
    every, largest = r.json()["outlines"]
    if every["empty"]:
        pytest.skip("MobileSAM gave no mask for two separate discs")
    assert len(largest["polygons"]) == 1 and largest["polygon"] == largest["polygons"][0]
    assert len(every["polygons"]) >= len(largest["polygons"])
    assert sum(len(p) for p in every["polygons"]) <= 160
    assert every["polygon"] == every["polygons"][0]


@needs_models
def test_parts_must_be_known(client):
    r = client.post("/segment", headers=HEADERS, files={"file": ("a.png", photo(), "image/png")},
                    data={"boxes": json.dumps([{"id": "a", "box_2d": DISC_BOX, "parts": "some"}])})
    assert r.status_code == 400


@needs_models
def test_bad_boxes_are_skipped_not_run(client):
    boxes = [
        {"id": "zero", "box_2d": [0, 0, 0, 0]},
        {"id": "flipped", "box_2d": [500, 500, 400, 600]},
        {"id": "short", "box_2d": [1, 2, 3]},
        {"id": "good", "box_2d": DISC_BOX},
    ]
    r = client.post("/segment", headers=HEADERS, files={"file": ("a.png", photo(), "image/png")},
                    data={"boxes": json.dumps(boxes)})
    assert r.status_code == 200, r.text
    outs = r.json()["outlines"]
    assert [o["id"] for o in outs] == ["zero", "flipped", "short", "good"]
    assert all(o["empty"] and o.get("skipped") == "bad box" for o in outs[:3])
    assert outs[3]["empty"] is False


@needs_models
def test_more_than_30_boxes_is_refused(client):
    boxes = [{"id": str(i), "box_2d": DISC_BOX} for i in range(31)]
    r = client.post("/segment", headers=HEADERS, files={"file": ("a.png", photo(), "image/png")},
                    data={"boxes": json.dumps(boxes)})
    assert r.status_code == 400 and "30" in r.json()["detail"]


@needs_models
def test_missing_boxes_is_refused(client):
    r = client.post("/segment", headers=HEADERS, files={"file": ("a.png", photo(), "image/png")})
    assert r.status_code == 400


@needs_models
def test_url_must_be_http(client):
    r = client.post("/segment", headers=HEADERS, json={"url": "file:///etc/passwd", "boxes": [{"id": "a", "box_2d": DISC_BOX}]})
    assert r.status_code == 400


@needs_models
def test_detect_still_works(client):
    r = client.post("/detect", headers=HEADERS, files={"file": ("a.png", photo(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"count", "cakes", "width", "height", "needs_fallback", "ms"}
    assert body["width"] == 640 and body["height"] == 480
