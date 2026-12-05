"""Tests for /icing-cutouts and the SAM 2.1 helpers in icing.py.

Run from the repo root: pytest
The API test that runs SAM 2.1 needs the four files in sam2/.
"""
import base64
import io
import os
import sys
import threading

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ["API_KEY"] = "test-key"

from icing import BOARD_LABEL, combine, pick_whole_cake, to_pixels, upsample  # noqa: E402

HEADERS = {"X-API-Key": "test-key"}


# ---------- helpers ----------

def test_box_2d_becomes_photo_pixels_rounded_like_js():
    assert to_pixels([250, 100, 750, 900], 768, 1024) == (77, 256, 691, 768)
    assert to_pixels([700, 0, 1200, 1000], 768, 1024) == (0, 717, 768, 1024)  # clamped to the photo


def test_upsample_positive_logits_are_inside():
    mask = upsample(np.array([[-1, 1], [-1, 1]], np.float32), 4, 2)
    assert mask.tolist() == [[False, False, True, True], [False, False, True, True]]


def make(fn, w=10, h=10):
    return np.array([[fn(x, y) for x in range(w)] for y in range(h)], bool)


def test_takes_the_biggest_guess_that_stays_inside_the_cake_box():
    border = make(lambda x, y: y == 8 and 2 <= x < 8)
    whole = make(lambda x, y: 2 <= x < 8 and 2 <= y < 9)
    spills = make(lambda x, y: True)
    assert pick_whole_cake([border, spills, whole], (2, 2, 8, 9)) is whole


def test_falls_back_to_the_first_guess_when_all_spill():
    a, b = make(lambda x, y: True), make(lambda x, y: x < 9)
    assert pick_whole_cake([a, b], (4, 4, 6, 6)) is a


def test_combine_labels_decorations_and_board_and_skips_whole_cake_ones():
    cake = make(lambda x, y: x < 8)
    topper = make(lambda x, y: x < 2 and y < 2)
    everything = make(lambda x, y: x < 8)  # SAM cut out the cake itself: ignored
    board = make(lambda x, y: y == 9)
    c, labels, skipped = combine(10, 10, [cake], [("decoration", topper), ("decoration", everything), ("board", board)])
    assert skipped == 1
    assert c.sum() == 80
    assert labels[0, 0] == 1 and labels[9, 5] == BOARD_LABEL and labels[5, 5] == 0


def test_first_decoration_wins_where_two_overlap():
    a, b = make(lambda x, y: x < 3), make(lambda x, y: x < 6)
    _, labels, _ = combine(10, 10, [make(lambda x, y: True)], [("decoration", a), ("decoration", b)])
    assert labels[0, 1] == 1 and labels[0, 4] == 2


def test_both_sam_models_share_one_lock():
    import app as app_module

    if app_module.segmenter is None or app_module.icing is None:
        pytest.skip("models not present")
    assert app_module.icing.lock is app_module.segmenter.lock
    assert isinstance(app_module.ML_LOCK, type(threading.Lock()))


# ---------- API ----------

needs_icing = pytest.mark.skipif(
    not os.path.exists(os.path.join(ROOT, "sam2", "vision_encoder_int8.onnx")), reason="SAM 2.1 files not present")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    import app as app_module

    return TestClient(app_module.app)


def cake_photo(w=480, h=360):
    """Grey background, a pink 'cake' rectangle, a blue 'topper' disc on it, a white board under it."""
    im = Image.new("RGB", (w, h), (200, 200, 205))
    d = ImageDraw.Draw(im)
    d.rectangle([60, 300, 420, 340], fill=(250, 250, 250))
    d.rectangle([100, 120, 380, 300], fill=(240, 160, 190))
    d.ellipse([200, 140, 260, 200], fill=(30, 60, 180))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def b2d(x0, y0, x1, y1, w=480, h=360):
    return [y0 / h * 1000, x0 / w * 1000, y1 / h * 1000, x1 / w * 1000]


BOXES = [
    {"kind": "cake", "box_2d": b2d(95, 115, 385, 305)},
    {"kind": "decoration", "box_2d": b2d(195, 135, 265, 205)},
    {"kind": "board", "box_2d": b2d(55, 295, 425, 345)},
]


@pytest.fixture()
def serve_photo(monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "fetch_url", lambda url: cake_photo())


def decode(b64):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))))


def test_icing_needs_the_api_key(client, serve_photo):
    assert client.post("/icing-cutouts", json={"url": "https://x/a.png", "boxes": BOXES}).status_code == 401


@pytest.mark.parametrize("boxes,why", [
    ([], "list"),
    ([{"kind": "decoration", "box_2d": b2d(195, 135, 265, 205)}], "cake box"),
    ([{"kind": "toy", "box_2d": b2d(1, 1, 50, 50)}], "kind"),
    ([{"kind": "cake", "box_2d": [0, 0, 0, 0]}], "box_2d"),
    ([{"kind": "cake", "box_2d": b2d(1, 1, 50, 50)}] * 13, "too many"),
])
def test_bad_boxes_are_refused(client, serve_photo, boxes, why):
    import app as app_module

    if app_module.icing is None:
        pytest.skip("SAM 2.1 files not present")
    r = client.post("/icing-cutouts", json={"url": "https://x/a.png", "boxes": boxes}, headers=HEADERS)
    assert r.status_code == 400 and why in r.json()["detail"]


def test_icing_url_must_be_http(client):
    import app as app_module

    if app_module.icing is None:
        pytest.skip("SAM 2.1 files not present")
    r = client.post("/icing-cutouts", json={"url": "file:///etc/passwd", "boxes": BOXES}, headers=HEADERS)
    assert r.status_code == 400


@needs_icing
def test_takes_an_uploaded_file_too(client):
    import json as _json

    r = client.post("/icing-cutouts", files={"file": ("a.png", cake_photo(), "image/png")},
                    data={"boxes": _json.dumps(BOXES)}, headers=HEADERS)
    assert r.status_code == 200, r.text
    assert decode(r.json()["cake_png"])[250, 300] == 255


def test_file_without_boxes_is_refused(client):
    import app as app_module

    if app_module.icing is None:
        pytest.skip("SAM 2.1 files not present")
    r = client.post("/icing-cutouts", files={"file": ("a.png", cake_photo(), "image/png")}, headers=HEADERS)
    assert r.status_code == 400 and "boxes" in r.json()["detail"]


@needs_icing
def test_cuts_out_the_cake_topper_and_board(client, serve_photo):
    r = client.post("/icing-cutouts", json={"url": "https://x/a.png", "boxes": BOXES}, headers=HEADERS)
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["width"], body["height"]) == (480, 360) and body["model"].startswith("sam2.1")
    cake, labels = decode(body["cake_png"]), decode(body["labels_png"])
    assert cake.shape == labels.shape == (360, 480)
    assert cake[250, 300] == 255  # pink cake body
    assert cake[20, 20] == 0  # background
    assert labels[170, 230] == 1  # the blue topper
    assert labels[320, 240] == BOARD_LABEL
    assert labels[250, 300] == 0
