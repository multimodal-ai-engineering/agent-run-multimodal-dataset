# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Runs offline: small fake embedders stand in for the real models."""

import json

import numpy as np
from PIL import Image

from agentrun import DashCam, RunLogger, export, queries
from agentrun.embed import click_overlap, index

WORDS = ["cart", "declined", "confirm", "scarf", "clear", "refund"]


def _bag(t: str) -> np.ndarray:
    v = np.array([1.0 if w in t.lower() else 0.0 for w in WORDS] + [0.3])
    return v / np.linalg.norm(v)


class FakeText:
    def __call__(self, txts):
        return np.stack([_bag(t) for t in txts]).astype(np.float32)


class FakeClip:
    def images(self, imgs):
        return np.stack([_bag("declined" if np.asarray(i)[..., 0].mean() > 200 else "") for i in imgs]).astype(np.float32)

    def texts(self, txts):
        return FakeText()(txts)


def _log(path):
    grey = Image.new("RGB", (200, 100), (200, 200, 200))
    with RunLogger(path, task="buy a scarf", agent="shop") as log:
        log.step(frame=grey, evidence_text="scarf page, add to cart", decision="add the scarf to the cart",
                 expected="cart with the scarf", action={"type": "click", "target": "button 'Add to cart'"})
        log.step(frame=grey, evidence_text="cart: scarf", decision="the cart has the scarf, pay now",
                 expected="confirm page", action={"type": "click", "target": "button 'Pay'"})
        log.step(frame=grey, evidence_text="payment declined", decision="order confirmed, done",
                 expected="confirm page", action={"type": "click", "target": "banner 'home'"})
        log.step(frame=grey, evidence_text="payment declined", decision="declined, retry")
    for n in range(4):
        with RunLogger(path, task=f"call {n}", agent="voice") as log:
            heard = "refund refund refund" if n == 3 else "order a scarf, ship to cart"
            log.step(text=heard, decision="refund" if n == 3 else "scarf order")


def test_litmus_genome_exports(tmp_path):
    path = str(tmp_path / "runs")
    _log(path)
    assert index(path, text=FakeText(), image=FakeClip()) == 8

    found = {r["step"]: r["diagnosis"] for r in queries.litmus(path)}
    assert found.get(2) == "misread"       # says confirmed on a declined screen
    assert found.get(1) == "misjudged"     # expected a confirmation, got declined
    assert 0 not in found                  # expected the cart, got the cart

    assert queries.genome(path, agent="voice", k=1)[0]["task"] == "call 3"

    assert export.eval_set(str(tmp_path / "x/eval.jsonl"), path) == 2
    lines = (tmp_path / "x/ft.jsonl")
    assert export.finetune(str(lines), path) >= 2
    assert json.loads(lines.read_text().splitlines()[0])["messages"][1]["role"] == "assistant"
    html = tmp_path / "x/replay.html"
    export.replay(str(html), path, run_id=queries.runs(path)[0]["run_id"])
    assert "misread" in html.read_text()


def test_click_overlap():
    assert click_overlap("Opening the Merino Scarf, $42.", "link 'Merino Scarf $42'") == 1.0
    assert click_overlap("Opening the Merino Scarf, $42.", "link 'Cashmere Wrap $96'") == 0.0


def test_dashcam_saves_only_around_trigger(tmp_path):
    with RunLogger(str(tmp_path / "runs"), task="drive", agent="robot") as log:
        cam = DashCam(log, seconds=1, after=0.5)
        for i in range(100):
            t = i / 10
            cam.observe(t, sensor={"lidar": 0.2 if i == 50 else 3.0})
            if i == 50:
                cam.trigger("near-miss", t)
    assert cam.observed == 100 and 10 <= cam.saved <= 17


def test_one_input_per_step(tmp_path):
    log = RunLogger(str(tmp_path))
    try:
        log.step(decision="nothing")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_redact_runs_on_every_step_before_write(tmp_path):
    import io
    import re

    email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
    seen = []

    def redact(evidence: bytes, text: str):
        seen.append(text)
        if evidence:  # black out the whole frame
            im = Image.open(io.BytesIO(evidence))
            buf = io.BytesIO()
            Image.new("RGB", im.size, (0, 0, 0)).save(buf, format="PNG")
            evidence = buf.getvalue()
        return evidence, email.sub("[email]", text)

    path = str(tmp_path / "runs")
    screen = Image.new("RGB", (40, 20), (250, 250, 250))
    with RunLogger(path, task="t", redact=redact) as log:
        log.step(frame=screen, evidence_text="signed in as ada@example.com", decision="d")
        log.step(text="tool: user grace@example.org created", decision="d")
        cam = DashCam(log, seconds=0.2, after=0.1)
        for i in range(5):
            cam.observe(i / 10, frame=screen, sensor={"note": "ops@example.com"})
        cam.trigger("check", 0.4)

    import lancedb
    rows = lancedb.connect(path).open_table("steps").to_arrow().to_pylist()
    assert len(seen) == len(rows) >= 4
    for r in rows:
        assert "@example" not in r["evidence_text"]
        if r["evidence"]:
            assert np.asarray(Image.open(io.BytesIO(r["evidence"]))).max() == 0


def test_redact_must_return_bytes_and_text(tmp_path):
    log = RunLogger(str(tmp_path), redact=lambda b, t: t)
    try:
        log.step(text="x")
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError")


def test_builtin_text_redactor():
    from agentrun.redact import MASK, mask_text, redactor

    fake_key = "sk-" + "proj-" + "abcDEF" + "0" * 20          # built at runtime so scanners don't flag the source
    fake_aws = "AKIA" + "X" * 16
    s = mask_text(f"key {fake_key} and {fake_aws}, "
                  "password: hunter2, card 4242 4242 4242 4242, call 415-555-0182-99, ticket INC-4821, $42")
    for leaked in ("sk-proj", "AKIA", "hunter2", "4242 4242", "415-555"):
        assert leaked not in s, s
    assert "password: " + MASK in s and "INC-4821" in s and "$42" in s
    assert mask_text("Merino Scarf $42, order 1042") == "Merino Scarf $42, order 1042"

    calls = []
    r = redactor(image=lambda b: calls.append(b) or b"masked")
    assert r(b"png", "pwd=abc") == (b"masked", "pwd=" + MASK)
    assert r(b"", "x") == (b"", "x") and calls == [b"png"]   # the image hook skips empty inputs
