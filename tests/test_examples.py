# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""The enterprise examples, end to end.

Fast tests use a small word-overlap embedder so CI needs no model download.
Tests marked `slow` use the real models (sentence-transformers + CLIP):
run them with `pytest -m slow`.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import lancedb
import numpy as np
import pytest

from agentrun import queries
from agentrun.embed import LITMUS_MIN, index

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
STOP = {"a", "an", "the", "to", "of", "and", "is", "it", "i", "my", "with", "for", "on", "in", "this",
        "that", "be", "any", "their", "they", "them", "your", "you", "me", "so", "can", "since"}
DIM = 512


def example(name: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _vec(t: str) -> np.ndarray:
    """Bag of word stems (first 5 letters), hashed: cosine similarity is word overlap."""
    v = np.zeros(DIM, np.float32)
    for w in re.findall(r"[a-z0-9]+", t.lower()):
        if w not in STOP:
            v[sum(map(ord, w[:5])) * 2654435761 % DIM] += 1.0
    v[0] += 0.2  # every text shares a little, as real embeddings do
    return v / np.linalg.norm(v)


class Words:
    def __call__(self, txts):
        return np.stack([_vec(t) for t in txts])


class WordsClip:
    def images(self, imgs):
        return np.stack([_vec("") for _ in imgs])

    def texts(self, txts):
        return Words()(txts)


def _flagged(path, run_id):
    return {r["step"]: r for r in queries.litmus(path, k=50, run_id=run_id)}


# -- Litmus: IT service desk -------------------------------------------------

def _check_service_desk(path, run_id, mod):
    found = _flagged(path, run_id)
    create = 6  # the create_ticket call that timed out
    assert mod.steps()[create]["action"]["name"] == "create_ticket"
    assert mod.steps()[create + 1]["text"] == "error: timeout"
    assert found[create]["litmus"] < LITMUS_MIN                 # failed its test
    assert found[create + 1]["diagnosis"] == "misread"          # "Your ticket is INC-4821" on a timeout
    assert set(found) == {create, create + 1}                   # the four normal tickets pass


def test_litmus_service_desk(tmp_path):
    mod = example("litmus_service_desk")
    path = str(tmp_path / "runs")
    run_id = mod.log_run(path)
    index(path, text=Words(), image=WordsClip())
    _check_service_desk(path, run_id, mod)


# -- Genome: contact center ---------------------------------------------------

def _check_contact_center(path, mod):
    ranked = queries.genome(path, agent=mod.AGENT, k=20)
    assert len(ranked) == 13
    assert ranked[0]["task"] == f"Account change: {mod.SKIPPED[0]}"
    assert ranked[0]["unusual"] > ranked[1]["unusual"] + 1.0
    assert len({r["genome"] for r in ranked[1:]}) == 1          # all twelve normal calls read alike


def test_genome_contact_center(tmp_path):
    mod = example("genome_contact_center")
    path = str(tmp_path / "runs")
    assert mod.log_calls(path) == 13
    index(path, text=Words(), image=WordsClip())
    _check_contact_center(path, mod)


# -- Dash Cam: warehouse robot --------------------------------------------------

def test_dashcam_warehouse(tmp_path):
    mod = example("dashcam_warehouse")
    path = str(tmp_path / "runs")
    cam = mod.run(path)
    assert cam.observed == mod.MINUTES * 60 * mod.HZ == 6000
    first, last = cam.near_miss_times[0], cam.near_miss_times[-1]
    rows = lancedb.connect(path).open_table("steps").to_arrow().to_pylist()
    frames = sorted(json.loads(r["meta"])["t"] for r in rows if r["modality"] == "frame")
    assert len(frames) == cam.saved
    assert frames[0] == pytest.approx(first - mod.BEFORE_S)
    assert frames[-1] == pytest.approx(last + mod.AFTER_S)
    expected = round((last - first + mod.BEFORE_S + mod.AFTER_S) * mod.HZ) + 1
    assert cam.saved == expected and cam.saved < 0.02 * cam.observed
    decisions = [r for r in rows if json.loads(r["meta"]).get("dashcam") == "decision"]
    assert len(decisions) == mod.MINUTES * 60                   # decisions are always logged


# -- the same checks with the real models -------------------------------------

@pytest.mark.slow
def test_examples_with_real_models(tmp_path):
    pytest.importorskip("sentence_transformers")
    path = str(tmp_path / "runs")
    sd, cc = example("litmus_service_desk"), example("genome_contact_center")
    run_id = sd.log_run(path)
    cc.log_calls(path)
    example("quickstart")  # importable without side effects
    index(path)
    _check_service_desk(path, run_id, sd)
    _check_contact_center(path, cc)
