# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Questions to ask of your runs."""

from __future__ import annotations

import lancedb

from .embed import INDEXED, RUNS, ClipEmbedder
from .logger import TABLE, has_table

COLS = ["run_id", "step", "modality", "action", "decision", "expected", "outcome",
        "read", "click", "litmus", "diagnosis"]


def _table(path: str, name: str = INDEXED):
    db = lancedb.connect(path)
    if not has_table(db, name):
        raise SystemExit("Run `agentrun embed` first.")
    return db.open_table(name)


def runs(path: str = "runs") -> list[dict]:
    t = lancedb.connect(path).open_table(TABLE).to_arrow()
    out: dict[str, dict] = {}
    for r in t.select(["run_id", "task", "agent", "outcome"]).to_pylist():
        d = out.setdefault(r["run_id"], {"run_id": r["run_id"], "task": r["task"], "agent": r["agent"],
                                         "steps": 0, "fails": 0})
        d["steps"] += 1
        d["fails"] += r["outcome"] != "ok"
    return list(out.values())


def litmus(path: str = "runs", k: int = 10, run_id: str | None = None, all_steps: bool = False) -> list[dict]:
    """Litmus: steps whose next input didn't match what the agent expected, worst first,
    each with a first-guess diagnosis (misread, misclicked or misjudged)."""
    rows = _table(path).to_arrow().select(COLS).to_pylist()
    if run_id:
        rows = [r for r in rows if r["run_id"] == run_id]
    rows = [r for r in rows if r["litmus"] is not None or r["diagnosis"]]
    if not all_steps:
        rows = [r for r in rows if r["diagnosis"]]
    return sorted(rows, key=lambda r: (r["litmus"] if r["litmus"] is not None else 9, r["step"]))[:k]


def misread(path: str = "runs", k: int = 10, run_id: str | None = None) -> list[dict]:
    """Steps where the decision agrees least with the input the agent had."""
    rows = _table(path).to_arrow().select(COLS).to_pylist()
    if run_id:
        rows = [r for r in rows if r["run_id"] == run_id]
    return sorted([r for r in rows if r["read"] is not None], key=lambda r: r["read"])[:k]


def genome(path: str = "runs", agent: str | None = None, k: int = 10) -> list[dict]:
    """Genome: runs whose sequence of step types breaks most from the agent's usual one."""
    rows = _table(path, RUNS).to_arrow().select(["run_id", "task", "agent", "steps", "genome", "distance", "unusual"]).to_pylist()
    if agent:
        rows = [r for r in rows if r["agent"] == agent]
    return sorted(rows, key=lambda r: -(r["unusual"] if r["unusual"] is not None else -99))[:k]


def search(query: str, path: str = "runs", k: int = 5, embedder=None,
           modalities: tuple[str, ...] = ("frame", "page")) -> list[dict]:
    """Find steps by what the agent was looking at: "a checkout page with an error".

    Searches screenshots and pages by default; pass modalities=("audio", "sensor", "text")
    to search transcripts and readings instead (scores across the two are not comparable).
    """
    vec = (embedder or ClipEmbedder()).texts([query])[0]
    where = "modality IN (" + ", ".join(f"'{m}'" for m in modalities) + ")"
    hits = (_table(path).search(vec, vector_column_name="evidence_vec")
            .metric("cosine").where(where, prefilter=True).limit(k).to_list())
    return [{c: h[c] for c in COLS} for h in hits]
