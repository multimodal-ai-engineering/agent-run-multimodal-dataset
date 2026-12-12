# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Index logged runs: score each step and read each run's genome.

Per step (table steps_indexed):
  litmus     does the NEXT input match what the agent EXPECTED?   (low = failed its test)
  read       does the DECISION match the INPUT it had?             (low = misread)
  click      does the clicked element match the DECISION?          (low = misclicked)
  diagnosis  for a step that failed its test: misread, misclicked or misjudged

Per run (table runs_indexed):
  genome     the run as a sequence of step types, e.g. "ABC" (ask, ship, confirm); a step's
             type clusters its decision text with its action type, k picked by silhouette
  unusual    how far its sequence is from the agent's most typical one (z-score, high = mutation)

Text is compared with a small sentence-embedding model, pictures with CLIP. These
checks are cheap and rank steps for a person to read first; they are not a
verdict. For a stronger check, pass your own `text=` or `image=` embedder, or
replace `litmus_check` with a call to a vision-language model.
"""

from __future__ import annotations

import io
import json
import re

import lancedb
import numpy as np
import pyarrow as pa
from PIL import Image

from .logger import SCHEMA, TABLE

INDEXED = "steps_indexed"
RUNS = "runs_indexed"
LITMUS_MIN = 0.45   # text similarity below this fails the test (all-MiniLM-L6-v2 scale)
READ_MIN = 0.35     # decision vs input text below this counts as a misread
IMAGE_FAIL_Z = -1.0  # with no text to compare, a z-score this low within the run fails


class TextEmbedder:
    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def __call__(self, txts):
        return np.asarray(self.model.encode(list(txts), batch_size=64, normalize_embeddings=True), dtype=np.float32)


class ClipEmbedder:
    """Images and text in one space, for searching screens and checking pictures."""

    def __init__(self, model: str = "clip-ViT-B-32"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def images(self, imgs):
        return np.asarray(self.model.encode(imgs, batch_size=32, normalize_embeddings=True), dtype=np.float32)

    def texts(self, txts):
        return np.asarray(self.model.encode([t[:300] for t in txts], batch_size=64,
                                            normalize_embeddings=True), dtype=np.float32)


def _need_models():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise SystemExit('Embedding needs the extra: pip install "agent-run-dataset[embed]"') from e


_ROLE = {"link", "button", "banner", "textbox", "heading", "tab", "menuitem", "checkbox", "row", "text"}


def _words(s: str) -> set[str]:
    return {w[:4] for w in re.findall(r"[a-z0-9$]+", s.lower()) if len(w) >= 2 and w not in _ROLE}


def click_overlap(decision: str, target: str) -> float:
    """Share of the clicked element's words that the decision mentions (prefix match)."""
    t = _words(target)
    return len(t & _words(decision)) / len(t) if t else 1.0


def _z(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if mask.sum() >= 3:
        v = values[mask]
        sd = v.std()
        out[mask] = (v - v.mean()) / sd if sd > 1e-9 else 0.0
    return out


def index(path: str = "runs", text=None, image=None) -> int:
    """Score every logged step and read every run's genome. Returns the number of steps."""
    db = lancedb.connect(path)
    rows = db.open_table(TABLE).to_arrow().to_pylist()
    if not rows:
        return 0
    if text is None or image is None:
        _need_models()
    rows.sort(key=lambda r: (r["run_id"], r["step"]))
    text = text or TextEmbedder()
    image = image or ClipEmbedder()
    n = len(rows)
    actions = [json.loads(r["action"] or "{}") for r in rows]
    run_ids = np.array([r["run_id"] for r in rows])
    nxt = np.array([i + 1 if i + 1 < n and run_ids[i + 1] == run_ids[i] else -1 for i in range(n)])

    dec_t = text([r["decision"] or "" for r in rows])
    ev_t = text([r["evidence_text"] or "" for r in rows])
    exp_t = text([r["expected"] or "" for r in rows])
    # sensor readings and Dash Cam buffers are numbers, not language: the text checks skip them
    checkable = np.array([r["modality"] != "sensor" and '"dashcam"' not in (r["meta"] or "") for r in rows])
    has_txt = np.array([bool(r["evidence_text"]) for r in rows]) & checkable
    has_exp = np.array([bool(r["expected"]) for r in rows]) & checkable

    # pictures: CLIP vectors for search, and for checks when a step has no text
    img_dim = len(image.texts(["probe"])[0])
    img = np.zeros((n, img_dim), np.float32)
    has_img = np.zeros(n, bool)
    idx = [i for i, r in enumerate(rows) if r["modality"] in ("frame", "page") and r["evidence"]]
    if idx:
        img[idx] = image.images([Image.open(io.BytesIO(rows[i]["evidence"])).convert("RGB") for i in idx])
        has_img[idx] = True
    dec_c = image.texts([r["decision"] or "" for r in rows])
    exp_c = image.texts([r["expected"] or "" for r in rows])
    evidence_vec = np.where(has_img[:, None], img, image.texts([r["evidence_text"] or "" for r in rows]))

    dot = lambda a, b: np.einsum("ij,ij->i", a, b)
    j = np.where(nxt >= 0, nxt, 0)

    # litmus: what it expected vs the next input (text if the next step has it, else the picture)
    lit_txt = dot(exp_t, ev_t[j])
    lit_img_z = np.full(n, np.nan)
    for run in np.unique(run_ids):
        m = (run_ids == run) & has_exp & (nxt >= 0) & has_img[j] & ~has_txt[j] & checkable[j]
        lit_img_z = np.where(m, _z(dot(exp_c, img[j]), m), lit_img_z)
    litmus = np.full(n, np.nan)
    failed = np.zeros(n, bool)
    for i in range(n):
        if not has_exp[i] or nxt[i] < 0:
            continue
        if has_txt[j[i]]:
            litmus[i] = lit_txt[i]
            failed[i] = lit_txt[i] < LITMUS_MIN
        elif not np.isnan(lit_img_z[i]):
            litmus[i] = lit_img_z[i]
            failed[i] = lit_img_z[i] <= IMAGE_FAIL_Z

    # read: the decision vs the input it had
    read = np.where(has_txt, dot(dec_t, ev_t), np.nan)
    misread = has_txt & (read < READ_MIN)
    for run in np.unique(run_ids):
        m = (run_ids == run) & has_img & ~has_txt & checkable
        z = _z(dot(dec_c, img), m)
        misread |= m & (z <= IMAGE_FAIL_Z)
        read = np.where(m, z, read)

    # click: does the decision mention the element it clicked?
    click = np.array([click_overlap(r["decision"], str(a["target"])) if a.get("target") else np.nan
                      for r, a in zip(rows, actions)])

    diagnosis = []
    for i in range(n):
        if misread[i]:
            diagnosis.append("misread")      # decided on something its input didn't show
        elif failed[i] and not np.isnan(click[i]) and click[i] < 0.34:
            diagnosis.append("misclicked")   # decided well, the action landed elsewhere
        elif failed[i]:
            diagnosis.append("misjudged")    # read and acted fine, the world did something else
        else:
            diagnosis.append("")

    vec = pa.list_(pa.float32(), img_dim)
    schema = (SCHEMA.append(pa.field("evidence_vec", vec))
              .append(pa.field("litmus", pa.float32())).append(pa.field("read", pa.float32()))
              .append(pa.field("click", pa.float32())).append(pa.field("diagnosis", pa.string())))
    f = lambda x: None if np.isnan(x) else float(x)
    for i, r in enumerate(rows):
        r.update(evidence_vec=evidence_vec[i].tolist(), litmus=f(litmus[i]), read=f(read[i]),
                 click=f(click[i]), diagnosis=diagnosis[i])
    db.create_table(INDEXED, data=pa.Table.from_pylist(rows, schema=schema), mode="overwrite")

    _genome(db, rows, dec_t, actions)
    return n


def _kmeans(x: np.ndarray, k: int, iters: int = 25) -> np.ndarray:
    """Plain k-means on unit vectors, deterministic start (farthest-point)."""
    centres = [x[0]]
    for _ in range(1, k):
        d = np.min([1 - x @ c for c in centres], axis=0)
        centres.append(x[int(np.argmax(d))])
    c = np.stack(centres)
    for _ in range(iters):
        lab = np.argmax(x @ c.T, axis=1)
        for j in range(k):
            if (lab == j).any():
                v = x[lab == j].mean(0)
                c[j] = v / (np.linalg.norm(v) + 1e-9)
    return np.argmax(x @ c.T, axis=1)


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def action_kind(a: dict) -> str:
    """The kind of step the agent says it took: its action type, plus the tool name if any."""
    return f"{a.get('type', '')}:{a.get('name', '')}" if isinstance(a, dict) else ""


def _silhouette(x: np.ndarray, lab: np.ndarray, cap: int = 1500) -> float:
    """Mean silhouette on unit vectors (cosine distance); subsampled above `cap` points."""
    if len(x) > cap:
        keep = np.random.default_rng(0).choice(len(x), cap, replace=False)
        x, lab = x[keep], lab[keep]
    d = 1 - x @ x.T
    groups = {l: lab == l for l in np.unique(lab)}
    if len(groups) < 2:
        return -1.0
    s = np.zeros(len(x))
    for i in range(len(x)):
        same = groups[lab[i]].copy()
        same[i] = False
        if not same.any():
            continue  # a singleton scores 0
        a = d[i, same].mean()
        b = min(d[i, m].mean() for l, m in groups.items() if l != lab[i])
        s[i] = (b - a) / max(a, b, 1e-9)
    return float(s.mean())


def step_types(x: np.ndarray, max_k: int = 8) -> np.ndarray:
    """Cluster step vectors into step types, picking k (2..max_k) by silhouette."""
    n = len(x)
    if n < 3:
        return np.zeros(n, int)
    best, best_s = np.zeros(n, int), -2.0
    for k in range(2, min(max_k, n - 1) + 1):
        lab = _kmeans(x, k)
        sc = _silhouette(x, lab)
        if sc > best_s + 1e-6:
            best, best_s = lab, sc
    return best


def _genome(db, rows, dec_t, actions) -> None:
    """Each run becomes a sequence of step types (its genome). A step's type comes
    from what the agent decided to do and the kind of action it took (its action
    type and tool name): what it heard or saw is left out, because that varies
    with the topic of each run, not with the shape of the run. A run whose
    sequence is far from the agent's most typical sequence is a mutation."""
    unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
    kinds = [action_kind(a) for a in actions]
    out = []
    agents: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        agents.setdefault(r["agent"], []).append(i)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for agent, ix in agents.items():
        names = sorted({kinds[i] for i in ix})
        onehot = np.array([[kinds[i] == k for k in names] for i in ix], np.float32)
        lab = step_types(unit(np.hstack([dec_t[ix], onehot])))
        order: dict[int, str] = {}  # letters in order of first appearance: the usual run reads ABC...
        seq: dict[str, list[str]] = {}
        meta: dict[str, dict] = {}
        for i, l in zip(ix, lab):
            r = rows[i]
            letter = order.setdefault(int(l), letters[len(order) % 26])
            seq.setdefault(r["run_id"], []).append(letter)
            meta.setdefault(r["run_id"], {"task": r["task"], "steps": 0})["steps"] += 1
        genomes = {run: "".join(s) for run, s in seq.items()}
        runs = list(genomes)
        dist = np.full(len(runs), np.nan)
        if len(runs) >= 3:
            nd = lambda a, b: _edit(a, b) / max(len(a), len(b), 1)
            pair = np.array([[nd(genomes[a], genomes[b]) for b in runs] for a in runs])
            medoid = runs[int(np.argmin(pair.sum(1)))]
            dist = np.array([nd(genomes[run], genomes[medoid]) for run in runs])
        z = _z(dist, ~np.isnan(dist))
        for run, d, zz in zip(runs, dist, z):
            out.append({"run_id": run, "task": meta[run]["task"], "agent": agent, "steps": meta[run]["steps"],
                        "genome": genomes[run], "distance": None if np.isnan(d) else float(d),
                        "unusual": None if np.isnan(zz) else float(zz)})
    schema = pa.schema([("run_id", pa.string()), ("task", pa.string()), ("agent", pa.string()),
                        ("steps", pa.int32()), ("genome", pa.string()),
                        ("distance", pa.float32()), ("unusual", pa.float32())])
    db.create_table(RUNS, data=pa.Table.from_pylist(out, schema=schema), mode="overwrite")
