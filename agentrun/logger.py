# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Log every step of an agent run into one multimodal table.

One row per step, four parts on one timestamp: the INPUT the agent took in (a
screenshot, an audio clip, a document page, a sensor reading), the DECISION it
made, the ACTION it took, and the OUTCOME. Optionally, what it EXPECTED to see
next, which the Litmus check compares with the next input.

Logging has no model dependencies and never blocks on embedding, so it is safe
to leave on during a hackathon. Run `agentrun embed` afterwards to index.
"""

from __future__ import annotations

import io
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import lancedb
import pyarrow as pa
from PIL import Image

TABLE = "steps"

SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("task", pa.string()),
        ("agent", pa.string()),
        ("step", pa.int32()),
        ("ts", pa.float64()),
        # what the agent took in at this step
        ("modality", pa.string()),  # frame | audio | page | sensor | text
        ("evidence", pa.large_binary()),  # PNG/JPEG/WAV bytes; empty for sensor/text
        ("evidence_mime", pa.string()),
        ("evidence_text", pa.string()),  # a11y tree, transcript, OCR, sensor JSON, tool output
        # what the agent did and said
        ("action", pa.string()),  # JSON
        ("decision", pa.string()),  # what the agent decided, and why
        ("expected", pa.string()),  # Litmus: what it expects the next input to show
        ("outcome", pa.string()),  # "ok", "fail", or your own label
        ("meta", pa.string()),  # JSON
    ]
)

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
         ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".pdf": "application/pdf"}


def _image_bytes(img: Any) -> tuple[bytes, str]:
    """Accept a PIL image, numpy array, raw bytes or a file path."""
    if isinstance(img, (str, Path)):
        p = Path(img)
        return p.read_bytes(), _MIME.get(p.suffix.lower(), "application/octet-stream")
    if isinstance(img, (bytes, bytearray)):
        return bytes(img), "image/png"
    if not isinstance(img, Image.Image):  # numpy array (H, W, 3)
        img = Image.fromarray(img)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue(), "image/png"


def _file_bytes(src: Any, default_mime: str) -> tuple[bytes, str]:
    if isinstance(src, (str, Path)):
        p = Path(src)
        return p.read_bytes(), _MIME.get(p.suffix.lower(), default_mime)
    return bytes(src), default_mime


def has_table(db, name: str) -> bool:
    try:
        db.open_table(name)
        return True
    except Exception:
        return False


class RunLogger:
    """Append agent steps to a Lance dataset.

    >>> with RunLogger("runs", task="Buy a gift under $50") as log:
    ...     log.step(frame=screenshot, action={"type": "click", "x": 412, "y": 230},
    ...              decision="Add the scarf to the cart",
    ...              expected="Cart page with the scarf, subtotal $42", outcome="ok")

    redact: optional callable applied to every step before it is kept or written.
    It gets the step's input bytes (PNG/JPEG/WAV; b"" for text and sensor steps)
    and its evidence_text, and returns the redacted (bytes, evidence_text):

    >>> def redact(evidence: bytes, text: str) -> tuple[bytes, str]:
    ...     return blur_faces(evidence), EMAIL.sub("[email]", text)
    >>> RunLogger("runs", task="...", redact=redact)
    """

    def __init__(self, path: str | Path = "runs", *, task: str = "", agent: str = "",
                 run_id: str | None = None, flush_every: int = 25,
                 redact: Callable[[bytes, str], tuple[bytes, str]] | None = None):
        self.path = str(path)
        self.task = task
        self.agent = agent
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.flush_every = flush_every
        self.redact = redact
        self._rows: list[dict] = []
        self._step = 0
        self._db = lancedb.connect(self.path)

    # -- logging ---------------------------------------------------------------
    def step(self, *, frame: Any = None, audio: Any = None, page: Any = None,
             sensor: dict | None = None, text: str | None = None,
             evidence_text: str = "", action: Any = None, decision: str = "",
             expected: str = "", outcome: str = "ok", reasoning: str = "", **meta: Any) -> int:
        """Record one step. Pass exactly one input: frame, audio, page, sensor or text.

        For click actions, put the label of the element under the click in
        action["target"] (from your accessibility tree); Litmus uses it to tell a
        misclick from a bad decision. `reasoning=` is accepted as an alias of `decision=`.
        """
        decision = decision or reasoning
        given = {k: v for k, v in dict(frame=frame, audio=audio, page=page,
                                       sensor=sensor, text=text).items() if v is not None}
        if len(given) != 1:
            raise ValueError("pass exactly one of frame=, audio=, page=, sensor=, text=")
        modality, src = next(iter(given.items()))

        blob, mime = b"", ""
        if modality in ("frame", "page"):
            blob, mime = _image_bytes(src)
        elif modality == "audio":
            blob, mime = _file_bytes(src, "audio/wav")
        elif modality == "sensor":
            evidence_text = evidence_text or json.dumps(src, default=str)
        elif modality == "text":
            evidence_text = evidence_text or src

        if self.redact is not None:
            out = self.redact(blob, evidence_text or "")
            if not (isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], (bytes, bytearray))
                    and isinstance(out[1], str)):
                raise TypeError("redact must return (evidence_bytes, evidence_text)")
            blob, evidence_text = bytes(out[0]), out[1]

        self._rows.append(dict(
            run_id=self.run_id, task=self.task, agent=self.agent, step=self._step,
            ts=time.time(), modality=modality, evidence=blob, evidence_mime=mime,
            evidence_text=evidence_text or "",
            action=action if isinstance(action, str) else json.dumps(action or {}, default=str),
            decision=decision or "", expected=expected or "", outcome=outcome or "",
            meta=json.dumps(meta, default=str),
        ))
        self._step += 1
        if len(self._rows) >= self.flush_every:
            self.flush()
        return self._step - 1

    def flush(self) -> None:
        if not self._rows:
            return
        data = pa.Table.from_pylist(self._rows, schema=SCHEMA)
        if has_table(self._db, TABLE):
            self._db.open_table(TABLE).add(data)
        else:
            self._db.create_table(TABLE, data=data, schema=SCHEMA)
        self._rows = []

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
