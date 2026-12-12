# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Redaction for RunLogger: mask secrets before a step is kept or written.

    >>> from agentrun import RunLogger
    >>> from agentrun.redact import redactor
    >>> RunLogger("runs", task="...", redact=redactor())               # text masking only
    >>> RunLogger("runs", task="...", redact=redactor(image=blur_pii))  # plus your image redactor

The built-in text masking is a simple, pattern-based safety net. It catches
things that look like API keys and tokens, "password: ..." style values and
long runs of digits (card, account and phone numbers). It does not find names,
addresses or free-form personal data, and it does nothing to pixels.

Image redaction is a plug-in: pass `image=`, a function that takes the step's
input bytes (PNG or JPEG for frame and page steps, WAV for audio, b"" for text
and sensor steps) and returns redacted bytes. Use it to black out regions from
your accessibility tree, blur faces, or run OCR and mask what matches.
"""

from __future__ import annotations

import re
from typing import Callable

MASK = "[redacted]"

_PATTERNS = [
    # well-known key and token shapes
    re.compile(r"\b(?:sk|pk|rk)-(?:[a-z0-9]+-)*[A-Za-z0-9_\-]{16,}"),   # sk-..., sk-proj-..., sk-ant-...
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                                 # AWS access key id
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}"),  # GitHub tokens
    re.compile(r"\bxox[abpors]-[A-Za-z0-9\-]{10,}"),                     # Slack tokens
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),                           # Google API key
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JWT
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}"),
    # long random-looking strings with letters and digits (generic keys)
    re.compile(r"\b(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9_\-]{32,}\b"),
    # long digit runs, allowing spaces or dashes between groups: cards, accounts, phone numbers
    re.compile(r"(?<![\w-])\d(?:[ \-]?\d){8,}(?![\w-])"),
]

# key: value, key=value, key "value" for password-like keys
_SECRET_VALUE = re.compile(
    r"(?i)\b(password|passwd|pwd|passcode|pin|secret|api[_\- ]?key|access[_\- ]?token|auth[_\- ]?token|token)"
    r"(\s*[:=]\s*|\s+is\s+)(\"[^\"]*\"|'[^']*'|\S+)")


def mask_text(text: str) -> str:
    """Mask API-key-like strings, password-style values and long digit runs."""
    if not text:
        return text
    text = _SECRET_VALUE.sub(lambda m: f"{m.group(1)}{m.group(2)}{MASK}", text)
    for p in _PATTERNS:
        text = p.sub(MASK, text)
    return text


def redactor(text: Callable[[str], str] | None = mask_text,
             image: Callable[[bytes], bytes] | None = None) -> Callable[[bytes, str], tuple[bytes, str]]:
    """Build a `redact=` callable for RunLogger.

    text:  str -> str, applied to evidence_text (default: mask_text; None to skip)
    image: bytes -> bytes, applied to non-empty input bytes. This is the place to plug
           in image (or audio) redaction; the default leaves bytes unchanged.
    """
    def redact(evidence: bytes, evidence_text: str) -> tuple[bytes, str]:
        if image is not None and evidence:
            evidence = image(evidence)
        if text is not None:
            evidence_text = text(evidence_text)
        return evidence, evidence_text

    return redact
