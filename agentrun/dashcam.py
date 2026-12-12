# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Dash Cam: for robots and long-running agents, whose input never stops.

Every decision is logged (it's small). The full-fidelity input (frames, sensor
readings) sits in a rolling buffer and is written only around a trigger: a failed
step, a near-miss, a Litmus failure, a run whose Genome mutated.

    >>> with RunLogger("runs", task="Move the sleigh to bay 3", agent="robot") as log:
    ...     cam = DashCam(log, seconds=5, after=2)
    ...     for t, frame, reading in robot.stream():
    ...         cam.observe(t, frame=frame, sensor=reading)
    ...         if reading["lidar_min_m"] < 0.5:
    ...             cam.trigger("near-miss")
    ...     cam.decide(t, decision="Path clear, driving forward", action={"v": 0.6})
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any

from .logger import RunLogger


class DashCam:
    def __init__(self, log: RunLogger, *, seconds: float = 30.0, after: float = 5.0):
        self.log = log
        self.seconds = seconds          # how much input to keep before a trigger
        self.after = after              # how long to keep writing after a trigger
        self._buf: deque[tuple[float, dict]] = deque()
        self._record_until = float("-inf")
        self._reason = ""
        self._decision = ""
        self._t = 0.0
        self.observed = 0
        self.saved = 0

    def observe(self, t: float, *, frame: Any = None, sensor: dict | None = None, **meta: Any) -> None:
        """Feed every observation. Kept in memory; written only around a trigger."""
        self._t = t
        self.observed += 1
        obs = {"frame": frame, "sensor": sensor, "meta": meta}
        if t <= self._record_until:
            self._write(t, obs)
            return
        self._buf.append((t, obs))
        while self._buf and self._buf[0][0] < t - self.seconds:
            self._buf.popleft()

    def decide(self, t: float, *, decision: str, action: Any = None, expected: str = "",
               outcome: str = "ok", sensor: dict | None = None) -> None:
        """Log a decision as a small text row, always."""
        self._decision = decision
        self.log.step(sensor=sensor or {}, action=action, decision=decision, expected=expected,
                      outcome=outcome, t=t, dashcam="decision")
        if outcome != "ok":
            self.trigger(f"outcome: {outcome}", t)

    def trigger(self, reason: str, t: float | None = None) -> None:
        """Write the buffer, and keep writing for `after` seconds."""
        self._reason = reason
        while self._buf:
            bt, obs = self._buf.popleft()
            self._write(bt, obs)
        now = t if t is not None else self._t
        self._record_until = max(self._record_until, now + self.after)

    def _write(self, t: float, obs: dict) -> None:
        sensor = obs["sensor"] or {}
        kwargs = {"frame": obs["frame"]} if obs["frame"] is not None else {"sensor": sensor}
        self.log.step(**kwargs, evidence_text=json.dumps(sensor) if obs["frame"] is not None else "",
                      decision=self._decision, outcome="ok", t=t, dashcam=self._reason, **obs["meta"])
        self.saved += 1
