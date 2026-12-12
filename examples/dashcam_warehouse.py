# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Dash Cam on a warehouse robot: 10 Hz for 10 minutes, one forklift near-miss.

    python examples/dashcam_warehouse.py        # prints frames observed vs saved

An autonomous picking robot drives the aisles for 10 simulated minutes, taking
in a camera frame and a lidar reading 10 times a second: 6,000 observations.
Its decisions (one a second) are always logged as small rows. Camera frames and
lidar readings sit in a rolling 5-second buffer. When a forklift cuts across the
aisle and lidar drops under 0.4 m, the Dash Cam writes the 5 seconds before
and keeps recording until 2 seconds after the last reading under 0.4 m.
Everything else is dropped.

No models needed; nothing here is embedded.
"""

from __future__ import annotations

import sys

from PIL import Image, ImageDraw

from agentrun import DashCam, RunLogger

AGENT = "picker-bot"
HZ = 10
MINUTES = 10
BEFORE_S, AFTER_S = 5, 2
NEAR_MISS_M = 0.4
FORKLIFT_AT = 372.0   # seconds into the run the forklift cuts across
FORKLIFT_FOR = 1.5    # seconds the forklift is in the robot's path


def frame(t: float, gap_m: float | None) -> Image.Image:
    """A small top-down camera view: aisle shelving, the robot, and the forklift when it's there."""
    im = Image.new("RGB", (160, 96), "#eceae4")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 160, 14], fill="#8a7f6a")
    d.rectangle([0, 82, 160, 96], fill="#8a7f6a")
    x = 40
    d.rectangle([x - 8, 40, x + 8, 56], fill="#2a6fdb")          # robot
    if gap_m is not None:
        fx = x + 12 + int(gap_m * 60)
        d.rectangle([fx, 30, fx + 22, 66], fill="#f2a900")        # forklift
    d.text((4, 2), f"t={t:6.1f}s", fill="white")
    return im


def lidar_at(t: float) -> tuple[float, float | None]:
    """Nearest obstacle ahead in metres, and how close the forklift is (None if absent)."""
    dt = t - FORKLIFT_AT
    if 0 <= dt < FORKLIFT_FOR:
        gap = 0.25 + abs(dt - FORKLIFT_FOR / 2) * 0.4   # closes to 0.25 m mid-crossing
        return round(gap, 2), gap
    return 2.5 + 0.3 * ((int(t * HZ) * 7) % 5) / 5, None  # the aisle ahead, with a little jitter


def run(path: str = "runs") -> DashCam:
    with RunLogger(path, task="Pick orders in aisles 4 to 9", agent=AGENT, flush_every=200) as log:
        cam = DashCam(log, seconds=BEFORE_S, after=AFTER_S)
        cam.near_miss_times: list[float] = []
        for i in range(MINUTES * 60 * HZ):
            t = i / HZ
            lidar, gap = lidar_at(t)
            reading = {"t": round(t, 1), "lidar_min_m": lidar, "speed_mps": 1.2}
            cam.observe(t, frame=frame(t, gap), sensor=reading)
            if lidar < NEAR_MISS_M:
                cam.near_miss_times.append(t)
                cam.trigger(f"near-miss: forklift, lidar {lidar} m", t)
            if i % HZ == 0:  # one decision a second
                clear = lidar > 1.0
                cam.decide(t, decision="Aisle ahead is clear, continuing to the next pick." if clear
                           else "Obstacle crossing ahead, braking.",
                           action={"type": "drive", "v": 1.2 if clear else 0.0},
                           expected="Lidar stays over 1 m ahead", sensor=reading)
    return cam


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "runs"
    cam = run(path)
    first, last = cam.near_miss_times[0], cam.near_miss_times[-1]
    print(f"{AGENT}: {MINUTES} min at {HZ} Hz")
    print(f"  near-miss: lidar under {NEAR_MISS_M} m from t={first:.1f}s to t={last:.1f}s")
    print(f"  frames observed: {cam.observed}")
    print(f"  frames saved:    {cam.saved}  ({BEFORE_S}s before to {AFTER_S}s after the near-miss, "
          f"{100 * cam.saved / cam.observed:.1f}% of the input)")
    print(f"  decisions logged: {MINUTES * 60} (one a second, always)")
