# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Dash Cam on a robot: 60 seconds at 10 Hz, one near-miss, a few seconds saved.

    python examples/dashcam_robot.py
    agentrun embed && agentrun litmus --run <the robot run>

Every decision is logged as a small row. Camera frames and sensor readings stay
in a rolling 5-second buffer and are written only around the near-miss, plus 2
seconds after. The same class works for a long-running software agent: feed it
screenshots or tool outputs and trigger on a failed Litmus test.
"""

from PIL import Image, ImageDraw

from agentrun import DashCam, RunLogger

HZ, SECONDS = 10, 60


def frame(x: float, obstacle: float) -> Image.Image:
    """A top-down view: the sleigh (circle) heading right, an obstacle (square)."""
    im = Image.new("RGB", (320, 120), "#f6f7f9")
    d = ImageDraw.Draw(im)
    d.line([(0, 60), (320, 60)], fill="#c9c2ae", width=2)
    d.ellipse([x - 10, 50, x + 10, 70], fill="#2a7")
    d.rectangle([obstacle - 8, 52, obstacle + 8, 68], fill="#c33")
    return im


if __name__ == "__main__":
    with RunLogger("runs", task="Move the sleigh to bay 3", agent="robot-elf") as log:
        cam = DashCam(log, seconds=5, after=2)
        for i in range(SECONDS * HZ):
            t = i / HZ
            x = 20 + 4.5 * t
            obstacle = x + 35 if 40 <= t < 41 else 400  # an elf pushes a cart into the lane for a second
            lidar = max(0.05, (obstacle - x) / 100) if obstacle > x else 3.0
            reading = {"t": round(t, 1), "lidar_min_m": round(lidar, 2), "speed": 0.6}
            cam.observe(t, frame=frame(x, obstacle), sensor=reading)
            if lidar < 0.4:
                cam.trigger("near-miss: lidar under 0.4 m", t)
            if i % HZ == 0:  # one decision a second
                cam.decide(t, decision="Path ahead is clear, driving forward." if lidar > 1.0 else "Obstacle ahead, slowing down.",
                           action={"type": "drive", "v": 0.6}, expected="Lidar keeps over 1 m ahead",
                           sensor=reading)
    print(f"observed {cam.observed} frames, saved {cam.saved} around the near-miss "
          f"({100 * cam.saved / cam.observed:.0f}% of the input)")
