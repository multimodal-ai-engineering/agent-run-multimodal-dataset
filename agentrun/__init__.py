# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Your agent run is a multimodal dataset. Log it, query it, ship it."""

import os

os.environ.setdefault("LANCE_LOG", "error")  # keep the CLI output readable
os.environ.setdefault("LANCEDB_LOG", "error")

from .dashcam import DashCam  # noqa: E402
from .logger import RunLogger  # noqa: E402

__all__ = ["RunLogger", "DashCam"]
__version__ = "0.1.0"
