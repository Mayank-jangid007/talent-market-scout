"""Vercel entry point: Vercel looks for `app` in api/index.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scout.web import app  # noqa: E402,F401
