"""Vercel's entry point. scripts/deploy_try.sh puts the sanwaad package beside it."""

import os
from pathlib import Path

os.environ.setdefault("SANWAAD_EMBED_PATH", str(Path(__file__).parent / "model"))
os.environ.setdefault("LOGURU_LEVEL", "ERROR")   # nothing a visitor types may reach a log

from sanwaad.api.try_it import app  # noqa: E402

__all__ = ["app"]
