"""Daily Reading List agentic curation harness."""

from __future__ import annotations

import os

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from daily_reading_list.harness import HarnessRunner

__all__ = ["HarnessRunner"]
