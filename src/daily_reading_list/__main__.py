"""Allow invoking the CLI via `python -m daily_reading_list`."""

from __future__ import annotations

import sys

from daily_reading_list.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
