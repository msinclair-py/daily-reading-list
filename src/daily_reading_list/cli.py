"""CLI entry point for the Daily Reading List harness."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path

import httpx

from daily_reading_list.config import ModelResolver
from daily_reading_list.harness import HarnessRunner


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="daily-reading-list",
        description="Curate newly published scholarly literature into a static HTML Digest.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Discover newly published Papers, run Triage and summarization, and render HTML.",
    )
    run_parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Explicit publication lookback window in days.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    workspace_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    http_transport: httpx.BaseTransport | None = None,
    model_resolver: ModelResolver | None = None,
    clock: Callable[[], datetime] | None = None,
) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "run":
        runner = HarnessRunner(
            workspace_dir=workspace_dir,
            env=env,
            http_transport=http_transport,
            model_resolver=model_resolver,
            clock=clock,
        )
        runner.run(days=args.days)
        return 0

    return 1
