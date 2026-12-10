"""CLI entry point for the Daily Reading List harness."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from daily_reading_list.harness import HarnessRunner


def _positive_days(raw: str) -> int:
    value = int(raw)
    if value < 1:
        msg = "--days lookback window must be at least 1."
        raise argparse.ArgumentTypeError(msg)
    return value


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
        type=_positive_days,
        default=None,
        help="Explicit publication lookback window in days.",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Execute discovery, Triage, summarization, and preview HTML output without modifying SQLite.",
    )

    subparsers.add_parser(
        "render",
        help="Rebuild the latest entry page and all archived Digest HTML pages from SQLite.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: HarnessRunner | None = None,
) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    active_runner = runner or HarnessRunner()
    if args.command == "run":
        active_runner.run(days=args.days, dry_run=args.dry_run)
        return 0
    if args.command == "render":
        active_runner.render()
        return 0

    return 1
