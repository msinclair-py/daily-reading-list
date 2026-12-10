"""CLI entry point for the Daily Reading List harness."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from daily_reading_list.harness import HarnessRunner
from daily_reading_list.scheduler import (
    DEFAULT_SCHEDULE_HOUR,
    DEFAULT_SCHEDULE_MINUTE,
    parse_schedule_time,
)


def _positive_days(raw: str) -> int:
    value = int(raw)
    if value < 1:
        msg = "--days lookback window must be at least 1."
        raise argparse.ArgumentTypeError(msg)
    return value


def _schedule_clock(raw: str) -> tuple[int, int]:
    try:
        return parse_schedule_time(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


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

    schedule_parser = subparsers.add_parser(
        "schedule",
        help="Manage the user-level macOS launchd daily Digest schedule.",
    )
    schedule_subparsers = schedule_parser.add_subparsers(
        dest="schedule_command",
        required=True,
    )
    install_parser = schedule_subparsers.add_parser(
        "install",
        help="Install and load the user-level macOS launchd daily runner configuration.",
    )
    install_parser.add_argument(
        "--time",
        dest="schedule_time",
        type=_schedule_clock,
        default=(DEFAULT_SCHEDULE_HOUR, DEFAULT_SCHEDULE_MINUTE),
        metavar="HH:MM",
        help="Daily local run time in 24-hour HH:MM format (default: 07:00).",
    )
    schedule_subparsers.add_parser(
        "status",
        help="Report whether the launchd job is installed, its daily run time, and loaded state.",
    )
    schedule_subparsers.add_parser(
        "uninstall",
        help="Unload the launchd job and remove the installed plist configuration.",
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
    if args.command == "schedule":
        if args.schedule_command == "install":
            hour, minute = args.schedule_time
            status = active_runner.install_schedule(hour=hour, minute=minute)
        elif args.schedule_command == "status":
            status = active_runner.schedule_status()
        elif args.schedule_command == "uninstall":
            status = active_runner.uninstall_schedule()
        else:
            return 1
        print(status.format_summary())
        return 0

    return 1
