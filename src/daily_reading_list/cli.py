"""CLI entry point for the Daily Reading List harness and reader service."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC

from daily_reading_list.alcf_sync import AlcfModelSyncError
from daily_reading_list.auth import AlcfAuthenticationError
from daily_reading_list.domain import ProfileRole
from daily_reading_list.harness import HarnessRunner
from daily_reading_list.profiles import ProfileCliError
from daily_reading_list.scheduler import (
    DEFAULT_SCHEDULE_TIME,
    ScheduleTime,
)


def _positive_days(raw: str) -> int:
    value = int(raw)
    if value < 1:
        msg = "--days lookback window must be at least 1."
        raise argparse.ArgumentTypeError(msg)
    return value


def _port_number(raw: str) -> int:
    value = int(raw)
    if not (1 <= value <= 65535):
        msg = "--port must be between 1 and 65535."
        raise argparse.ArgumentTypeError(msg)
    return value


def _parse_cli_schedule_time(raw: str) -> ScheduleTime:
    try:
        return ScheduleTime.parse(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="daily-reading-list",
        description="Curate and serve daily scholarly literature Shared and Personal Digests.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Discover newly published Papers, run Triage and summarization, and persist Digests.",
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
    run_parser.add_argument(
        "--profile",
        default=None,
        metavar="HANDLE",
        help="Curate or preview only a specific Profile's Personal Digest.",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Run the live FastAPI Digest reader web service.",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host interface (default: 127.0.0.1).",
    )
    serve_parser.add_argument(
        "--port",
        type=_port_number,
        default=8000,
        help="Bind TCP port (default: 8000).",
    )

    profile_parser = subparsers.add_parser(
        "profile",
        help="Manage invite-only reader Profiles.",
    )
    profile_subparsers = profile_parser.add_subparsers(
        dest="profile_command",
        required=True,
    )

    create_parser = profile_subparsers.add_parser(
        "create",
        help="Create an active invite-only Profile and print its generated initial password once.",
    )
    create_parser.add_argument("handle", help="Immutable lowercase Profile handle.")
    create_parser.add_argument(
        "--display-name",
        default=None,
        help="Optional human-readable display name.",
    )
    create_parser.add_argument(
        "--admin",
        action="store_true",
        default=False,
        help="Grant administrator privileges to this Profile.",
    )

    profile_subparsers.add_parser(
        "list",
        help="List all Profiles with role, status, Topic count, and last sign-in.",
    )

    set_role_parser = profile_subparsers.add_parser(
        "set-role",
        help="Set a Profile's role ('reader' or 'admin').",
    )
    set_role_parser.add_argument("handle", help="Target Profile handle.")
    set_role_parser.add_argument(
        "role",
        choices=("reader", "admin"),
        help="Target role for the Profile.",
    )

    reset_parser = profile_subparsers.add_parser(
        "reset-password",
        help="Rotate a Profile password, revoke active sessions, and print the new password once.",
    )
    reset_parser.add_argument("handle", help="Target Profile handle.")

    disable_parser = profile_subparsers.add_parser(
        "disable",
        help="Disable a Profile, revoke active sessions, and pause scheduled curation.",
    )
    disable_parser.add_argument("handle", help="Target Profile handle.")

    enable_parser = profile_subparsers.add_parser(
        "enable",
        help="Re-enable a disabled Profile.",
    )
    enable_parser.add_argument("handle", help="Target Profile handle.")

    delete_parser = profile_subparsers.add_parser(
        "delete",
        help="Permanently delete a Profile, its SQLite records, and its on-disk Topic directory.",
    )
    delete_parser.add_argument("handle", help="Target Profile handle.")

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
        type=_parse_cli_schedule_time,
        default=DEFAULT_SCHEDULE_TIME,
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

    sync_models_parser = subparsers.add_parser(
        "sync-models",
        help="Query ALCF inference endpoints and update runtime data/models.json.",
    )
    sync_models_parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Preview added/removed ALCF models without writing data/models.json.",
    )
    return parser


def _print_profile_list(runner: HarnessRunner) -> None:
    items = runner.list_profiles()
    if not items:
        print("No Profiles configured.")
        return
    print(
        f"{'HANDLE':<20} {'DISPLAY NAME':<24} {'ROLE':<8} {'STATUS':<10} {'TOPICS':<8} LAST SIGN-IN"
    )
    for item in items:
        prof = item.profile
        last_login = (
            prof.last_login_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
            if prof.last_login_at is not None
            else "never"
        )
        print(
            f"{prof.handle:<20} {prof.display_name:<24} {prof.role:<8} {prof.status:<10} "
            f"{item.topics_summary:<8} {last_login}"
        )


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: HarnessRunner | None = None,
) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    active_runner = runner or HarnessRunner()
    try:
        if args.command == "run":
            result_path = active_runner.run(
                days=args.days,
                dry_run=args.dry_run,
                profile=args.profile,
            )
            if args.dry_run:
                print(result_path)
            return 0
        if args.command == "serve":
            active_runner.serve(host=args.host, port=args.port)
            return 0
        if args.command == "profile":
            if args.profile_command == "create":
                role: ProfileRole = "admin" if args.admin else "reader"
                profile, initial_pw = active_runner.create_profile(
                    args.handle,
                    display_name=args.display_name,
                    role=role,
                )
                print(
                    f"Created Profile '{profile.handle}' ({profile.display_name}, role={profile.role})."
                )
                print(f"Initial password: {initial_pw}")
                return 0
            if args.profile_command == "list":
                _print_profile_list(active_runner)
                return 0
            if args.profile_command == "set-role":
                target_role: ProfileRole = "admin" if args.role == "admin" else "reader"
                profile = active_runner.set_profile_role(args.handle, role=target_role)
                print(f"Updated Profile '{profile.handle}' role to '{profile.role}'.")
                return 0
            if args.profile_command == "reset-password":
                profile, rotated_pw = active_runner.reset_profile_password(args.handle)
                print(f"Rotated password and revoked active sessions for '{profile.handle}'.")
                print(f"New password: {rotated_pw}")
                return 0
            if args.profile_command == "disable":
                profile = active_runner.set_profile_status(args.handle, status="disabled")
                print(f"Disabled Profile '{profile.handle}' and revoked active sessions.")
                return 0
            if args.profile_command == "enable":
                profile = active_runner.set_profile_status(args.handle, status="active")
                print(f"Enabled Profile '{profile.handle}'.")
                return 0
            if args.profile_command == "delete":
                active_runner.delete_profile(args.handle)
                print(f"Deleted Profile '{args.handle}'.")
                return 0
            return 1
        if args.command == "schedule":
            if args.schedule_command == "install":
                status = active_runner.scheduler.install(schedule_time=args.schedule_time)
            elif args.schedule_command == "status":
                status = active_runner.scheduler.status()
            elif args.schedule_command == "uninstall":
                status = active_runner.scheduler.uninstall()
            else:
                return 1
            print(status.format_summary())
            return 0
        if args.command == "sync-models":
            try:
                sync_result = active_runner.sync_alcf_models(dry_run=args.dry_run)
            except (AlcfModelSyncError, AlcfAuthenticationError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            print(sync_result.format_summary())
            return 0
    except ProfileCliError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1
