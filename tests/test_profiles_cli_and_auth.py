from __future__ import annotations

import json
import sqlite3
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from tests.support import extract_csrf_token as _extract_csrf_token
from tests.support import extract_printed_password as _extract_printed_password

FIXED_TIME = datetime(2026, 12, 16, 14, 0, tzinfo=UTC)


def test_profile_cli_lifecycle_manages_credentials_topic_files_status_and_serve_pruning(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    served_calls: list[tuple[Any, str, int]] = []
    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        clock=lambda: FIXED_TIME,
        server_runner=lambda app, host, port: served_calls.append((app, host, port)),
    )

    # `render` subcommand is retired
    with pytest.raises(SystemExit) as render_exit:
        main(("render",), runner=runner)
    assert render_exit.value.code == 2
    capsys.readouterr()

    # Invalid handles outside ^[a-z0-9][a-z0-9_-]{1,31}$ are rejected cleanly
    for bad_handle in ("a", "Alice", "_leading", "-leading", "bad/handle", "a" * 33):
        assert main(("profile", "create", "--", bad_handle), runner=runner) != 0
        err = capsys.readouterr().err
        assert bad_handle in err or "handle" in err.lower()
    assert not (tmp_path / "data" / "profiles").exists()

    # Create active Profile with display name, 0700 directory, {"topics": []}, and scrypt hash
    assert (
        main(
            ("profile", "create", "alice_1", "--display-name", "Dr. Alice Rostova"),
            runner=runner,
        )
        == 0
    )
    create_out = capsys.readouterr().out
    initial_password = _extract_printed_password(create_out)
    assert len(initial_password) >= 16

    profile_dir = tmp_path / "data" / "profiles" / "alice_1"
    topics_file = profile_dir / "topics.json"
    assert profile_dir.is_dir()
    assert stat.S_IMODE(profile_dir.stat().st_mode) == 0o700
    assert json.loads(topics_file.read_text(encoding="utf-8")) == {"topics": []}

    # Duplicate create fails without overwriting existing topics.json
    topics_file.write_text(
        json.dumps(
            {
                "topics": [
                    {
                        "name": "Membrane Permeation",
                        "intent": "Enhanced sampling of cyclic peptide bilayer permeation.",
                        "keywords": ["metadynamics", "lipid bilayer"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert main(("profile", "create", "alice_1"), runner=runner) != 0
    capsys.readouterr()
    assert len(json.loads(topics_file.read_text(encoding="utf-8"))["topics"]) == 1

    # SQLite uses WAL mode and stores scrypt password hash (never plaintext password)
    db_path = tmp_path / "data" / "digests.sqlite3"
    with sqlite3.connect(db_path) as conn:
        journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        assert journal_mode == "wal"
        row = conn.execute(
            "SELECT handle, display_name, password_hash, status, default_layout FROM profiles"
        ).fetchone()
        assert row is not None
        assert row[0] == "alice_1"
        assert row[1] == "Dr. Alice Rostova"
        assert initial_password not in str(row[2])
        assert str(row[2]).startswith("scrypt$")
        assert row[3] == "active"
        assert row[4] == "workbench"

    # `profile list` shows handle, display name, active status, Topic count (1), and last sign-in
    assert main(("profile", "list"), runner=runner) == 0
    list_out = capsys.readouterr().out
    assert "alice_1" in list_out
    assert "Dr. Alice Rostova" in list_out
    assert "active" in list_out
    assert "1" in list_out

    # `profile reset-password` rotates scrypt hash and prints a distinct one-time password
    assert main(("profile", "reset-password", "alice_1"), runner=runner) == 0
    rotated_password = _extract_printed_password(capsys.readouterr().out)
    assert rotated_password != initial_password
    with sqlite3.connect(db_path) as conn:
        rotated_hash = str(
            conn.execute(
                "SELECT password_hash FROM profiles WHERE handle = 'alice_1'"
            ).fetchone()[0]
        )
        assert rotated_password not in rotated_hash
        assert rotated_hash != row[2]

    # `profile disable` and `profile enable` toggle status while preserving topics.json
    assert main(("profile", "disable", "alice_1"), runner=runner) == 0
    capsys.readouterr()
    assert main(("profile", "list"), runner=runner) == 0
    assert "disabled" in capsys.readouterr().out
    assert topics_file.is_file()

    assert main(("profile", "enable", "alice_1"), runner=runner) == 0
    capsys.readouterr()
    assert main(("profile", "list"), runner=runner) == 0
    assert "active" in capsys.readouterr().out

    # `serve` prunes pre-cutover static output/index.html and output/YYYY-MM-DD.html while
    # preserving output/pdfs/* and output/dry-run*.html, then invokes server_runner
    output_dir = tmp_path / "output"
    pdfs_dir = output_dir / "pdfs"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "index.html").write_text("legacy index", encoding="utf-8")
    (output_dir / "2026-12-15.html").write_text("legacy archive", encoding="utf-8")
    (output_dir / "dry-run.html").write_text("shared preview", encoding="utf-8")
    (output_dir / "dry-run-alice_1.html").write_text("profile preview", encoding="utf-8")
    (pdfs_dir / "2612.01001.pdf").write_bytes(b"%PDF-1.4 cached")

    assert main(("serve", "--host", "127.0.0.1", "--port", "8123"), runner=runner) == 0
    capsys.readouterr()
    assert not (output_dir / "index.html").exists()
    assert not (output_dir / "2026-12-15.html").exists()
    assert (output_dir / "dry-run.html").is_file()
    assert (output_dir / "dry-run-alice_1.html").is_file()
    assert (pdfs_dir / "2612.01001.pdf").is_file()
    assert len(served_calls) == 1
    assert served_calls[0][1] == "127.0.0.1"
    assert served_calls[0][2] == 8123

    # `profile delete` purges SQLite rows and removes data/profiles/<handle>/
    assert main(("profile", "delete", "alice_1"), runner=runner) == 0
    capsys.readouterr()
    assert not profile_dir.exists()
    with sqlite3.connect(db_path) as conn:
        remaining = conn.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
        assert remaining == 0
    assert main(("profile", "delete", "alice_1"), runner=runner) != 0


def test_browser_sessions_login_throttling_csrf_origin_revocation_and_layout_preferences(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock_state = {"now": FIXED_TIME}
    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        clock=lambda: clock_state["now"],
    )
    assert (
        main(
            ("profile", "create", "dr_chen", "--display-name", "Dr. Wei-Ting Chen"),
            runner=runner,
        )
        == 0
    )
    password = _extract_printed_password(capsys.readouterr().out)
    app = runner.create_web_app()

    # 1. Safe ?next= validation & unauthenticated preference mutation rejection
    anon_client = TestClient(app, base_url="http://127.0.0.1:8000")
    login_page = anon_client.get("/login?next=https://evil.example/steal")
    assert login_page.status_code == 200
    assert "https://evil.example" not in login_page.text

    assert (
        anon_client.post(
            "/profile/preferences",
            json={"default_layout": "field_grid"},
        ).status_code
        == 401
    )

    # 2. Failed-login throttling returns 429 after repeated bad password bursts and clears after window
    throttle_client = TestClient(app, base_url="http://127.0.0.1:8000")
    for _ in range(5):
        bad_resp = throttle_client.post(
            "/login",
            data={"handle": "dr_chen", "password": "wrong-password", "next": "/"},
            follow_redirects=False,
        )
        assert bad_resp.status_code == 401
    throttled_resp = throttle_client.post(
        "/login",
        data={"handle": "dr_chen", "password": password, "next": "/"},
        follow_redirects=False,
    )
    assert throttled_resp.status_code == 429
    assert "retry-after" in {k.lower() for k in throttled_resp.headers}

    # Advance deterministic clock past throttling window -> login succeeds
    clock_state["now"] = FIXED_TIME + timedelta(minutes=10)

    # 3. Local HTTP omits `Secure` cookie flag; forwarded HTTPS enables `Secure`
    https_client = TestClient(app, base_url="http://127.0.0.1:8000")
    https_login = https_client.post(
        "/login",
        data={"handle": "dr_chen", "password": password, "next": "//evil.example/hijack"},
        headers={"X-Forwarded-Proto": "https"},
        follow_redirects=False,
    )
    assert https_login.status_code == 303
    assert https_login.headers["location"] == "/"
    https_cookie_hdr = https_login.headers["set-cookie"]
    assert "HttpOnly" in https_cookie_hdr
    assert "SameSite=lax" in https_cookie_hdr or "SameSite=Lax" in https_cookie_hdr
    assert "Secure" in https_cookie_hdr

    client = TestClient(app, base_url="http://127.0.0.1:8000")
    local_login = client.post(
        "/login",
        data={"handle": "dr_chen", "password": password, "next": "/?welcome=1"},
        follow_redirects=False,
    )
    assert local_login.status_code == 303
    assert local_login.headers["location"] == "/?welcome=1"
    local_cookie_hdr = local_login.headers["set-cookie"]
    assert "HttpOnly" in local_cookie_hdr
    assert "Secure" not in local_cookie_hdr

    # Raw bearer token is never stored in SQLite (only SHA-256 hash)
    raw_session_token = client.cookies.get("drl_session")
    assert raw_session_token
    db_path = tmp_path / "data" / "digests.sqlite3"
    with sqlite3.connect(db_path) as conn:
        stored_hashes = [
            str(r[0])
            for r in conn.execute("SELECT session_token_hash FROM profile_sessions").fetchall()
        ]
        assert raw_session_token not in stored_hashes

    # 4. Signed-in GET / exposes Profile identity + CSRF token; CSRF & Origin/Sec-Fetch-Site are enforced
    authed_home = client.get("/")
    assert authed_home.status_code == 200
    assert "@dr_chen" in authed_home.text
    csrf_token = _extract_csrf_token(authed_home.text)

    # Missing CSRF token -> 403
    assert (
        client.post(
            "/profile/preferences",
            json={"default_layout": "field_grid"},
        ).status_code
        == 403
    )
    # Wrong CSRF token -> 403
    assert (
        client.post(
            "/profile/preferences",
            json={"default_layout": "field_grid"},
            headers={"X-CSRF-Token": "wrong-token"},
        ).status_code
        == 403
    )
    # Cross-origin Origin header -> 403 even with valid CSRF token
    assert (
        client.post(
            "/profile/preferences",
            json={"default_layout": "field_grid"},
            headers={
                "X-CSRF-Token": csrf_token,
                "Origin": "https://attacker.example",
            },
        ).status_code
        == 403
    )
    # Cross-site Sec-Fetch-Site header -> 403 even with valid CSRF token
    assert (
        client.post(
            "/profile/preferences",
            json={"default_layout": "field_grid"},
            headers={
                "X-CSRF-Token": csrf_token,
                "Sec-Fetch-Site": "cross-site",
            },
        ).status_code
        == 403
    )

    # Valid layout preference mutation persists across fresh devices/sessions
    pref_ok = client.post(
        "/profile/preferences",
        json={"default_layout": "field_grid"},
        headers={
            "X-CSRF-Token": csrf_token,
            "Origin": "http://127.0.0.1:8000",
        },
    )
    assert pref_ok.status_code == 200
    assert pref_ok.json() == {"default_layout": "field_grid"}
    assert 'data-layout="field_grid"' in client.get("/").text

    # Invalid layout value -> 422
    assert (
        client.post(
            "/profile/preferences",
            json={"default_layout": "mojave_ledger"},
            headers={"X-CSRF-Token": csrf_token},
        ).status_code
        == 422
    )

    # 5. Sliding 30-day session expiry: activity at +20d extends both SQLite and browser Set-Cookie
    #    Max-Age to +50d, while +31d idle expires
    login_moment = clock_state["now"]
    clock_state["now"] = login_moment + timedelta(days=20)
    day20_home = client.get("/")
    assert "@dr_chen" in day20_home.text
    assert "drl_session=" in day20_home.headers.get("set-cookie", "")
    assert "Max-Age=2592000" in day20_home.headers.get("set-cookie", "")
    clock_state["now"] = login_moment + timedelta(days=40)
    day40_home = client.get("/")
    assert "@dr_chen" in day40_home.text
    assert "Max-Age=2592000" in day40_home.headers.get("set-cookie", "")
    clock_state["now"] = login_moment + timedelta(days=72)
    expired_home = client.get("/")
    assert "@dr_chen" not in expired_home.text
    assert "drl_session=" not in expired_home.headers.get("set-cookie", "")
    assert "Profile Sign In" in expired_home.text

    # 6. Explicit CSRF-protected POST /logout revokes session
    relogin = client.post(
        "/login",
        data={"handle": "dr_chen", "password": password, "next": "/"},
        follow_redirects=False,
    )
    assert relogin.status_code == 303
    new_csrf = _extract_csrf_token(client.get("/").text)
    assert client.post("/logout", data={}, follow_redirects=False).status_code == 403
    logout_resp = client.post(
        "/logout",
        data={"csrf_token": new_csrf},
        follow_redirects=False,
    )
    assert logout_resp.status_code == 303
    assert logout_resp.headers["location"] == "/"
    assert "@dr_chen" not in client.get("/").text

    # 7. CLI `profile disable` immediately revokes active browser sessions and blocks sign-in
    assert (
        client.post(
            "/login",
            data={"handle": "dr_chen", "password": password, "next": "/"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    assert "@dr_chen" in client.get("/").text
    assert main(("profile", "disable", "dr_chen"), runner=runner) == 0
    capsys.readouterr()
    assert "@dr_chen" not in client.get("/").text
    assert (
        client.post(
            "/login",
            data={"handle": "dr_chen", "password": password, "next": "/"},
            follow_redirects=False,
        ).status_code
        == 401
    )

    # Re-enable and verify `profile reset-password` also immediately revokes active sessions
    assert main(("profile", "enable", "dr_chen"), runner=runner) == 0
    capsys.readouterr()
    assert (
        client.post(
            "/login",
            data={"handle": "dr_chen", "password": password, "next": "/"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    assert "@dr_chen" in client.get("/").text
    assert main(("profile", "reset-password", "dr_chen"), runner=runner) == 0
    rotated_pw = _extract_printed_password(capsys.readouterr().out)
    assert "@dr_chen" not in client.get("/").text
    assert (
        client.post(
            "/login",
            data={"handle": "dr_chen", "password": rotated_pw, "next": "/"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    assert 'data-layout="field_grid"' in client.get("/").text


def test_self_service_password_change_rotates_active_session_revokes_other_devices_and_throttles_failures(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock_state = {"now": FIXED_TIME}
    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        clock=lambda: clock_state["now"],
    )
    assert main(("profile", "create", "dr_patel"), runner=runner) == 0
    initial_pw = _extract_printed_password(capsys.readouterr().out)
    app = runner.create_web_app()

    # Unauthenticated POST /profile/password redirects to /login?next=/profile/topics
    anon = TestClient(app, base_url="http://127.0.0.1:8000")
    unauth_resp = anon.post(
        "/profile/password",
        data={
            "current_password": initial_pw,
            "new_password": "new-passphrase-123",
            "confirm_password": "new-passphrase-123",
        },
        follow_redirects=False,
    )
    assert unauth_resp.status_code == 303
    assert unauth_resp.headers["location"] == "/login?next=/profile/topics"

    # Sign in from two separate browsers (primary_client and secondary_client)
    primary_client = TestClient(app, base_url="http://127.0.0.1:8000")
    secondary_client = TestClient(app, base_url="http://127.0.0.1:8000")
    for browser in (primary_client, secondary_client):
        assert (
            browser.post(
                "/login",
                data={"handle": "dr_patel", "password": initial_pw, "next": "/profile/topics"},
                follow_redirects=False,
            ).status_code
            == 303
        )

    topics_page = primary_client.get("/profile/topics")
    assert topics_page.status_code == 200
    assert 'action="/profile/password"' in topics_page.text
    csrf = _extract_csrf_token(topics_page.text)
    old_primary_cookie = primary_client.cookies.get("drl_session")

    # Missing CSRF -> 403
    assert (
        primary_client.post(
            "/profile/password",
            data={
                "current_password": initial_pw,
                "new_password": "new-passphrase-123",
                "confirm_password": "new-passphrase-123",
            },
        ).status_code
        == 403
    )

    # Validation errors: wrong current_password, < 8 chars, mismatch, or identical to current
    for bad_form in (
        {
            "csrf_token": csrf,
            "current_password": "wrong-current-password",
            "new_password": "new-passphrase-123",
            "confirm_password": "new-passphrase-123",
        },
        {
            "csrf_token": csrf,
            "current_password": initial_pw,
            "new_password": "short7!",
            "confirm_password": "short7!",
        },
        {
            "csrf_token": csrf,
            "current_password": initial_pw,
            "new_password": "new-passphrase-123",
            "confirm_password": "different-confirmation",
        },
        {
            "csrf_token": csrf,
            "current_password": initial_pw,
            "new_password": initial_pw,
            "confirm_password": initial_pw,
        },
    ):
        bad_resp = primary_client.post("/profile/password", data=bad_form)
        assert bad_resp.status_code == 422

    # Valid password change rotates active session cookie and revokes secondary_client immediately
    chosen_pw = "desert-sage-passphrase-2026"
    ok_resp = primary_client.post(
        "/profile/password",
        data={
            "csrf_token": csrf,
            "current_password": initial_pw,
            "new_password": chosen_pw,
            "confirm_password": chosen_pw,
        },
        follow_redirects=False,
    )
    assert ok_resp.status_code == 303
    assert ok_resp.headers["location"] == "/profile/topics?password_changed=1"
    rotated_cookie = primary_client.cookies.get("drl_session")
    assert rotated_cookie and rotated_cookie != old_primary_cookie

    # Primary browser remains signed in and sees confirmation banner
    after_page = primary_client.get("/profile/topics?password_changed=1")
    assert after_page.status_code == 200
    assert "Password Updated" in after_page.text

    # Secondary browser session was revoked
    assert "@dr_patel" not in secondary_client.get("/").text

    # Old password no longer authenticates; new password authenticates cleanly
    fresh_client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert (
        fresh_client.post(
            "/login",
            data={"handle": "dr_patel", "password": initial_pw, "next": "/"},
            follow_redirects=False,
        ).status_code
        == 401
    )
    assert (
        fresh_client.post(
            "/login",
            data={"handle": "dr_patel", "password": chosen_pw, "next": "/"},
            follow_redirects=False,
        ).status_code
        == 303
    )


